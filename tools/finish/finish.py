"""Finish a face-maker VRM with a reference face's eyes, lashes, mouth images, skin gloss and closed-lid skin.

  python finish.py REF_DIR IN.vrm OUT.vrm        (LIP_MASK=<lip_mask.npy> also smooths the lips' normals)

REF_DIR comes from extract_ref.py. The faces share the base body's UV layout and eyelid topology, so:
  - (FINISH_EYES=1) the eyes take the reference eye image (otherwise the person's own eyes stay);
  - the lashes are the reference's lash cards, each vertex placed in the frame of the nearest point of the reference's
    eye-opening edge and carried to the same place along this face's edge (they keep their length, curl and spread),
    with their shape keys (the blink's Follow keys too) carried as this face's edge motion plus the reference lash's
    motion relative to its own edge;
  - the teeth and tongue take the reference images (the mouth's shading baked in), the skin the reference roughness map;
  - the skin that shows only when the eye shuts takes the reference's, brought to this face's tone;
  - the blink's motion is spread smoothly over the upper lid (only the lid's edge moving folded the shut lid), and every
    face shape key's normals are worked out again from the shape it makes;
  - with LIP_MASK, small bright dots painted on the lips are taken down and the lips' normals smoothed (uneven
    normals each caught their own glint).
The skin's colours otherwise stay this face's own.
"""
import io
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tripo/look"))
import glb_tex  # noqa: E402


class Glb:
    def __init__(self, path):
        self.j, b = glb_tex.load(path)
        self.b = bytearray(b)

    def acc(self, i):
        return glb_tex.accessor(self.j, bytes(self.b), i)

    def mesh(self, name):
        return next(m for m in self.j["meshes"] if m["name"] == name)

    def add(self, arr, typ, comp, target=None, minmax=False):
        """append an accessor holding arr (already the right dtype)"""
        data = np.ascontiguousarray(arr).tobytes()
        while len(self.b) % 4:
            self.b.append(0)
        bv = {"buffer": 0, "byteOffset": len(self.b), "byteLength": len(data)}
        if target:
            bv["target"] = target
        self.b += data
        self.j["bufferViews"].append(bv)
        a = {"bufferView": len(self.j["bufferViews"]) - 1, "componentType": comp, "count": int(arr.shape[0]), "type": typ}
        if minmax:
            a["min"] = arr.min(0).astype(float).tolist()
            a["max"] = arr.max(0).astype(float).tolist()
        self.j["accessors"].append(a)
        return len(self.j["accessors"]) - 1

    def image_of(self, mat, key="baseColorTexture"):
        t = mat["pbrMetallicRoughness"][key] if key != "normalTexture" else mat[key]
        return self.j["images"][self.j["textures"][t["index"]]["source"]]["name"]


def tri_frame(P, UV):
    """per triangle: origin-free frame (e1 along +u on the surface, e2, n)"""
    d1, d2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    t1, t2 = UV[:, 1] - UV[:, 0], UV[:, 2] - UV[:, 0]
    det = t1[:, 0] * t2[:, 1] - t2[:, 0] * t1[:, 1]
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    tu = (d1 * t2[:, 1:2] - d2 * t1[:, 1:2]) / det[:, None]
    n = np.cross(d1, d2)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    e1 = tu - n * np.sum(tu * n, 1, keepdims=True)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True) + 1e-12
    e2 = np.cross(n, e1)
    return np.stack([e1, e2, n], 1)          # (T, 3 axes, 3)


def bary_in(uv, tri_uv):
    a, b, c = tri_uv[:, 0], tri_uv[:, 1], tri_uv[:, 2]
    v0, v1, v2 = b - a, c - a, uv - a
    d00 = np.sum(v0 * v0, 1); d01 = np.sum(v0 * v1, 1); d11 = np.sum(v1 * v1, 1)
    d20 = np.sum(v2 * v0, 1); d21 = np.sum(v2 * v1, 1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-18, 1e-18, den)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return np.stack([1 - v - w, v, w], 1)


def lid_edges(V, UV, F, eye_y):
    """the eye openings' edges (where the face's UV island meets the eye socket's), per eye: upper and lower
    polylines from the inner to the outer corner, as vertex index lists"""
    key = np.round(V, 6)
    _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
    on = np.zeros(inv.max() + 1, bool); off = np.zeros(inv.max() + 1, bool)
    np.logical_or.at(on, inv, UV[:, 0] > 0.7); np.logical_or.at(off, inv, UV[:, 0] <= 0.7)
    seam = on[inv] & off[inv] & (np.abs(V[:, 1] - eye_y) < 0.012) & (V[:, 2] > 0.08) & (np.abs(V[:, 0]) > 0.008) & (np.abs(V[:, 0]) < 0.05)
    # one vertex per position, on the face island
    idx = np.flatnonzero(seam & (UV[:, 0] > 0.7))
    _, first = np.unique(inv[idx], return_index=True); idx = idx[first]
    out = {}
    for side in (1, -1):
        s = idx[np.sign(V[idx, 0]) == side]
        ax = np.abs(V[s, 0])
        inner, outer = s[np.argmin(ax)], s[np.argmax(ax)]
        a, b = V[inner], V[outer]
        t = (np.abs(V[s, 0]) - abs(a[0])) / (abs(b[0]) - abs(a[0]))
        line = a[1] + (b[1] - a[1]) * t
        up = s[(V[s, 1] >= line - 1e-6)]; lo = s[(V[s, 1] <= line + 1e-6)]
        out[(side, "up")] = up[np.argsort(np.abs(V[up, 0]))]
        out[(side, "lo")] = lo[np.argsort(np.abs(V[lo, 0]))]
    return out


def poly_param(P):
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    L = np.r_[0, np.cumsum(seg)]
    return L / max(L[-1], 1e-9)


def at_param(P, s, s_all):
    return np.stack([np.interp(s, s_all, P[:, k]) for k in range(3)], -1)


def edge_frame(P, s_all, s, up, centre=None):
    """frame at the lid edge: along the edge, away from the opening (straight up for the upper lid, down for the
    lower, kept square to the edge), and out of the face. Measured from the eyeball's centre instead, a lower lid that
    sits higher on the eye turned its lash card up across the iris"""
    p = at_param(P, s, s_all)
    t = at_param(P, np.clip(s + 0.02, 0, 1), s_all) - at_param(P, np.clip(s - 0.02, 0, 1), s_all)
    t /= np.linalg.norm(t, axis=-1, keepdims=True) + 1e-12
    r = (p - centre) if centre is not None else np.broadcast_to(np.array([0.0, up, 0.0]), p.shape).copy()
    r -= t * np.sum(r * t, -1, keepdims=True)
    r /= np.linalg.norm(r, axis=-1, keepdims=True) + 1e-12
    f = np.cross(t, r)
    return p, np.stack([t, r, f], -2)


def base_data(g):
    m = g.mesh("base"); p = m["primitives"][0]
    V = g.acc(p["attributes"]["POSITION"]).astype(np.float64)
    UV = g.acc(p["attributes"]["TEXCOORD_0"]).astype(np.float64)
    F = g.acc(p["indices"]).astype(np.int64).reshape(-1, 3)
    names = m["extras"]["targetNames"]
    T = {n: g.acc(p["targets"][i]["POSITION"]).astype(np.float64) for i, n in enumerate(names)}
    J = g.acc(p["attributes"]["JOINTS_0"]); W = g.acc(p["attributes"]["WEIGHTS_0"])
    return V, UV, F, T, J, W


def eye_centres(g):
    e = g.acc(g.mesh("high-poly")["primitives"][0]["attributes"]["POSITION"]).astype(np.float64)
    return {sd: (e[np.sign(e[:, 0]) == sd].min(0) + e[np.sign(e[:, 0]) == sd].max(0)) / 2 for sd in (1, -1)}


def main(refdir, tpath, opath):
    refdir = Path(refdir)
    R = np.load(refdir / "ref.npz"); meta = json.loads((refdir / "ref.json").read_text())
    G = Glb(tpath)
    Vb, UVb, Fb, Tb, Jb, Wb = base_data(G)
    cb = eye_centres(G)
    eye_y = (cb[1][1] + cb[-1][1]) / 2
    # the reference's lid edges as a small vertex set: Vd holds the edge points, ed their indices, Td their shape keys
    parts = [(sd, pt) for sd in (1, -1) for pt in ("up", "lo")]
    Vd = np.concatenate([R[f"E_{sd}_{pt}"] for sd, pt in parts]); ed = {}; o_ = 0
    for k in parts:
        n_ = len(R[f"E_{k[0]}_{k[1]}"]); ed[k] = np.arange(o_, o_ + n_); o_ += n_
    Td = {n: np.concatenate([R[f"ED_{n}_{sd}_{pt}"] for sd, pt in parts]) for n in meta["lid_keys"]}
    cd = {1: R["eye_c_1"], -1: R["eye_c_-1"]}

    # ---- the blink's motion spread smoothly over the upper lid ----
    # a blink that moves only the lid near its edge (about half the vertices of a finished one) folds the shut lid where the moving part meets
    # the still skin the shut lid folded into big pale and dark facets. The lid's edge keeps its motion (the eye still
    # shuts the same); the skin between it and the brow takes a smooth share of it.
    mb0 = G.mesh("base"); pb0 = mb0["primitives"][0]
    _, weld0 = np.unique(np.round(Vb, 6), axis=0, return_inverse=True); weld0 = weld0.ravel()
    nW = weld0.max() + 1
    Vw = np.zeros((nW, 3)); Vw[weld0] = Vb
    ed_ = np.concatenate([Fb[:, [0, 1]], Fb[:, [1, 2]], Fb[:, [2, 0]]])
    ed_ = weld0[ed_]; ed_ = ed_[ed_[:, 0] != ed_[:, 1]]
    ed_ = np.unique(np.sort(ed_, 1), axis=0)
    deg = np.bincount(ed_.ravel(), minlength=nW).astype(np.float64)
    E0 = G.acc(G.mesh("high-poly")["primitives"][0]["attributes"]["POSITION"]).astype(np.float64)
    # each blink key moves its own side's lids only: one face's right blink also moved the left upper lid's edge by up to
    # 4 mm (a wink of the right eye pulled the left lid down, a wink of the left one left it short of the lower lid)
    Dboth = Tb["eyeBlinkLeft"] + Tb["eyeBlinkRight"]
    for tn in ("eyeBlinkLeft", "eyeBlinkRight"):
        Tb[tn] = Dboth * (np.sign(Vb[:, 0]) == (1 if tn.endswith("Left") else -1))[:, None]
    for tn in ("eyeBlinkLeft", "eyeBlinkRight"):
        d = np.zeros((nW, 3)); np.add.at(d, weld0, Tb[tn]); d /= np.bincount(weld0, minlength=nW)[:, None]
        side = 1 if tn.endswith("Left") else -1
        e = E0[np.sign(E0[:, 0]) == side]; c = (e.min(0) + e.max(0)) / 2
        rel = Vw - c
        region = (np.sign(Vw[:, 0]) == side) & (np.linalg.norm(rel * [1, 1, 0.6], axis=1) < 0.024) & (rel[:, 1] > -0.002) & (rel[:, 1] < 0.013)   # below the brow (spread up to it, the brow came down onto the shut lid)
        fixed = (np.linalg.norm(d, axis=1) > 0.004) | ~region
        free = ~fixed
        before = np.linalg.norm(d, axis=1) > 1e-4
        for _ in range(60):
            acc = np.zeros_like(d)
            np.add.at(acc, ed_[:, 0], d[ed_[:, 1]]); np.add.at(acc, ed_[:, 1], d[ed_[:, 0]])
            avg = acc / np.maximum(deg, 1)[:, None]
            d[free] = 0.85 * avg[free]          # fading with distance from the lid's edge
        newd = d[weld0].astype(np.float32)
        Tb[tn] = newd.astype(np.float64)
        a_ = G.j["accessors"][pb0["targets"][mb0["extras"]["targetNames"].index(tn)]["POSITION"]]
        bv_ = G.j["bufferViews"][a_["bufferView"]]; off = bv_.get("byteOffset", 0) + a_.get("byteOffset", 0)
        assert "sparse" not in a_ and bv_.get("byteStride", 12) == 12
        G.b[off:off + newd.nbytes] = newd.tobytes()
        a_["min"] = newd.min(0).astype(float).tolist(); a_["max"] = newd.max(0).astype(float).tolist()
        print(f"BLINK {tn}: moving vertices {int(before.sum())} -> {int((np.linalg.norm(d, axis=1) > 1e-4).sum())}")

    # ---- the upper lashes ----
    L, LN, LUV, LI = R["L"], R["LN"], R["LUV"].astype(np.float32), R["LI"].astype(np.uint32)
    LT = {n: R[f"LT_{n}"] for n in meta["lash_keys"]}
    # each lash vertex in the frame of the nearest point of the reference lid's edge (the eye opening), carried to the same place
    # along this face's lid edge: the lashes keep their length, curl and spread whatever the lid's skin around them does
    # (bound to the skin they lay down flat on a lid that slopes back more)
    eb = lid_edges(Vb, UVb, Fb, eye_y)
    grid = np.linspace(0, 1, 801)
    part = [None] * len(L); spar = np.zeros(len(L))
    for sd in (1, -1):
        sel = np.flatnonzero(np.sign(L[:, 0]) == sd)
        best = np.full(len(sel), np.inf)
        for pt in ("up", "lo"):
            P = Vd[ed[(sd, pt)]]; sa = poly_param(P)
            Q = at_param(P, grid, sa)
            dd, ii = cKDTree(Q).query(L[sel])
            better = dd < best
            for k_, i_ in zip(sel[better], ii[better]):
                part[k_] = pt; spar[k_] = grid[i_]
            best = np.minimum(best, dd)
    def place(VD, VB, LL, NN=None, ret_frames=False):
        """lash points LL on the reference (lid vertices VD) carried to this face (VB) through the lid-edge frames"""
        out = np.zeros_like(LL); nout = None if NN is None else np.zeros_like(NN); pe = np.zeros_like(LL)
        R = np.zeros((len(LL), 3, 3))
        for sd in (1, -1):
            for pt in ("up", "lo"):
                sel = np.array([i for i in range(len(LL)) if np.sign(L[i, 0]) == sd and part[i] == pt])
                if not len(sel):
                    continue
                Pd_, Pb_ = VD[ed[(sd, pt)]], VB[eb[(sd, pt)]]
                sad, sab = poly_param(Vd[ed[(sd, pt)]]), poly_param(Vb[eb[(sd, pt)]])   # the rest pose's spacing
                upv = 1.0 if pt == "up" else -1.0
                # measured from a point 3 cm behind the eyeball's centre: from the centre itself the direction turned
                # over when a shutting lid passed the centre's height, and the card flipped up
                far = np.array([0.0, 0.0, -0.03])
                pd, frd = edge_frame(Pd_, sad, spar[sel], upv, cd[sd] + far)
                pb, frb = edge_frame(Pb_, sab, spar[sel], upv, cb[sd] + far)
                out[sel] = pb + np.einsum("na,nax->nx", np.einsum("nax,nx->na", frd, LL[sel] - pd), frb)
                if NN is not None:
                    nout[sel] = np.einsum("na,nax->nx", np.einsum("nax,nx->na", frd, NN[sel]), frb)
                pe[sel] = pd
                R[sel] = np.einsum("nax,nay->nyx", frd, frb)     # the reference's rest frame to this face's: v_b = R v_d
        return (out, nout, pe, R) if ret_frames else (out, nout, pe)
    Lb, LNb, Pd_e, Rfr = place(Vd, Vb, L, LN, ret_frames=True)
    def edge_pts(VV, Vrest, edges):
        """each lash's lid-edge point (its part and place along the edge) on a face in shape VV"""
        out = np.zeros_like(L)
        for sd in (1, -1):
            for pt in ("up", "lo"):
                sel = np.array([i for i in range(len(L)) if np.sign(L[i, 0]) == sd and part[i] == pt])
                if len(sel):
                    out[sel] = at_param(VV[edges[(sd, pt)]], spar[sel], poly_param(Vrest[edges[(sd, pt)]]))
        return out
    Pb_rest = edge_pts(Vb, Vb, eb)
    vi = np.zeros(len(L), np.int64)
    for sd in (1, -1):
        for pt in ("up", "lo"):
            sel = np.array([i for i in range(len(L)) if np.sign(L[i, 0]) == sd and part[i] == pt])
            if len(sel):
                sab = poly_param(Vb[eb[(sd, pt)]])
                vi[sel] = eb[(sd, pt)][np.clip(np.round(np.interp(spar[sel], sab, np.arange(len(sab)))).astype(int), 0, len(sab) - 1)]
    LNb /= np.linalg.norm(LNb, axis=1, keepdims=True) + 1e-12
    print(f"LASHES {len(L)} verts; from the reference lid edge mm median {np.median(np.linalg.norm(L - Pd_e, axis=1)) * 1000:.2f}"
          f" max {np.linalg.norm(L - Pd_e, axis=1).max() * 1000:.2f}; lid edge points {[len(v) for v in eb.values()]} (reference {[len(v) for v in ed.values()]})")
    # shape keys: the same carrying done on both faces in that shape (the reference's lashes and lids moved, this face's lids moved)
    ml_b = G.mesh("eyelashes01"); pl_b = ml_b["primitives"][0]
    # the reference lashes' extra keys too (the blink's Follow keys: the viewer rides the lashes on the lowering lid with them and
    # sinks them only at the end; without them a half-shut lid left the upper lash card standing above it)
    tnames = ml_b["extras"]["targetNames"] + [n for n in LT if n not in ml_b["extras"]["targetNames"]]
    ml_b["extras"]["targetNames"] = tnames
    if "weights" in ml_b:
        ml_b["weights"] = list(ml_b["weights"]) + [0.0] * (len(tnames) - len(ml_b["weights"]))
    targets = []
    zero = np.zeros_like(Vd); zerob = np.zeros_like(Vb)
    for n in tnames:
        lid = n[:-len("Follow")] if n.endswith("Follow") else n      # a Follow key moves with the lid's own blink
        # this face's lid-edge motion, plus the reference lash's motion relative to its lid edge turned into this face's frame
        # (re-measuring the frames on the shut lids lifted the sinking card up off this face's lid)
        dEd = edge_pts(Vd + Td.get(lid, zero), Vd, ed) - Pd_e
        dEb = edge_pts(Vb + Tb.get(lid, zerob), Vb, eb) - Pb_rest
        resid = LT.get(n, np.zeros_like(L)) - dEd
        d = (dEb + np.einsum("nyx,nx->ny", Rfr, resid)).astype(np.float32)
        targets.append({"POSITION": G.add(d, "VEC3", 5126, minmax=True), "NORMAL": G.add(np.zeros_like(d), "VEC3", 5126)})
    attrs = {
        "POSITION": G.add(Lb.astype(np.float32), "VEC3", 5126, 34962, minmax=True),
        "NORMAL": G.add(LNb.astype(np.float32), "VEC3", 5126, 34962),
        "TEXCOORD_0": G.add(LUV, "VEC2", 5126, 34962),
        "JOINTS_0": G.add(np.ascontiguousarray(Jb[vi]), "VEC4", {np.dtype("uint8"): 5121, np.dtype("uint16"): 5123}[Jb.dtype], 34962),
        "WEIGHTS_0": G.add(np.ascontiguousarray(Wb[vi]).astype(np.float32), "VEC4", 5126, 34962),
    }
    pl_b["attributes"] = attrs
    pl_b["indices"] = G.add(LI, "SCALAR", 5125, 34963)
    pl_b["targets"] = targets
    mat_d = meta["materials"]["lashes"]; mat_b = G.j["materials"][pl_b["material"]]
    lash_img = G.image_of(mat_b)
    for kk in ("alphaMode", "doubleSided", "extensions"):
        if kk in mat_d: mat_b[kk] = mat_d[kk]
    for kk in ("metallicFactor", "roughnessFactor"):
        if kk in mat_d["pbrMetallicRoughness"]: mat_b["pbrMetallicRoughness"][kk] = mat_d["pbrMetallicRoughness"][kk]

    images = {lash_img: (refdir / "lashes.png").read_bytes()}

    # ---- the eyes (only with FINISH_EYES=1) ----
    # the eye's colour is the person's own, and the reference eye image is drawn dark for a viewer that lightens the
    # iris itself (elsewhere it showed as black dots); the clear cornea keeps its own glossy material (the eye's light)
    if os.environ.get("FINISH_EYES") == "1":
        mat_ed = meta["materials"]["eye"]
        me_b = G.mesh("high-poly"); eye_mat_i = me_b["primitives"][0]["material"]
        mat_eb = G.j["materials"][eye_mat_i]
        images[G.image_of(mat_eb)] = (refdir / "eye.png").read_bytes()

    # ---- teeth, tongue, the skin's gloss map ----
    for mn, key in (("teeth_base", "teeth"), ("tongue01", "tongue")):
        md = meta["materials"][key]
        mb = G.j["materials"][G.mesh(mn)["primitives"][0]["material"]]
        images[G.image_of(mb)] = (refdir / f"{key}.png").read_bytes()
        mb["extensions"] = dict(md.get("extensions", {}))
        mb["pbrMetallicRoughness"] = {**md["pbrMetallicRoughness"], "baseColorTexture": mb["pbrMetallicRoughness"]["baseColorTexture"]}
    msd = meta["materials"]["roughness"]
    msb = G.j["materials"][G.mesh("base")["primitives"][0]["material"]]
    if "metallicRoughnessTexture" in msb.get("pbrMetallicRoughness", {}):
        images[G.image_of(msb, "metallicRoughnessTexture")] = (refdir / "roughness.png").read_bytes()
    msb["extensions"] = dict(msd.get("extensions", {}))

    # ---- the face's shape keys' normals ----
    # each shape key's normal change worked out again from the shape it makes, smooth across the face (welded at UV
    # seams): this face's shut lid showed big pale and dark facets in a lit view, the blink's normals bending per face
    mb_ = G.mesh("base"); pb_ = mb_["primitives"][0]
    key = np.round(Vb, 6)
    _, weld = np.unique(key, axis=0, return_inverse=True); weld = weld.ravel()

    def smooth_normals(P):
        fn = np.cross(P[Fb[:, 1]] - P[Fb[:, 0]], P[Fb[:, 2]] - P[Fb[:, 0]])
        acc = np.zeros((weld.max() + 1, 3))
        for c_ in range(3):
            np.add.at(acc, weld[Fb[:, c_]], fn)
        n_ = acc[weld]
        return n_ / (np.linalg.norm(n_, axis=1, keepdims=True) + 1e-12)
    N0 = smooth_normals(Vb)
    redone = 0
    for i_, n_ in enumerate(mb_["extras"]["targetNames"]):
        t_ = pb_["targets"][i_]
        if "NORMAL" not in t_ or np.abs(Tb[n_]).max() < 1e-6:
            continue
        dN = (smooth_normals(Vb + Tb[n_]) - N0).astype(np.float32)
        dN[np.linalg.norm(Tb[n_], axis=1) < 1e-7] = 0          # untouched vertices keep their own normal
        a_ = G.j["accessors"][t_["NORMAL"]]
        assert "sparse" not in a_ and a_["componentType"] == 5126
        bv_ = G.j["bufferViews"][a_["bufferView"]]
        off = bv_.get("byteOffset", 0) + a_.get("byteOffset", 0)
        assert bv_.get("byteStride", 12) == 12
        G.b[off:off + dN.nbytes] = dN.tobytes()
        redone += 1
    print(f"SHAPE KEY NORMALS redone for {redone} keys")

    # ---- the closed lids' skin ----
    # the skin that shows only when the eye shuts (it lies in the upper lid's fold when open): this face's had been
    # painted a flat tone with streaks and showed as a pale block on the shut lid. The reference's same part (the same UV),
    # brought to this face's skin tone by the ratio of the two skins just around it.
    sk_b = G.image_of(msb)
    Ib = np.asarray(Image.open(io.BytesIO(glb_tex.image(G.j, bytes(G.b), sk_b))).convert("RGB")).astype(np.float32)
    H = Ib.shape[0]
    # the reference skin around the closed lids, placed at its own spot of the shared layout (outside the crop: this face)
    S0 = meta["skin_size"]; x0, y0, x1, y1 = meta["lidskin_box"]
    Id_full = np.zeros((S0, S0, 3), np.float32); have = np.zeros((S0, S0), np.float32)
    Id_full[y0:y1, x0:x1] = np.asarray(Image.open(refdir / "lidskin.png").convert("RGB")).astype(np.float32); have[y0:y1, x0:x1] = 1
    if S0 != H:
        Id_full = cv2.resize(Id_full, (H, H), interpolation=cv2.INTER_AREA); have = cv2.resize(have, (H, H))
    Id = Id_full * have[..., None] + Ib * (1 - have[..., None])
    disp = np.maximum(np.linalg.norm(Tb["eyeBlinkLeft"], axis=1), np.linalg.norm(Tb["eyeBlinkRight"], axis=1))
    wf = np.clip((disp[Fb].mean(1) - 0.0015) / 0.0025, 0, 1)
    wf *= (UVb[Fb].mean(1)[:, 0] > 0.7) & (Vb[Fb].mean(1)[:, 1] > eye_y - 0.007)      # the face's skin, the upper lid
    wmap = np.zeros((H, H), np.float32)
    for f_, w_ in zip(Fb[wf > 0.01], wf[wf > 0.01]):
        pts = np.round(UVb[f_] * H).astype(np.int32)
        cv2.fillPoly(wmap, [pts], float(w_))
    wmap = cv2.GaussianBlur(wmap, (0, 0), 6)
    core = (wmap > 0.1).astype(np.uint8)
    ring = (cv2.dilate(core, np.ones((61, 61), np.uint8)) > 0) & (core == 0)
    rb = cv2.GaussianBlur(Ib * ring[..., None], (0, 0), 40); rd = cv2.GaussianBlur(Id * ring[..., None], (0, 0), 40)
    gain = (rb + 1e-3) / (rd + 1e-3)
    gain = np.clip(gain, 0.5, 2.0)
    out = Ib * (1 - wmap[..., None]) + np.clip(Id * gain, 0, 255) * wmap[..., None]
    # the lips: a scanned head can come with dots of shine painted on its lips; the reference's lips hold their shine
    # from the light alone: the small bright
    # spots inside the lips (LIP_MASK, face-maker's lip mask in the skin's UV) are taken down to the lip colour around them
    lm = os.environ.get("LIP_MASK")
    if lm:
        mk = np.load(lm).astype(np.float32)
        if mk.shape[0] != H:
            mk = cv2.resize(mk, (H, H))
        mk = cv2.GaussianBlur(mk, (0, 0), 3)
        opened = cv2.morphologyEx(out.astype(np.float32), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
        smooth = cv2.GaussianBlur(opened, (0, 0), 4)
        lum = lambda a: a @ np.array([0.299, 0.587, 0.114], np.float32)
        speck = np.clip((lum(out) - lum(smooth)) / 18.0, 0, 1)[..., None] * mk[..., None]
        out = out * (1 - speck) + smooth * speck
        print(f"LIP SHINE DOTS taken down on {int((speck[..., 0] > 0.5).sum())} texels")
        # the dots were the light's, not the image's: the lips' normals were finely uneven, each bump catching its own
        # glint where smooth lips hold one soft highlight. The lip vertices' normals smoothed over their neighbours.
        pn = G.mesh("base")["primitives"][0]
        an = G.j["accessors"][pn["attributes"]["NORMAL"]]; bvn = G.j["bufferViews"][an["bufferView"]]
        offn = bvn.get("byteOffset", 0) + an.get("byteOffset", 0)
        assert bvn.get("byteStride", 12) == 12
        Nn = np.frombuffer(bytes(G.b[offn:offn + an["count"] * 12]), np.float32).reshape(-1, 3).astype(np.float64)
        px_ = np.clip((UVb * H).astype(int), 0, H - 1)
        onlip = np.load(lm)[px_[:, 1], px_[:, 0]] > 0.3
        lipw = np.zeros(weld.max() + 1, bool); lipw[weld[onlip]] = True
        # grow by two rings so the edge of the lips blends
        ew = np.concatenate([Fb[:, [0, 1]], Fb[:, [1, 2]], Fb[:, [2, 0]]]); ew = weld[ew]
        for _ in range(2):
            g_ = lipw.copy(); g_[ew[lipw[ew[:, 0]], 1]] = True; g_[ew[lipw[ew[:, 1]], 0]] = True; lipw = g_
        Nw = np.zeros((weld.max() + 1, 3)); np.add.at(Nw, weld, Nn)
        Nw /= np.linalg.norm(Nw, axis=1, keepdims=True) + 1e-12
        degw = np.bincount(ew.ravel(), minlength=len(Nw)).astype(np.float64)
        for _ in range(8):
            acc = np.zeros_like(Nw); np.add.at(acc, ew[:, 0], Nw[ew[:, 1]]); np.add.at(acc, ew[:, 1], Nw[ew[:, 0]])
            avg = (acc / np.maximum(degw, 1)[:, None] + Nw) / 2
            avg /= np.linalg.norm(avg, axis=1, keepdims=True) + 1e-12
            Nw[lipw] = avg[lipw]
        Nn[lipw[weld]] = Nw[weld][lipw[weld]]
        G.b[offn:offn + an["count"] * 12] = Nn.astype(np.float32).tobytes()
        print(f"LIP NORMALS smoothed on {int(lipw[weld].sum())} vertices")
    buf = io.BytesIO(); Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(buf, "PNG")
    images[sk_b] = buf.getvalue()
    print(f"CLOSED LID SKIN texels {int((wmap > 0.5).sum())}, tone ratio {np.median(gain[wmap > 0.5], axis=0).round(3)}")

    G.j["buffers"][0]["byteLength"] = len(G.b)
    glb_tex.save(opath, G.j, bytes(G.b), images)
    print("saved", opath)


if __name__ == "__main__":
    main(*sys.argv[1:4])
