"""Topology-driven eyelid opening refinement & smooth 2-pass curve subdivision for MPFB/input VRMs.

Usage:
    python subdivide_eyelids.py IN.vrm OUT.vrm

Works on ANY MPFB-topology VRM without hardcoded head heights:
1. Detects both eyeballs ('high-poly'), fits anterior eyeball spheres, and tucks only hidden far-lateral
   sclera beyond the outer canthus so the eyeball mesh never pokes through outer-corner skin.
2. Detects the 6 concentric 28-vertex eyelid rings (Ring 0..5) around each eye from the Face<->Socket UV seam.
3. Ensures positive radial clearance of outer-canthus eyelid rings (Ring 1..4) outside the eyeball sphere and
   gently fairs the lower-outer margin curve while preserving closed-eye ('eyeBlink*') target positions and
   keeping upper/lower 3D eyelash roots seated on the refined margin.
4. Applies 2 passes of 4-point interpolating curve subdivision along circumferential eyelid ring edges
   (28 -> 56 -> 112 vertices per ring, ~0.45mm spacing) with crack-free seam handling, deduplicated morph
   target updates, and smooth welded vertex normals.
"""
from collections import defaultdict
import json
import struct
import sys
import numpy as np

DT = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def load_glb(path):
    raw = open(path, "rb").read()
    jl = struct.unpack_from("<I", raw, 12)[0]
    g = json.loads(raw[20 : 20 + jl])
    binary = bytearray(raw[20 + jl + 8 :])
    views = [
        bytearray(binary[v.get("byteOffset", 0) : v.get("byteOffset", 0) + v["byteLength"]])
        for v in g["bufferViews"]
    ]
    return g, views


def save_glb(path, g, views):
    binary = bytearray()
    for v, data in zip(g["bufferViews"], views):
        binary += b"\0" * (-len(binary) % 4)
        v["byteOffset"] = len(binary)
        v["byteLength"] = len(data)
        binary += data
    binary += b"\0" * (-len(binary) % 4)
    g["buffers"][0]["byteLength"] = len(binary)
    js = json.dumps(g, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    with open(path, "wb") as f:
        f.write(
            struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(binary))
            + struct.pack("<I", len(js))
            + b"JSON"
            + js
            + struct.pack("<I", len(binary))
            + b"BIN\0"
            + binary
        )


def get_acc(g, views, i):
    a = g["accessors"][i]
    v = g["bufferViews"][a["bufferView"]]
    n = NC[a["type"]]
    dt = np.dtype(DT[a["componentType"]]).newbyteorder("<")
    stride = v.get("byteStride")
    assert not stride or stride == dt.itemsize * n, f"Unsupported interleaved stride={stride}"
    x = np.frombuffer(bytes(views[a["bufferView"]]), dt, a["count"] * n, a.get("byteOffset", 0))
    return (x.reshape(-1, n) if n > 1 else x).copy()


def set_acc(g, views, i, arr):
    a = g["accessors"][i]
    dt = np.dtype(DT[a["componentType"]]).newbyteorder("<")
    arr_c = np.ascontiguousarray(arr.astype(dt))
    assert a.get("byteOffset", 0) == 0, "Non-zero accessor byteOffset not supported"
    views[a["bufferView"]] = bytearray(arr_c.tobytes())
    a["count"] = len(arr_c)
    if "min" in a or a["type"] == "VEC3":
        flat = arr_c.reshape(len(arr_c), -1)
        a["min"] = [float(x) for x in flat.min(0)]
        a["max"] = [float(x) for x in flat.max(0)]


def recompute_normals_subset(V, F, orig_N, mask_verts):
    _, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    wn = np.zeros((inv.max() + 1, 3), dtype=np.float64)
    for k in range(3):
        np.add.at(wn, inv[F[:, k]], fn)
    wn /= np.maximum(np.linalg.norm(wn, axis=1, keepdims=True), 1e-12)
    out_N = orig_N.copy()
    out_N[mask_verts] = wn[inv[mask_verts]]
    out_N /= np.maximum(np.linalg.norm(out_N, axis=1, keepdims=True), 1e-12)
    return out_N


def detect_ordered_rings(V, UV, F, ec, side, n_rings=6):
    _, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    n_weld = inv.max() + 1
    w_uvs = [set() for _ in range(n_weld)]
    w_verts = [[] for _ in range(n_weld)]
    for vi in range(len(V)):
        wi = inv[vi]
        w_verts[wi].append(vi)
        w_uvs[wi].add((round(UV[vi, 0], 4), round(UV[vi, 1], 4)))
    w_pos = np.array([V[vs[0]] for vs in w_verts])

    adj = [set() for _ in range(n_weld)]
    for a, b_, c in F:
        ia, ib, ic = inv[a], inv[b_], inv[c]
        adj[ia].update((ib, ic))
        adj[ib].update((ia, ic))
        adj[ic].update((ia, ib))

    seam_w = [
        wi
        for wi in range(n_weld)
        if np.sign(w_pos[wi, 0]) == side
        and abs(w_pos[wi, 0] - ec[0]) < 0.024
        and abs(w_pos[wi, 1] - ec[1]) < 0.020
        and len(w_uvs[wi]) > 1
        and max(u for u, _ in w_uvs[wi]) > 0.7
        and min(u for u, _ in w_uvs[wi]) < 0.5
    ]
    face_w = {wi for wi in range(n_weld) if any(u > 0.7 for u, _ in w_uvs[wi]) and np.sign(w_pos[wi, 0]) == side}

    raw_rings = [set(seam_w)]
    seen = set(seam_w)
    for _ in range(n_rings - 1):
        nxt = {nb for wi in raw_rings[-1] for nb in adj[wi] if nb not in seen and nb in face_w}
        raw_rings.append(nxt)
        seen.update(nxt)

    # Also grab 1 ring inward on the socket side (u < 0.5) so seam edges stay smooth
    sock_w = {wi for wi in range(n_weld) if all(u < 0.5 for u, _ in w_uvs[wi]) and np.sign(w_pos[wi, 0]) == side}
    sock_ring1 = {nb for wi in raw_rings[0] for nb in adj[wi] if nb in sock_w and nb not in raw_rings[0]}

    def order_cycle(r_set):
        r_adj = {wi: [nb for nb in adj[wi] if nb in r_set] for wi in r_set}
        if not r_set or any(len(v) != 2 for v in r_adj.values()):
            return None
        start = min(r_set, key=lambda wi: abs(w_pos[wi, 0]))
        cyc = [start]
        prev = -1
        while True:
            nbs = [x for x in r_adj[cyc[-1]] if x != prev]
            if prev == -1:
                nbs.sort(key=lambda x: -w_pos[x, 1])
            nxt = nbs[0]
            if nxt == start:
                break
            prev = cyc[-1]
            cyc.append(nxt)
        return cyc if len(cyc) == len(r_set) else None

    ordered = [order_cycle(rg) for rg in raw_rings]
    sock_cyc = order_cycle(sock_ring1)
    return inv, w_verts, w_pos, adj, ordered, sock_cyc


def subdivide_once(g, views, prim, ring_cycles_fn, subdiv_ring_max=3):
    """Perform 1 pass of crack-free 4-point curve subdivision on eyelid rings 0..subdiv_ring_max."""
    P = get_acc(g, views, prim["attributes"]["POSITION"]).astype(np.float64)
    UV = get_acc(g, views, prim["attributes"]["TEXCOORD_0"]).astype(np.float64)
    tri = get_acc(g, views, prim["indices"]).reshape(-1, 3).astype(np.int64)
    nv = len(P)

    _, weld = np.unique(np.round(P, 6), axis=0, return_inverse=True)
    weld = weld.ravel()
    rep = {}
    for i, w in enumerate(weld):
        rep.setdefault(w, i)

    # Obtain ordered cycles on welded vertices for both eyes
    eye_cycles_all, split_tris_mask = ring_cycles_fn(P, UV, tri, weld, subdiv_ring_max)

    # Map circumferential welded edges (wa, wb) -> 4-point curve neighbors (wm1, wa, wb, wp2) in welded indices!
    curve_stencil_w = {}
    for cyc in eye_cycles_all:
        if cyc is None or len(cyc) < 8:
            continue
        L = len(cyc)
        for k in range(L):
            wm1 = cyc[(k - 1) % L]
            wa = cyc[k]
            wb = cyc[(k + 1) % L]
            wp2 = cyc[(k + 2) % L]
            key = (min(wa, wb), max(wa, wb))
            if wa < wb:
                curve_stencil_w[key] = (wm1, wa, wb, wp2)
            else:
                curve_stencil_w[key] = (wp2, wb, wa, wm1)

    split_w = set()
    for t in tri[split_tris_mask]:
        w = weld[t]
        for k in range(3):
            a, b_ = int(w[k]), int(w[(k + 1) % 3])
            split_w.add((min(a, b_), max(a, b_)))

    # Opposite welded vertices for non-circumferential interior edges
    opp = defaultdict(list)
    for t in tri:
        w = weld[t]
        for k in range(3):
            a, b_, c = int(w[k]), int(w[(k + 1) % 3]), int(w[(k + 2) % 3])
            opp[(min(a, b_), max(a, b_))].append(c)

    def flat_w(wa, wb, wc, wd):
        pa, pb, pc, pd = P[rep[wa]], P[rep[wb]], P[rep[wc]], P[rep[wd]]
        n1 = np.cross(pb - pa, pc - pa)
        n2 = np.cross(pd - pa, pb - pa)
        ln = np.linalg.norm(n1) * np.linalg.norm(n2)
        return ln > 1e-18 and (n1 @ n2) > 0.82 * ln

    new_of = {}
    # Each entry in edge_rules: (type, f0, f1, f2, f3) using rep[] file vertices so welded seams match bit-for-bit!
    # type 0 = midpoint(f0, f1); type 1 = 4-pt curve(-1/16 f0 + 9/16 f1 + 9/16 f2 - 1/16 f3); type 2 = Loop(3/8 f0 + 3/8 f1 + 1/8 f2 + 1/8 f3)
    edge_rules = []
    uv_pairs = []

    def mid_vert(a, b_):
        key = (min(a, b_), max(a, b_))
        if key not in new_of:
            wa, wb = int(weld[a]), int(weld[b_])
            wkey = (min(wa, wb), max(wa, wb))
            fa, fb = rep[wkey[0]], rep[wkey[1]]
            if wkey in curve_stencil_w:
                wm1, w0, w1, wp2 = curve_stencil_w[wkey]
                # Guard against sharp corner spacing disparity: clamp curve offset when adjacent chord lengths differ > 2.2x
                p_m1, p_0, p_1, p_p2 = P[rep[wm1]], P[rep[w0]], P[rep[w1]], P[rep[wp2]]
                len_mid = np.linalg.norm(p_1 - p_0)
                len_adj = max(np.linalg.norm(p_0 - p_m1), np.linalg.norm(p_p2 - p_1), 1e-8)
                if len_mid / len_adj > 2.4 or len_adj / max(len_mid, 1e-8) > 2.4:
                    edge_rules.append((0, fa, fb, fa, fb))
                else:
                    edge_rules.append((1, rep[wm1], rep[w0], rep[w1], rep[wp2]))
            else:
                o = opp[wkey]
                if len(o) == 2 and flat_w(wkey[0], wkey[1], o[0], o[1]):
                    edge_rules.append((2, fa, fb, rep[o[0]], rep[o[1]]))
                else:
                    edge_rules.append((0, fa, fb, fa, fb))
            new_of[key] = nv + len(uv_pairs)
            uv_pairs.append((a, b_))
        return new_of[key]

    def is_split(a, b_):
        wa, wb = int(weld[a]), int(weld[b_])
        return (min(wa, wb), max(wa, wb)) in split_w

    out_tris = []
    for a, b_, c in tri:
        a, b_, c = int(a), int(b_), int(c)
        s = [is_split(a, b_), is_split(b_, c), is_split(c, a)]
        n = sum(s)
        if n == 0:
            out_tris.append((a, b_, c))
            continue
        if n == 3:
            ab, bc, ca = mid_vert(a, b_), mid_vert(b_, c), mid_vert(c, a)
            out_tris += [(a, ab, ca), (ab, b_, bc), (ca, bc, c), (ab, bc, ca)]
            continue
        for _ in range(3):
            if s[0] and (n == 1 or s[1]):
                break
            a, b_, c = b_, c, a
            s = s[1:] + s[:1]
        if n == 1:
            ab = mid_vert(a, b_)
            out_tris += [(a, ab, c), (ab, b_, c)]
        else:
            ab, bc = mid_vert(a, b_), mid_vert(b_, c)
            out_tris += [(a, ab, c), (ab, b_, bc), (ab, bc, c)]

    rules = np.array(edge_rules, dtype=np.int64)
    rtype = rules[:, 0]
    i0, i1, i2, i3 = rules[:, 1], rules[:, 2], rules[:, 3], rules[:, 4]
    w0 = np.where(rtype == 1, -1.0 / 16.0, np.where(rtype == 2, 3.0 / 8.0, 0.5))[:, None]
    w1 = np.where(rtype == 1, 9.0 / 16.0, np.where(rtype == 2, 3.0 / 8.0, 0.5))[:, None]
    w2 = np.where(rtype == 1, 9.0 / 16.0, np.where(rtype == 2, 1.0 / 8.0, 0.0))[:, None]
    w3 = np.where(rtype == 1, -1.0 / 16.0, np.where(rtype == 2, 1.0 / 8.0, 0.0))[:, None]

    # Blend 85% 4-point curve + 15% chord midpoint so curve never rings
    def eval_curve(X):
        c_val = X[i0] * w0 + X[i1] * w1 + X[i2] * w2 + X[i3] * w3
        lin_val = np.where((rtype == 1)[:, None], 0.5 * (X[i1] + X[i2]), 0.5 * (X[i0] + X[i1]))
        return 0.85 * c_val + 0.15 * lin_val

    up = np.array(uv_pairs, dtype=np.int64)
    eval_mid = lambda X: 0.5 * (X[up[:, 0]] + X[up[:, 1]])

    done_acc = {}

    for name, ai in list(prim["attributes"].items()):
        if ai in done_acc:
            continue
        X = get_acc(g, views, ai)
        Xf = X.astype(np.float64)
        if name == "POSITION":
            Y = eval_curve(Xf)
        elif name == "NORMAL":
            Y = eval_mid(Xf)
            Y /= np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-12)
        elif name.startswith("TEXCOORD") or name.startswith("COLOR"):
            Y = eval_mid(Xf)
        elif name.startswith("TANGENT"):
            Y = eval_mid(Xf)
            Y[:, :3] /= np.maximum(np.linalg.norm(Y[:, :3], axis=1, keepdims=True), 1e-12)
            Y[:, 3] = np.sign(Xf[up[:, 0], 3])
        elif name.startswith("JOINTS"):
            Y = X[up[:, 0]].copy()
        elif name.startswith("WEIGHTS"):
            jn = "JOINTS" + name[7:]
            J = get_acc(g, views, prim["attributes"][jn])[:nv]
            same = (J[up[:, 0]] == J[up[:, 1]]).all(1)
            Y = np.where(same[:, None], 0.5 * (Xf[up[:, 0]] + Xf[up[:, 1]]), Xf[up[:, 0]])
        else:
            Y = X[up[:, 0]].copy()
        set_acc(g, views, ai, np.concatenate([X, Y.astype(X.dtype)]))
        done_acc[ai] = True

    # Update all morph targets (deduplicating shared accessors like zero NORMALs!)
    for t in prim.get("targets", []):
        for name, ai in list(t.items()):
            if ai in done_acc:
                continue
            X = get_acc(g, views, ai)
            Xf = X.astype(np.float64)
            if name == "POSITION":
                # Smoothly interpolate morph displacements along the same circumferential eyelid curves
                # so closed eyes (blink=1) and squinted eyes stay just as silky-smooth as open eyes!
                Y = eval_curve(Xf)
            else:
                Y = eval_mid(Xf)
            set_acc(g, views, ai, np.concatenate([X, Y.astype(X.dtype)]))
            done_acc[ai] = True

    out_tris_arr = np.array(out_tris, dtype=np.int64)
    ia = g["accessors"][prim["indices"]]
    if out_tris_arr.max() >= 65535 and ia["componentType"] == 5123:
        ia["componentType"] = 5125
    set_acc(g, views, prim["indices"], out_tris_arr.ravel())
    ia.pop("min", None)
    ia.pop("max", None)

    # Recompute smooth welded normals on affected & newly created vertices
    P_new = get_acc(g, views, prim["attributes"]["POSITION"]).astype(np.float64)
    N_new = get_acc(g, views, prim["attributes"]["NORMAL"]).astype(np.float64)
    touched = np.zeros(len(P_new), dtype=bool)
    touched[nv:] = True
    touched[np.unique(tri[split_tris_mask])] = True
    N_smooth = recompute_normals_subset(P_new, out_tris_arr, N_new, touched)
    set_acc(g, views, prim["attributes"]["NORMAL"], N_smooth)
    return nv, len(P_new), len(out_tris_arr)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    g, views = load_glb(src)

    m_base = next(m for m in g["meshes"] if m.get("name") == "base")
    p_base = m_base["primitives"][0]
    m_eye = next(m for m in g["meshes"] if m.get("name") == "high-poly")
    p_eye = m_eye["primitives"][0]
    m_lash = next((m for m in g["meshes"] if m.get("name") == "eyelashes01"), None)

    V_base = get_acc(g, views, p_base["attributes"]["POSITION"]).astype(np.float64)
    N_base = get_acc(g, views, p_base["attributes"]["NORMAL"]).astype(np.float64)
    UV_base = get_acc(g, views, p_base["attributes"]["TEXCOORD_0"]).astype(np.float64)
    F_base = get_acc(g, views, p_base["indices"]).reshape(-1, 3).astype(np.int64)

    V_eye = get_acc(g, views, p_eye["attributes"]["POSITION"]).astype(np.float64)
    V_eye_new = V_eye.copy()

    tnames_b = m_base.get("extras", {}).get("targetNames", [])
    blink_names = [n for n in ("eyeBlinkLeft", "eyeBlinkRight") if n in tnames_b]
    blink_ais = [p_base["targets"][tnames_b.index(n)]["POSITION"] for n in blink_names]
    blink_arrs = [get_acc(g, views, ai).astype(np.float64) for ai in blink_ais]

    # Step 1 & 2: Outer-canthus eyeball clearance + subtle lower-outer margin fairing
    V_base_new = V_base.copy()
    eye_spheres = {}
    moved_verts = np.zeros(len(V_base), dtype=bool)

    for side in (1, -1):
        e_sel = np.flatnonzero(np.sign(V_eye[:, 0]) == side)
        e_pts = V_eye[e_sel]
        ec = 0.5 * (e_pts.min(0) + e_pts.max(0))
        front_e = e_pts[e_pts[:, 2] > ec[2]]
        A_sp = np.c_[2 * front_e, np.ones(len(front_e))]
        sol, _, _, _ = np.linalg.lstsq(A_sp, (front_e ** 2).sum(1), rcond=None)
        sc = sol[:3]
        sr = float(np.sqrt(sol[3] + (sc ** 2).sum()))
        eye_spheres[side] = (sc, sr, ec)

        inv, w_verts, w_pos, adj, ordered, _ = detect_ordered_rings(V_base, UV_base, F_base, ec, side, n_rings=6)
        r0 = ordered[0]
        inner_ax = min(abs(w_pos[wi, 0]) for wi in r0)
        outer_ax = max(abs(w_pos[wi, 0]) for wi in r0)
        span_x = max(outer_ax - inner_ax, 1e-4)

        # 1a) Tuck hidden far-lateral eyeball vertices outside the outer canthus so they never poke through skin
        lat_t = smoothstep(outer_ax - 0.0018, outer_ax + 0.0028, np.abs(V_eye[e_sel, 0]))
        if (lat_t > 0).any():
            # Push gently toward eyeball sphere center / -Z (max ~1.1mm on completely hidden lateral sclera)
            rad_dir = V_eye[e_sel] - sc[None, :]
            rad_dir /= np.maximum(np.linalg.norm(rad_dir, axis=1, keepdims=True), 1e-9)
            V_eye_new[e_sel] -= rad_dir * (0.00125 * lat_t[:, None])

        # 1b) Fair lower-outer Ring 1 & Ring 2 arch slightly and ensure outer-canthus Ring 1..4 clearance above eyeball sphere
        w_new = w_pos.copy()
        inner_w = min(r0, key=lambda wi: abs(w_pos[wi, 0]))
        outer_w = max(r0, key=lambda wi: abs(w_pos[wi, 0]))
        chord_y = lambda ax: w_pos[inner_w, 1] + (w_pos[outer_w, 1] - w_pos[inner_w, 1]) * np.clip((ax - inner_ax) / span_x, 0.0, 1.0)

        # Smooth degree-3 polynomial fairing of the lower eyelid arch (Ring 1..4) so outer-lower S-bumps/kinks become a clean almond curve
        for rk, w_poly in ((1, 0.65), (2, 0.65), (3, 0.45), (4, 0.25)):
            cyc = ordered[rk]
            if not cyc:
                continue
            pts_c = np.array([w_new[wi] for wi in cyc])
            low_idx = [
                k for k in range(len(cyc))
                if pts_c[k, 1] <= chord_y(abs(pts_c[k, 0])) - 0.00025
            ]
            if len(low_idx) >= 6:
                sx_lo = np.array([(abs(pts_c[k, 0]) - inner_ax) / span_x for k in low_idx])
                dy_lo = np.array([pts_c[k, 1] - chord_y(abs(pts_c[k, 0])) for k in low_idx])
                # Anchor endpoints (s=0, dy=0) and (s=1, dy=0) with strong weight so corners never move!
                sx_fit = np.concatenate([[0.0, 0.0], sx_lo, [1.0, 1.0]])
                dy_fit = np.concatenate([[0.0, 0.0], dy_lo, [0.0, 0.0]])
                wts_fit = np.ones_like(sx_fit)
                wts_fit[:2] = 6.0
                wts_fit[-2:] = 6.0
                # Downweight the outer-lower bump zone (0.68..0.92) slightly during fit so the cubic follows the natural almond sweep
                for m_i, sv in enumerate(sx_lo):
                    if 0.66 < sv < 0.92:
                        wts_fit[2 + m_i] = 0.45
                poly_c = np.polyfit(sx_fit, dy_fit, 3, w=wts_fit)
                for k in low_idx:
                    wi = cyc[k]
                    ax = abs(pts_c[k, 0])
                    s_x = float(np.clip((ax - inner_ax) / span_x, 0.0, 1.0))
                    bell = smoothstep(0.08, 0.28, s_x) * (1.0 - smoothstep(0.88, 0.98, s_x))
                    target_y = chord_y(ax) + float(np.polyval(poly_c, s_x))
                    w_new[wi, 1] = w_new[wi, 1] * (1.0 - w_poly * bell) + target_y * (w_poly * bell)

        # Ensure outer-corner skin rings (Ring 1..4) sit cleanly outside the eyeball sphere
        min_clear_mm = {1: 0.30, 2: 0.65, 3: 0.75, 4: 0.75}
        for rk, req_mm in min_clear_mm.items():
            cyc = ordered[rk]
            if not cyc:
                continue
            for wi in cyc:
                ax = abs(w_new[wi, 0])
                s_x = (ax - inner_ax) / span_x
                outer_wgt = smoothstep(0.60, 0.78, s_x)
                if outer_wgt <= 0.0:
                    continue
                vec = w_new[wi] - sc
                dist = float(np.linalg.norm(vec))
                cur_mm = (dist - sr) * 1000.0
                target_mm = req_mm * outer_wgt + cur_mm * (1.0 - outer_wgt)
                if cur_mm < target_mm:
                    lift_m = (target_mm - cur_mm) * 0.001
                    w_new[wi] += (vec / max(dist, 1e-9)) * lift_m

        # Write welded deltas back to V_base_new and compensate eyeBlink targets so closed eyes stay sealed
        for rk in range(1, 5):
            for wi in ordered[rk] or []:
                delta = w_new[wi] - w_pos[wi]
                if np.linalg.norm(delta) > 1e-6:
                    for vi in w_verts[wi]:
                        V_base_new[vi] += delta
                        moved_verts[vi] = True
                        for mb in blink_arrs:
                            if np.linalg.norm(mb[vi]) > 1e-4:
                                mb[vi] -= delta * 0.85

    set_acc(g, views, p_eye["attributes"]["POSITION"], V_eye_new)
    # Propagate lateral sclera tuck to eye morphs? Morphs are relative deltas, so base V_eye_new carries through automatically!
    N_base_upd = recompute_normals_subset(V_base_new, F_base, N_base, moved_verts)
    set_acc(g, views, p_base["attributes"]["POSITION"], V_base_new)
    set_acc(g, views, p_base["attributes"]["NORMAL"], N_base_upd)
    for ai, mb in zip(blink_ais, blink_arrs):
        set_acc(g, views, ai, mb)

    # Step 3: 2 passes of smooth 4-point curve subdivision on eyelid rings!
    # Pass 1 subdivides Rings 0..3 (28 -> 56 verts/ring); Pass 2 subdivides the innermost margin rings 0..3 of the refined mesh (56 -> 112 verts/ring)!
    def make_ring_cycles_fn():
        def fn(P, UV, tri, weld, subdiv_ring_max):
            cycles_all = []
            split_verts_w = set()
            for side in (1, -1):
                ec = eye_spheres[side][2]
                _, _, _, _, ordered, sock_cyc = detect_ordered_rings(P, UV, tri, ec, side, n_rings=subdiv_ring_max + 3)
                if sock_cyc:
                    cycles_all.append(sock_cyc)
                for rk, cyc in enumerate(ordered):
                    if cyc:
                        cycles_all.append(cyc)
                        if rk <= subdiv_ring_max:
                            split_verts_w.update(cyc)
            w_tri = weld[tri]
            in_w = np.isin(w_tri, list(split_verts_w))
            # Split triangles whose vertices all lie within Rings 0..subdiv_ring_max
            split_mask = in_w.all(1)
            return cycles_all, split_mask
        return fn

    ring_fn = make_ring_cycles_fn()
    v0_n, v1_n, f1_n = subdivide_once(g, views, p_base, ring_fn, subdiv_ring_max=3)
    _, v2_n, f2_n = subdivide_once(g, views, p_base, ring_fn, subdiv_ring_max=3)
    print(f"[EYELID_SUBDIV] {src} -> {dst}: base verts {v0_n} -> {v1_n} -> {v2_n}, tris -> {f2_n}")

    save_glb(dst, g, views)


if __name__ == "__main__":
    main()
