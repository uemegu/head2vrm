"""Pink, wet lower-lid margin (the "waterline") for the reference face's VRM.

The lower lid has a 1-2 mm thick margin; behind the lash line it is mucosa (pink, always wet) and it touches the
eyeball through a tear meniscus. From straight in front the margin faces up and shows as a thin line; from above
(or when the eye looks up) it widens into a band. In the mesh the margin is the strip of faces along the lower edge
of the eye opening whose normals point up; painting just those faces (in the skin image) and making them glossy
(in the roughness image) gives that angle-dependent look in any viewer.

  python waterline.py IN.vrm OUT.vrm [--show]     --show paints the selected faces flat green (to check the choice)

Selection (rest pose, the face mesh 'base'): faces within REACH mm below the eye opening's lower edge, on the face
UV island, whose normal points up by more than UP (cos of the angle from straight up).
"""
import io
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_here = Path(__file__).resolve().parent   # glb_tex.py:
sys.path.insert(0, str(next(c for c in (_here.parent / "tripo/look", _here.parents[1] / "claude-face/tripo/look") if c.exists())))
import glb_tex  # noqa: E402

_e = lambda k, d: type(d)(os.environ.get(k, d))
# In the middle of the lower lid the mesh has a flat up-facing margin ~3.75 mm deep (normal.y 0.99) from the eyeball
# to the front of the lid, then rounds over (normal.y 0.8 -> 0.3) into the lid's front face (measured, README §8).
REACH = _e("WL_REACH", 4.8)       # mm from the opening's edge (the face/socket UV seam) that can be margin
SHELF = (0.80, 0.92)              # normal.y ramp: above this the face is the flat margin (mucosa)
ROUND_W = _e("WL_ROUNDW", 1.0)  # mm in front of the flat margin that count as its rounded front corner
COLOR = tuple(float(c) for c in os.environ.get("WL_COLOR", "196,118,114").split(","))   # mucosa (sRGB)
MIX = _e("WL_MIX", 0.70)          # how much of the mucosa colour replaces the skin on the flat margin
ROUND_MUL = tuple(float(c) for c in os.environ.get("WL_RMUL", "0.95,0.92,0.92").split(","))  # the rounded edge: a little darker, rose
# The front face's top band, just below the lid's edge, along the whole lower lid: the input's own bake had it darker than
# the skin and leaning rose (L* -4, b* -1..-2.5 at 0.2-0.6 mm, lidprofile.py PART=outer); the 11-25 clean-up painted
# it over with clean skin, and it rendered lighter than the skin (+2..+5).
RIM_W = _e("WL_RIMW", 0.7)        # mm down the front face from the lid's top edge (1.0 left the nose side 4-5 too dark at 0.6 mm)
RIM_MUL = tuple(float(c) for c in os.environ.get("WL_RIMMUL", "0.83,0.78,0.78").split(","))
ROUGH = _e("WL_ROUGH", 0.16)      # roughness on the flat margin (wet)
ROUGH_ROUND = _e("WL_ROUGHR", 0.32)   # and on the rounded edge


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mesh(j, b, name):
    m = next(x for x in j["meshes"] if x["name"] == name)
    p = m["primitives"][0]
    A = lambda k: glb_tex.accessor(j, b, p["attributes"][k]).astype(np.float64)
    return A("POSITION"), A("TEXCOORD_0"), glb_tex.accessor(j, b, p["indices"]).astype(np.int64).reshape(-1, 3), p


def select(j, b):
    V, UV, F, _ = mesh(j, b, "base")
    E, _, _, _ = mesh(j, b, "high-poly")
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12          # outward (the winding faces out: cheek normals point +z)
    c = V[F].mean(1)
    face_isl = UV[F].mean(1)[:, 0] > 0.7
    # the eye opening: positions where the face UV island meets another island (glTF splits the vertex there)
    key = np.round(V, 6)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    onface = np.zeros(inv.max() + 1, bool); offface = np.zeros(inv.max() + 1, bool)
    np.logical_or.at(onface, inv, UV[:, 0] > 0.7)
    np.logical_or.at(offface, inv, UV[:, 0] <= 0.7)
    seam_pos = onface & offface
    shelf = np.zeros(len(F)); rnd = np.zeros(len(F)); rim = np.zeros(len(F))
    info = []
    from scipy.spatial import cKDTree
    for side in (1, -1):
        e = E[np.sign(E[:, 0]) == side]
        ec = (e.min(0) + e.max(0)) / 2
        seam = np.flatnonzero(seam_pos[inv] & (np.sign(V[:, 0]) == side) & (np.abs(V[:, 0] - ec[0]) < 0.018)
                              & (np.abs(V[:, 1] - ec[1]) < 0.010) & (V[:, 2] > ec[2] - 0.004))
        if len(seam) < 10:
            info.append((side, len(seam), 0)); continue
        d, _ = cKDTree(V[seam]).query(c)
        near = (np.sign(c[:, 0]) == side) & (d < REACH / 1000) & (c[:, 1] < ec[1]) & face_isl
        ws = smooth(SHELF[0], SHELF[1], n[:, 1]) * near
        # the rounded front corner: per 0.6 mm column, the faces up to ROUND_W mm in front of where the flat margin ends
        # that still face at least a little upwards
        wr = np.zeros(len(F))
        bins = np.floor((c[:, 0] - ec[0]) / 0.0006).astype(int)
        for k in np.unique(bins[near]):
            col = near & (bins == k)
            flat = col & (ws > 0.5)
            if not flat.any():
                continue
            edge = d[flat].max()
            w = col & (d > edge - 0.0002) & (n[:, 1] > 0.0)
            wr[w] = np.maximum(wr[w], (1 - smooth(edge, edge + ROUND_W / 1000, d[w])) * (1 - ws[w]))
        # the front face's top band: per column, from the lid's top edge (the highest face on the lower lid in front of
        # the eye) down RIM_W mm, faces turned towards the camera
        wt = np.zeros(len(F))
        low = seam[V[seam, 1] < ec[1] - 0.001]              # the opening's lower edge
        xa, xb = V[low, 0].min() + 0.0006, V[low, 0].max() - 0.0006
        lid = (np.sign(c[:, 0]) == side) & face_isl & (c[:, 0] > xa) & (c[:, 0] < xb) & (c[:, 1] < ec[1] - 0.001) \
            & (c[:, 1] > ec[1] - 0.012) & (c[:, 2] > ec[2])
        for k in np.unique(bins[lid]):
            col = lid & (bins == k)
            top = c[col, 1].max()
            w = col & (n[:, 2] > 0.2) & (c[:, 1] > top - RIM_W / 1000 - 0.0003)
            wt[w] = np.maximum(wt[w], smooth(top - RIM_W / 1000, top - 0.0001, c[w, 1]))
        shelf = np.maximum(shelf, ws)
        rnd = np.maximum(rnd, wr)
        rim = np.maximum(rim, wt * (1 - ws))
        info.append((side, len(seam), int(near.sum()), int((ws > 0.5).sum()), int((wr > 0.5).sum()), int((wt > 0.5).sum())))
    return V, UV, F, (shelf, rnd, rim), info


def raster(UV, F, w, size):
    """per-face weights painted into UV space (max where faces overlap)"""
    m = np.zeros((size, size), np.float32)
    for f, wf in zip(F, w):
        if wf <= 0.01:
            continue
        pts = np.round(UV[f] * size).astype(np.int32)
        x0, y0 = np.maximum(pts.min(0) - 1, 0)
        x1, y1 = np.minimum(pts.max(0) + 2, size)
        tmp = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(tmp, [pts - [x0, y0]], 1)
        m[y0:y1, x0:x1] = np.maximum(m[y0:y1, x0:x1], tmp * float(wf))
    return m


def main(src, dst, show=False):
    j, b = glb_tex.load(src)
    V, UV, F, (shelf, rnd, rim), info = select(j, b)
    print("faces (side, seam verts, near, flat margin, rounded edge, front top band):", info)
    images = {}
    # the face's colour and roughness images: whatever the face mesh's material uses (names differ per person:
    # skin_body_v2, skin_nolash, skin_mouth, ...)
    base_mat = j["materials"][next(x for x in j["meshes"] if x["name"] == "base")["primitives"][0]["material"]]
    pbr = base_mat.get("pbrMetallicRoughness", {})
    img_of = lambda t: j["images"][j["textures"][t["index"]]["source"]].get("name")
    skin_names = [img_of(pbr["baseColorTexture"])]
    rough_name = img_of(pbr["metallicRoughnessTexture"]) if "metallicRoughnessTexture" in pbr else None
    for name in skin_names:
        im = np.asarray(Image.open(io.BytesIO(glb_tex.image(j, b, name))).convert("RGB")).astype(np.float64)
        H = im.shape[0]
        ms = cv2.GaussianBlur(raster(UV, F, shelf, H), (0, 0), 1.2)[..., None]
        mr = cv2.GaussianBlur(raster(UV, F, rnd, H), (0, 0), 1.2)[..., None]
        mt = cv2.GaussianBlur(raster(UV, F, rim, H), (0, 0), 1.2)[..., None]
        if show:
            out = im * (1 - ms - mr - mt).clip(0, 1) + np.array([0, 255, 0.]) * ms + np.array([255, 0, 255.]) * mr + np.array([0, 160, 255.]) * mt
        else:
            out = im * (1 - MIX * ms) + np.array(COLOR) * MIX * ms
            out = out * (1 - mr * (1 - np.array(ROUND_MUL)))
            out = out * (1 - mt * (1 - np.array(RIM_MUL)))
        buf = io.BytesIO(); Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(buf, "PNG")
        images[name] = buf.getvalue()
    if not show and rough_name:
        r = np.asarray(Image.open(io.BytesIO(glb_tex.image(j, b, rough_name))).convert("RGB")).astype(np.float64)
        H = r.shape[0]
        ms = cv2.GaussianBlur(raster(UV, F, shelf, H), (0, 0), 1.2)
        mr = cv2.GaussianBlur(raster(UV, F, rnd, H), (0, 0), 1.2)
        g = r[..., 1]
        g = g * (1 - ms) + ROUGH * 255 * ms                     # glTF roughness is the G channel
        g = g * (1 - mr) + np.minimum(g, ROUGH_ROUND * 255) * mr
        r[..., 1] = g
        buf = io.BytesIO(); Image.fromarray(np.clip(r, 0, 255).astype(np.uint8)).save(buf, "PNG")
        images[rough_name] = buf.getvalue()
    glb_tex.save(dst, j, b, images)
    print("saved", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--show" in sys.argv)
