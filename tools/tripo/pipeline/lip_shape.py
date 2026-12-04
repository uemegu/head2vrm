"""The lips' outline redrawn in the texture: thinner, tapering evenly from the middle to the corners as the reference's do.

usage: lip_shape.py IN.vrm OUT.vrm PERSON_OUT_DIR      (after lip_clean.py, before mirror_mouth.py)
  SHAPE_T: the lips' total thickness over the mouth's width at 10 places across (s = -0.45 .. 0.45), the reference closed
           photo's (colour, ref_codex/neutral.png): 0.061 0.205 0.324 0.403 0.413 0.392 0.396 0.317 0.215 0.085
  SHAPE_K (0.65): times that
  SHAPE_UP (0.39): the upper lip's share of the thickness (the reference's, MediaPipe); SHAPE_FEATHER (0.25): mm the edge is eased over

Why: the closed lips were thick in the middle and fell to thin tails at both ends. In this unlit input look the lips' outline is the texture's lip colour, so it is drawn here: every texel of the mouth's front
(the strip between the seam rows, the lips' inner sides, is left) gets its place on the closed face, its height above or below
the seam (the middle of the two seam rows) at its place across, and is lip where that is within the target's upper / lower
height there, skin outside (the skin's colour from the skin round the lips, its fine lines kept).
"""
import io, json, os, struct, sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

src, dst, O = sys.argv[1:4]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from mouth_y import mouth_y
YM = mouth_y(O)   # the mouth's height (mouth_y.py)
T10 = np.array([float(x) for x in os.environ.get('SHAPE_T', '0.061 0.205 0.324 0.403 0.413 0.392 0.396 0.317 0.215 0.085').split()])
K = float(os.environ.get('SHAPE_K', 0.65)); UPF = float(os.environ.get('SHAPE_UP', 0.39)); FEA = float(os.environ.get('SHAPE_FEATHER', 0.25)) / 1000
raw = open(src, 'rb').read(); jl = struct.unpack_from('<I', raw, 12)[0]
g = json.loads(raw[20:20 + jl]); binary = raw[20 + jl + 8:]
views = [bytearray(binary[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]) for v in g['bufferViews']]
DT = {5126: '<f4', 5125: '<u4', 5123: '<u2'}; NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3}


def acc(i):
    a = g['accessors'][i]; n = NC[a['type']]
    x = np.frombuffer(bytes(views[a['bufferView']]), DT[a['componentType']], a['count'] * n, a.get('byteOffset', 0))
    return x.reshape(-1, n) if n > 1 else x


head = next(n for n in g['nodes'] if n.get('name') == 'Human'); prim = g['meshes'][head['mesh']]['primitives'][0]
P = acc(prim['attributes']['POSITION']).astype(float); UV = acc(prim['attributes']['TEXCOORD_0']).astype(float)
T = acc(prim['indices']).reshape(-1, 3).astype(int)
img_i = g['textures'][g['materials'][prim['material']]['pbrMetallicRoughness']['baseColorTexture']['index']]['source']
im = Image.open(io.BytesIO(bytes(views[g['images'][img_i]['bufferView']]))); mode = im.mode
a = np.asarray(im.convert('RGBA')).astype(np.float32); H, W = a.shape[:2]; rgb = a[..., :3].copy()

# the seam: the middle of the two seam rows, as a height (y) and depth (z) at each place across; the corners: the rows' ends
co = np.load(f'{O}/uvmesh.npz')['co']; sc = np.load(f'{O}/mouthfit/seam_curve.npz')
B2G = lambda c: np.stack([c[:, 0], c[:, 2], -c[:, 1]], 1)
RU = B2G(co[sc['rowU']]); RU = RU[np.argsort(RU[:, 0])]; RL = B2G(co[sc['rowL']]); RL = RL[np.argsort(RL[:, 0])]
xa = max(RU[0, 0], RL[0, 0]); xb = min(RU[-1, 0], RL[-1, 0])
xs_ = np.linspace(xa, xb, 200)
seam_y = (np.interp(xs_, RU[:, 0], RU[:, 1]) + np.interp(xs_, RL[:, 0], RL[:, 1])) / 2
cA = (RU[0] + RL[0]) / 2; cB = (RU[-1] + RL[-1]) / 2; Wm = np.linalg.norm(cB[:2] - cA[:2]); xc = (cA[0] + cB[0]) / 2
# the target: symmetric, zero at the corners, smooth (a monotone cubic through the reference's ten places)
s10 = np.linspace(-0.45, 0.45, 10); t10 = (T10 + T10[::-1]) / 2 * K
tot = PchipInterpolator(np.r_[-0.5, s10, 0.5], np.r_[0.0, t10, 0.0])
hU = lambda s: UPF * tot(np.clip(s, -0.5, 0.5)) * Wm
hL = lambda s: (1 - UPF) * tot(np.clip(s, -0.5, 0.5)) * Wm
print(f'LIP_SHAPE mouth {Wm * 1000:.1f} mm wide; the middle {hU(0) * 1000:.2f} mm up, {hL(0) * 1000:.2f} mm down (x{K})')

# the texels of the mouth's front: each triangle round the mouth, rasterised in UV, its texels' places on the closed face
zf = P[(np.abs(P[:, 0]) < 0.01) & (np.abs(P[:, 1] - YM) < 0.01), 2].max()
near = (np.abs(P[:, 0] - xc) < Wm * 0.8) & (np.abs(P[:, 1] - np.interp(P[:, 0], xs_, seam_y)) < 0.02) & (P[:, 2] > zf - 0.025)   # the lower lip's underside recedes: a shallow cut left its old colour
Tn = T[near[T].all(1)]
# the lips' own island: the copies of the rows' vertices (each row point's copy nearest the other row's) and texels near them
tr = cKDTree(P)
ru = [UV[tr.query_ball_point(x, 2e-5)] * [W, H] for x in RU]; rl = [UV[tr.query_ball_point(x, 2e-5)] * [W, H] for x in RL]
ru = [c for c in ru if len(c)]; rl = [c for c in rl if len(c)]
allL = np.vstack(rl); U_ = np.array([c[np.argmin(cKDTree(allL).query(c)[0])] for c in ru]); L_ = np.array([c[np.argmin(cKDTree(U_).query(c)[0])] for c in rl])
rowtree = cKDTree(np.vstack([U_, L_]))
strip = Image.new('L', (W, H), 0); ImageDraw.Draw(strip).polygon([tuple(p) for p in np.vstack([U_, L_[::-1]])], fill=255)
strip = cv2.dilate(np.asarray(strip), np.ones((3, 3), np.uint8)) > 0
pix, pos = [], []
for t in Tn:
    uv = UV[t] * [W, H]
    if rowtree.query(uv.mean(0))[0] > 220: continue                      # another island
    x0, y0 = np.floor(uv.min(0)).astype(int); x1, y1 = np.ceil(uv.max(0)).astype(int)
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
    (ax, ay), (bx, by), (cx_, cy_) = uv
    den = (by - cy_) * (ax - cx_) + (cx_ - bx) * (ay - cy_)
    if abs(den) < 1e-12: continue
    l1 = ((by - cy_) * (gx - cx_) + (cx_ - bx) * (gy - cy_)) / den; l2 = ((cy_ - ay) * (gx - cx_) + (ax - cx_) * (gy - cy_)) / den; l3 = 1 - l1 - l2
    m = (l1 >= -0.02) & (l2 >= -0.02) & (l3 >= -0.02)
    if not m.any(): continue
    pix.append(np.stack([(gx[m] - .5).astype(int), (gy[m] - .5).astype(int)], 1))
    pos.append(l1[m, None] * P[t[0]] + l2[m, None] * P[t[1]] + l3[m, None] * P[t[2]])
pix = np.vstack(pix); pos = np.vstack(pos)
ok = (pix[:, 0] >= 0) & (pix[:, 1] >= 0) & (pix[:, 0] < W) & (pix[:, 1] < H) & ~strip[np.clip(pix[:, 1], 0, H - 1), np.clip(pix[:, 0], 0, W - 1)]
pix, pos = pix[ok], pos[ok]
s = (pos[:, 0] - xc) / Wm
d = pos[:, 1] - np.interp(pos[:, 0], xs_, seam_y)
lim = np.where(d >= 0, hU(s), hL(s))
alpha_t = np.clip(0.5 + (lim - np.abs(d)) / (2 * FEA), 0, 1) * (np.abs(s) < 0.5)
A = np.zeros((H, W), np.float32); Wt = np.zeros((H, W), np.float32)
np.add.at(A, (pix[:, 1], pix[:, 0]), alpha_t); np.add.at(Wt, (pix[:, 1], pix[:, 0]), 1)
cov = Wt > 0; A[cov] /= Wt[cov]

# colours: the lips' (evened from the texels well inside the new outline) and the skin's (from the skin round the lips)
lab = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
def even(region, sigma):
    # where none of the region is near, a wider reach (x4, then x16): a short chin's pinkish skin below the lower lip's middle had
    # no skin texel within reach and kept the old lip's fading edge as a pink drip below the new outline
    w_ = region.astype(np.float32); out_ = rgb.copy(); todo_ = np.ones(rgb.shape[:2], bool)
    for k in (1, 4, 16):
        num = cv2.GaussianBlur(rgb * w_[..., None], (0, 0), sigma * k); den = cv2.GaussianBlur(w_, (0, 0), sigma * k)
        ok_ = todo_ & (den > 0.03); out_[ok_] = num[ok_] / den[ok_, None]; todo_ &= ~ok_
    return out_
redness = lab[..., 1]
lipish = cov & (A > 0.95)
skin_a = np.median(redness[cov & (A < 0.01)]); lip_a = np.median(redness[lipish])
skin_src = cov & (A < 0.01) & (redness < skin_a + 0.25 * (lip_a - skin_a)) & (cv2.dilate((redness > skin_a + 0.25 * (lip_a - skin_a)).astype(np.uint8), np.ones((13, 13), np.uint8)) == 0)   # skin away from the old lips' colour
lum = rgb.mean(2); fine = np.clip(lum - cv2.GaussianBlur(lum, (0, 0), 1.5), -6, 6)[..., None]
skin_col = even(skin_src, 10) + 0.5 * fine
lip_col = even(lipish, 4) + 0.5 * fine
# a texel stays as it is where it is lip and stays lip, or skin and stays skin; where it changes it takes the other's colour
was_lip = np.clip((redness - skin_a) / (lip_a - skin_a + 1e-6), 0, 1)[..., None]
target = A[..., None] * np.where(was_lip > 0.5, rgb, lip_col) + (1 - A[..., None]) * np.where(was_lip < 0.2, rgb, skin_col)
# outside the new outline, the old lips and a few texels round them (their old edge) become the skin's colour, eased at that
# zone's own edge (a thin line of the old outline stayed on the skin)
old_lip = ((was_lip[..., 0] > 0.25) & cov).astype(np.uint8)
# only the old lips themselves: the pieces of that colour that reach the lips' middle (a short face's nostril rims, 17 mm above
# the seam and as red, were painted over with skin)
nlab, lab_ = cv2.connectedComponents(old_lip, connectivity=8)
keep_ = np.unique(lab_[lipish & (old_lip > 0)]); keep_ = keep_[keep_ > 0]
old_lip = np.isin(lab_, keep_).astype(np.uint8)
old = cv2.dilate(old_lip, np.ones((9, 9), np.uint8)).astype(np.float32)
old = np.clip(cv2.GaussianBlur(old, (0, 0), 2.0) * 1.5, 0, 1)[..., None]
target = A[..., None] * target + (1 - A[..., None]) * ((1 - old) * rgb + old * skin_col)
rgb[cov] = target[cov]
a[..., :3] = rgb
oim = Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8), 'RGBA')
if mode != 'RGBA': oim = oim.convert(mode if mode in ('RGB', 'L') else 'RGB')
buf = io.BytesIO(); oim.save(buf, 'PNG'); views[g['images'][img_i]['bufferView']] = bytearray(buf.getvalue())
print(f'LIP_SHAPE texels {int(cov.sum())}, lip {int((A > 0.5).sum())}')

out_bin = bytearray()
for v, dta in zip(g['bufferViews'], views):
    out_bin += b'\0' * (-len(out_bin) % 4)
    v['byteOffset'] = len(out_bin); v['byteLength'] = len(dta); out_bin += dta
out_bin += b'\0' * (-len(out_bin) % 4)
g['buffers'][0]['byteLength'] = len(out_bin)
js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
open(dst, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(out_bin)) + struct.pack('<I', len(js)) + b'JSON' + js
                      + struct.pack('<I', len(out_bin)) + b'BIN\0' + out_bin)
