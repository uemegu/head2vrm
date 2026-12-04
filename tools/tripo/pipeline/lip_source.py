"""the input's head with another of its textures, drawn from the lid-fit camera round the mouth: lip_draw.py takes the lips' fine
detail from it (and from the unlit render the approved lines were read from, lidfit/warp/v0_tripo.png).
python lip_source.py PERSON_OUT_DIR ATLAS OUT.png      (also writes OUT.json: the offset in the camera's pixels and the scale)

Why: the head is built from the unlit texture, the skin from TEX_GLB's lit one (the same UVs, tex_transfer.py);
the lit one's lower lip has the creases and small glints that make it read as a lip (the unlit one's are faint).
"""
import json
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

O, atlas, out = sys.argv[1:4]
K = 3                                                                   # pixels per camera pixel
z = np.load(f'{O}/tripo_in_mpfb.npz'); co, tris, tuv = z['co'], z['tris'], z['tuv']
cam = json.load(open(f'{O}/lidfit/warp/v0_cam.json')); Mw = np.array(cam['cam_world']); Rc, Cc = Mw[:3, :3], Mw[:3, 3]
RES = cam['res'][1]; F = (RES / 2) / np.tan(cam['fov'] / 2)
pts = {int(r.split()[0]): np.array([float(v) for v in r.split()[1:]]) for r in open(f'{O}/mouthfit/check_lines.txt') if r.strip()}
x0, x1 = pts[61][0], pts[291][0]; y = pts[0][1]; w = x1 - x0
box = (int(x0 - 0.25 * w), int(y - 0.35 * w), int(x1 + 0.25 * w), int(y + 0.65 * w))
H, W = (box[3] - box[1]) * K, (box[2] - box[0]) * K
q = (co - Cc) @ Rc; D = -q[:, 2]
P2 = (np.stack([RES / 2 + F * q[:, 0] / D, RES / 2 - F * q[:, 1] / D], -1) - [box[0], box[1]]) * K
cen = P2[tris].mean(1)
sel = np.flatnonzero((cen[:, 0] > -60) & (cen[:, 0] < W + 60) & (cen[:, 1] > -60) & (cen[:, 1] < H + 60))
Z = np.full((H, W), np.inf); UV = np.full((H, W, 2), np.nan)
for t in sel:
    i = tris[t]; a, b, c = P2[i]; d = D[i]
    if (d <= 0).any(): continue
    xa, ya = np.floor(np.min([a, b, c], 0)).astype(int); xb, yb = np.ceil(np.max([a, b, c], 0)).astype(int)
    xa, ya, xb, yb = max(xa, 0), max(ya, 0), min(xb, W - 1), min(yb, H - 1)
    den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if xb < xa or yb < ya or abs(den) < 1e-12: continue
    gx, gy = np.meshgrid(np.arange(xa, xb + 1) + 0.5, np.arange(ya, yb + 1) + 0.5)
    l0 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / den
    l1 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / den
    l2 = 1 - l0 - l1
    ins = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
    if not ins.any(): continue
    yy, xx = gy[ins].astype(int), gx[ins].astype(int); L = np.stack([l0[ins], l1[ins], l2[ins]], 1)
    iz = L / d; zz = 1 / iz.sum(1); L = iz * zz[:, None]
    win = zz < Z[yy, xx]; yy, xx, L = yy[win], xx[win], L[win]; Z[yy, xx] = zz[win]
    UV[yy, xx] = L @ tuv[t]
A = np.asarray(Image.open(atlas).convert('RGB'), np.float32); AH, AW = A.shape[:2]
u = np.nan_to_num(UV[..., 0]) * AW - 0.5; v = (1 - np.nan_to_num(UV[..., 1])) * AH - 0.5
img = np.stack([map_coordinates(A[..., k], [v, u], order=1, mode='nearest') for k in range(3)], -1) * np.isfinite(UV[..., 0])[..., None]
Image.fromarray(img.round().astype(np.uint8)).save(out)
json.dump({'offset': [box[0], box[1]], 'scale': K}, open(out.rsplit('.', 1)[0] + '.json', 'w'))
print('LIP_SOURCE wrote %s (%d x %d)' % (out, W, H))
