"""The closed mouth's corners ending short and round: input shaded each
corner with a thin dark wedge running up and out from it, so the mouth's line ended in a point like a horn; the portrait's ends
in a short round notch at the seam's height. Texels on the face from CH_IN mm inside each corner (the seam rows' outermost point)
to CH_OUT mm outside it, from CH_LOW mm over it to CH_UP mm over it, darker than the skin there by CH_DL (L*), are filled with the
skin round them (a normalised blur of the texels that are not dark), feathered.
python corner_horns.py OUT_DIR IN_PNG OUT_PNG"""
import os, sys
import cv2
import numpy as np

O, src, dst = sys.argv[1:4]
E = lambda k, d: float(os.environ.get(k, d))
IN, OUT, LOW, UP, DL = E('CH_IN', 3) / 1000, E('CH_OUT', 7) / 1000, E('CH_LOW', 0.4) / 1000, E('CH_UP', 7) / 1000, E('CH_DL', 6)
tx = np.load(f'{O}/texels.npz'); pos, have = tx['pos'], tx['have']
co = np.load(f'{O}/uvmesh.npz')['co']; s = np.load(f'{O}/mouthfit/seam_curve.npz')
rows = co[np.r_[s['rowU'], s['rowL']]]
img = cv2.imread(src); H, W = img.shape[:2]
L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32) * 100 / 255
zone = np.zeros((H, W), bool)
for sx in (1, -1):
    c = rows[np.argmax(rows[:, 0] * sx)]
    ax = pos[..., 0] * sx
    zone |= have & (ax > c[0] * sx - IN) & (ax < c[0] * sx + OUT) & (pos[..., 2] > c[2] + LOW) & (pos[..., 2] < c[2] + UP) & (pos[..., 1] < c[1] + 0.006)
    # and the thin line running on past the corner at the seam's height (more than CH_PAST mm out)
    zone |= have & (ax > c[0] * sx + E('CH_PAST', 1.0) / 1000) & (ax < c[0] * sx + OUT) & (np.abs(pos[..., 2] - c[2]) <= LOW + 0.0015) & (pos[..., 1] < c[1] + 0.006)
ring = cv2.dilate(zone.astype(np.uint8), np.ones((81, 81), np.uint8)).astype(bool) & have
skinL = np.percentile(L[ring & ~zone], 60)
dark = zone & (L < skinL - DL)
# and near-black texels right at each corner
for sx in (1, -1):
    c = rows[np.argmax(rows[:, 0] * sx)]
    dark |= have & (np.linalg.norm(pos - c, axis=2) < E('CH_CORE', 4) / 1000) & (L < skinL - 30)
mask = cv2.dilate(dark.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & have
keep = (ring & ~mask & (L >= skinL - DL)).astype(np.float32)
# the fill from the skin near, or from further out where little skin is near (else a near-zero weight left the texel black)
fs = []
for sg in (6, 20):
    den = cv2.GaussianBlur(keep, (0, 0), sg)
    fs.append((cv2.GaussianBlur(img.astype(np.float32) * keep[..., None], (0, 0), sg) / np.maximum(den, 1e-4)[..., None], den))
a6 = np.clip(fs[0][1] / 0.3, 0, 1)[..., None]
fill = fs[0][0] * a6 + fs[1][0] * (1 - a6)
w = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.5)[..., None]
out = img * (1 - w) + fill * w
# a small soft shadow where the lips meet at each corner (the portrait's corners end in one; without it the cleaned corner was a
# bare point): CH_SHADE darker at the corner, over CH_SR mm
SH, SR = E('CH_SHADE', 0.18), E('CH_SR', 1.6) / 1000
for sx in (1, -1):
    c = rows[np.argmax(rows[:, 0] * sx)]
    dd = np.linalg.norm((pos - c) * [1, 0.5, 1.6], axis=2)
    k = (have * np.exp(-(dd / SR) ** 2) * SH)[..., None]
    out = out * (1 - k) + out * k * np.array([0.55, 0.5, 0.62])   # BGR: toward a dark red-brown
out = np.clip(out, 0, 255).astype(np.uint8)
cv2.imwrite(dst, out)
print('CORNER_HORNS zone %d texels, dark %d, painted %d' % (zone.sum(), dark.sum(), mask.sum()))
