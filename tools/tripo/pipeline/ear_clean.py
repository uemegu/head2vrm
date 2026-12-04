"""Hair colour baked onto the ears painted out with the ear's own skin (EAR_CLEAN=1).
python ear_clean.py OUT_DIR SKIN_IN SKIN_OUT

Why: where the input's hair lay over its ear, the base mesh's ear lay on that hair and the bake took it: the upper
outer ear of both sides was black. Only the texels of the base mesh's own ear faces (ear_idx_*.npy, the same on every MPFB head)
are touched, and of them only the flap: the ear's vertex list also takes the head's side round the ear, so a face counts only when its
three corners stand EAR_PROT mm out of the head's side (a quadric fitted to the skin round the ear, robustly). Painting the whole
list laid a skin-coloured plate over the hair above and behind both ears. Hair: darker than EAR_L (L*, 0-100; the ear canal's shade is lighter), grown EAR_GROW texels into the half-dark rim
(lighter than the ear's own skin by less than EAR_RIM). It takes a normalised blur of the ear's clean texels round it."""
import os, sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

O, src, dst = sys.argv[1:4]
L_HAIR, GROW, RIM = float(os.environ.get('EAR_L', 30)), int(os.environ.get('EAR_GROW', 10)), float(os.environ.get('EAR_RIM', 18))
PROT = float(os.environ.get('EAR_PROT', 3.0)) / 1000
HERE = os.path.dirname(os.path.abspath(__file__))
body = np.load(os.path.join(HERE, '..', '..', 'mpfb', os.environ.get('BASE', 'base_asian'), 'corr.npz'))['in_body']
img = cv2.imread(src); H, W = img.shape[:2]
L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32) * 100 / 255
u = np.load(f'{O}/uvmesh.npz'); tv, tuv = u['tv'], u['tuv']
out = img.astype(np.float32)
total = 0
for side in 'LR':
    ids = np.zeros(len(u['co']), bool); ids[np.load(f'{HERE}/ear_idx_{side}.npy')] = True
    co = u['co']; sx = np.sign(co[ids, 0].mean())
    ring = np.flatnonzero(body & ~ids & (co[:, 0] * sx > 0) & np.isin(np.arange(len(co)), np.unique(tv)))
    ring = ring[cKDTree(co[ids]).query(co[ring])[0] < 0.018]
    quad = lambda y, z: np.c_[np.ones_like(y), y, z, y * y, z * z, y * z]
    A, x, w = quad(co[ring, 1], co[ring, 2]), co[ring, 0] * sx, np.ones(len(ring))
    for _ in range(6):                                 # robust to what of the ring still sticks out
        c = np.linalg.lstsq(A * w[:, None], x * w, rcond=None)[0]; w = 1 / np.maximum(1, np.abs(x - A @ c) / 0.0015)
    ids &= co[:, 0] * sx - quad(co[:, 1], co[:, 2]) @ c > PROT
    mask = np.zeros((H, W), np.uint8)
    for uv in tuv[ids[tv].all(1)]:
        p = np.c_[uv[:, 0] * W, (1 - uv[:, 1]) * H]
        cv2.fillConvexPoly(mask, p.round().astype(np.int32), 255)
        cv2.polylines(mask, [p.round().astype(np.int32)], True, 255, 3)   # a texel past the edges: the filter reads them
    ear = mask > 0
    skin_med = float(np.median(L[ear & (L >= L_HAIR + RIM)]))
    hair = ear & (L < L_HAIR)
    grown = hair.copy()
    for _ in range(GROW):
        grown |= cv2.dilate(grown.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ear & (L < skin_med - RIM)
    clean = (ear & ~grown & (L >= skin_med - RIM)).astype(np.float32)
    fills = []
    for sg in (10, 40, 120):
        den = cv2.GaussianBlur(clean, (0, 0), sg)
        fills.append((cv2.GaussianBlur(img.astype(np.float32) * clean[..., None], (0, 0), sg) / np.maximum(den, 1e-6)[..., None], den))
    fill = fills[2][0]
    for f, den in (fills[1], fills[0]):
        a = np.clip(den / 0.15, 0, 1)[..., None]
        fill = f * a + fill * (1 - a)
    soft = cv2.GaussianBlur(grown.astype(np.float32), (0, 0), 2) * ear
    soft = np.maximum(soft, grown.astype(np.float32))[..., None]
    out = out * (1 - soft) + fill * soft
    total += int(grown.sum())
    print('EAR_CLEAN %s: ear texels %d, hair painted out %d (ear skin L %.0f)' % (side, int(ear.sum()), int(grown.sum()), skin_med))
cv2.imwrite(dst, np.clip(out, 0, 255).astype(np.uint8))
print('EAR_CLEAN texels', total)
