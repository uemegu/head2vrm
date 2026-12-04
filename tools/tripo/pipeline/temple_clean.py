"""Dark strokes on the temples in front of the ears painted out. Only texels whose 3D place is in front of an ear (MPFB's ear vertices, the same numbers for every head):
on the side of the head (the normal outward, within 12 mm of the ear's inner side), from TC_FRONT mm in front of the ear's front edge to 3 mm behind it, from TC_DOWN mm under the ear to TC_UP mm over it. There a texel
darker than the skin round it (Lab L under the 41-texel median by more than TC_DL) is a stroke; the strokes are filled with the skin round them. For a bald head (a head with hair gets the scalp paint instead).
python temple_clean.py OUT_DIR IN_PNG OUT_PNG"""
import os, sys
import cv2
import numpy as np

O, src, dst = sys.argv[1:4]
PL = os.path.dirname(os.path.abspath(__file__))
DOWN = float(os.environ.get('TC_DOWN', 12)) / 1000   # under the ear's lowest point (5 mm left the strokes' tips)
FRONT, UP, DL = float(os.environ.get('TC_FRONT', 55)) / 1000, float(os.environ.get('TC_UP', 20)) / 1000, float(os.environ.get('TC_DL', 8))
tx = np.load(f'{O}/texels.npz'); pos, have, nrm = tx['pos'], tx['have'], tx['nrm']
co = np.load(f'{O}/uvmesh.npz')['co']
img = cv2.imread(src)
H, W = img.shape[:2]
assert (H, W) == have.shape, (img.shape, have.shape)
region = np.zeros((H, W), bool)
for s in 'LR':
    e = co[np.load(f'{PL}/ear_idx_{s}.npy')]
    sx = np.sign(e[:, 0].mean())
    lo, hi = e.min(0), e.max(0)
    x_in = np.abs(e[:, 0]).min() - 0.012   # 30 mm took the eyeballs and the mouth's inside
    region |= have & (np.sign(pos[..., 0]) == sx) & (nrm[..., 0] * sx > 0.3) & (np.abs(pos[..., 0]) > x_in) & (pos[..., 1] > lo[1] - FRONT) & (pos[..., 1] < lo[1] + 0.003) \
        & (pos[..., 2] > lo[2] - DOWN) & (pos[..., 2] < hi[2] + UP)
L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32) * 100 / 255
med = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0], 41).astype(np.float32) * 100 / 255
# or far darker than the region's skin as a whole: in the strokes' dense core the 41-texel median is dark too (a dot was left there)
stroke = region & ((L < med - DL) | (L < np.median(L[region]) - 2.5 * DL))
# widened by 5 texels (the strokes' soft grey rim), filled with the skin round them blurred (inpainting from the rim made grey blotches), the fill's edge feathered over 4 texels and the skin's fine grain kept
# by adding back the image's own detail from 25 texels to the side
mask = cv2.dilate(stroke.astype(np.uint8) * 255, np.ones((11, 11), np.uint8))
mask[~have] = 0
# the fill: the skin round the strokes only (a median took the dense strokes' grey), faint strokes left out too; where little skin
# is near (the strokes' dense core) from further out, else the few texels there gave a dark blot
keep = ((mask == 0) & have & ~(region & (L < med - DL / 2))).astype(np.float32)
fills = []
for sg in (12, 40):
    den = cv2.GaussianBlur(keep, (0, 0), sg)
    fills.append((cv2.GaussianBlur(img.astype(np.float32) * keep[..., None], (0, 0), sg) / np.maximum(den, 1e-4)[..., None], den))
(f12, d12), (f40, _) = fills
a12 = np.clip(d12 / 0.3, 0, 1)[..., None]
med_img = f12 * a12 + f40 * (1 - a12)
grain = img.astype(np.float32) - cv2.GaussianBlur(img, (0, 0), 3).astype(np.float32)
grain = np.roll(grain, 25, axis=1); grain[np.roll(mask, 25, axis=1) > 0] = 0
fill = med_img + grain
w = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 2)[..., None]
out = np.clip(img * (1 - w) + fill * w, 0, 255).astype(np.uint8)
cv2.imwrite(dst, out)
print('TEMPLE_CLEAN region %d texels, strokes %d, painted %d' % (region.sum(), stroke.sum(), (mask > 0).sum()))
