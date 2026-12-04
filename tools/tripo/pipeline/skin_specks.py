"""Small flecks in the baked skin texture painted out.
A fleck: a connected blob of texels darker than the 15-texel median round it by SS_DARK (L*) where that median is skin (L* over
SS_SKIN_L), or lighter by SS_DE where it is darker (the brows), at most SS_AREA texels
large (lashes, nostrils, the lid line are longer or larger). Not within SS_EYE mm of an eyeball's centre (the lashes and the
lid's edge) nor within the mouth (the lips' gloss). A fleck takes the median colour round it.
python skin_specks.py OUT_DIR IN_PNG OUT_PNG"""
import os, sys
import cv2
import numpy as np

O, src, dst = sys.argv[1:4]
DE, AREA, EYE = float(os.environ.get('SS_DE', 8)), int(os.environ.get('SS_AREA', 30)), float(os.environ.get('SS_EYE', 16)) / 1000
tx = np.load(f'{O}/texels.npz'); pos, have = tx['pos'], tx['have']
img = cv2.imread(src); H, W = img.shape[:2]
lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
med = cv2.medianBlur(img, 15)
mlab = cv2.cvtColor(med, cv2.COLOR_BGR2LAB).astype(np.float32)
# on light skin only darker grains, in dark parts (the brows) only lighter ones: with both, the brows' own dark hairs went too
L, mL = lab[..., 0] * 100 / 255, mlab[..., 0] * 100 / 255
SKIN_L, DARK = float(os.environ.get('SS_SKIN_L', 65)), float(os.environ.get('SS_DARK', 6))
darker = (mL > SKIN_L) & (L < mL - DARK)
# a dark grain only where few are near (a brow's thin end has skin round it too, and its hairs are many dark grains together)
dens = cv2.blur(darker.astype(np.float32), (25, 25))
cand = have & ((darker & (dens < float(os.environ.get('SS_DENS', 0.08)))) | (L > mL + DE))   # lighter grains anywhere (a sparse brow's median is skin)
# zones left alone: round each eyeball, and the mouth (from the approved seam rows)
keep_out = np.zeros((H, W), bool)
E = tx['eye_co']
for sx in (1, -1):
    c = E[E[:, 0] * sx > 0].mean(0)
    keep_out |= np.linalg.norm(pos - c, axis=2) < EYE
co = np.load(f'{O}/uvmesh.npz')['co']; s = np.load(f'{O}/mouthfit/seam_curve.npz')
seam = co[np.r_[s['rowU'], s['rowL']]]
lo, hi = seam.min(0) - [0.006, 0.01, 0.012], seam.max(0) + [0.006, 0.01, 0.012]
keep_out |= np.all((pos > lo) & (pos < hi), axis=2)
cand &= ~keep_out
n, lab_i, st, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
small = np.zeros(n, bool); small[1:] = st[1:, 4] <= AREA
fleck = small[lab_i]
fleck = cv2.dilate(fleck.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & have & ~keep_out
out = img.copy(); out[fleck] = med[fleck]
cv2.imwrite(dst, out)
print('SKIN_SPECKS %d flecks (%d texels) painted out' % (int(small.sum()), int(fleck.sum())))
