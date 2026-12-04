"""The lid skin next to the lashes made programmatically from the approved lid lines, instead of patching the input's painting.   any face
python lid_paint.py OUT_DIR SKIN_IN SKIN_OUT      (after lid_project.py; eyeliner.py draws the line after it; lash_new.py the lashes)

Why: the input model paints the lashes densely over the 2 mm of lid above the margin (and sparser ones under the lower lid),
so there is no skin under them to recover. Erasing and filling (lash_erase.py, then lid_clean.py: smear, flat patches, grey) only
ever invented colour. make it programmatically from the known shape, not by matching the original.
How, per eye, in the lid-fit camera (lidfit/warp/v0_cam.json) against the approved lines (lidfit/check_lines.txt):
  upper lid: texels from the upper line up to UP_H mm (and EXT mm past either corner) get the clean skin found UP_H..UP_H+1 mm above
  the line at their x (median per column, smoothed along x), darkened towards the margin by SHADE at the line (fading over SHADE_H mm),
  plus the source's own fine grain (its difference from a 2-texel blur, clipped to +-GRAIN, so a painted lash adds no more than that);
  blended into the original over the top BLEND mm and past the corners.
  lower lid: the same from KEEP_LO mm (the pink waterline stays) down to LO_H mm, the clean skin LO_H..LO_H+1 mm under the line.
"""
import json
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

O, src, dst = sys.argv[1:4]
E = lambda k, d: float(os.environ.get(k, d))
UP_H, LO_H, KEEP_LO, EXT, BLEND = E('UP_H', 4.5), E('LO_H', 2.2), E('KEEP_LO', 0.45), E('EXT', 3.5), E('BLEND', 1.0)
CAR, EXT_IN = E('CAR', 2.5), E('EXT_IN', 0.4)
SHADE, SHADE_H, GRAIN = E('SHADE', 0.9), E('SHADE_H', 2.0), E('GRAIN', 4)
KEEP_FOLD, FOLD_FROM, FOLD_RUN = int(E('KEEP_FOLD', 1)), E('FOLD_FROM', 0.7), E('FOLD_RUN', 1.5)

cam = json.load(open(f'{O}/lidfit/warp/v0_cam.json'))
Mw = np.array(cam['cam_world']); Rc, Cc = Mw[:3, :3], Mw[:3, 3]
RES = cam['res'][1]; F = (RES / 2) / np.tan(cam['fov'] / 2)
ln = [l for l in open(f'{O}/lidfit/check_lines.txt').read().split('\n') if l.strip()]
eyes = []
for k in range(0, len(ln), 3):
    x0, x1 = map(float, ln[k].split())
    up, lo = np.array(ln[k + 1].split(), float), np.array(ln[k + 2].split(), float)
    eyes.append((x0, x1, np.linspace(x0, x1, len(up)), up, lo))

# the brows' lower edge in the same camera: MediaPipe's lower brow points on the input render; the upper band stops
# BROW_GAP mm under them (per eye)
BROW_GAP = E('BROW_GAP', 1.0)
try:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'mpfb'))
    from lm import detect
    lmk = np.asarray(detect([f'{O}/lidfit/warp/v0_tripo.png'])[0])[:, :2]
    BROW_PTS = lmk[[46, 53, 52, 65, 55, 285, 295, 282, 283, 276]]
except Exception as e_:
    print('LID_PAINT no brow points:', e_); BROW_PTS = None
t = np.load(f'{O}/texels.npz'); pos, nrm, have = t['pos'], t['nrm'], t['have']
EC = np.load(f'{O}/uvmesh.npz')['eye_co']
img = cv2.imread(src).astype(np.float32)
grain = img - cv2.GaussianBlur(img, (0, 0), 2)
# no grain from the painted lashes: where a thin dark line is (black-hat), none
Lg = cv2.cvtColor(img.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB)[..., 0]
bh = cv2.morphologyEx(Lg, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
grain *= (cv2.dilate((bh > 4).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0)[..., None]
out = img.copy()
LO_CLOSE = int(E('LO_CLOSE', 0))
if LO_CLOSE > 0:
    k_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (LO_CLOSE, LO_CLOSE))
    closed = cv2.GaussianBlur(cv2.morphologyEx(img, cv2.MORPH_CLOSE, k_), (0, 0), 1.2)
for sgn in (1, -1):
    b = EC[np.sign(EC[:, 0]) == sgn]; bb = b[b[:, 1] > np.median(b[:, 1])]
    s_ = np.linalg.lstsq(np.c_[2 * bb, np.ones(len(bb))], (bb ** 2).sum(1), rcond=None)[0]
    c = s_[:3]; r = float(np.sqrt(s_[3] + c @ c))
    near = have & (np.abs(pos[..., 0] - c[0]) < 1.6 * r) & (np.abs(pos[..., 2] - c[2]) < 1.0 * r) & (pos[..., 1] < c[1])
    view = Cc - pos; facing = (nrm * view).sum(-1) > 0
    ys, xs = np.nonzero(near & facing)
    q = (pos[ys, xs] - Cc) @ Rc; d = -q[:, 2]
    px, py = RES / 2 + F * q[:, 0] / d, RES / 2 - F * q[:, 1] / d
    mm = d / F * 1000
    cx = RES / 2 + F * ((c - Cc) @ Rc)[0] / -((c - Cc) @ Rc)[2]
    x0, x1, lx, lu, ll = min(eyes, key=lambda e_: abs((e_[0] + e_[1]) / 2 - cx))
    pxc = np.clip(px, x0, x1)
    past = np.maximum(x0 - px, px - x1) * mm                    # mm past the nearer corner (negative inside)
    # 1 inside, fading to 0 EXT mm past the outer corner (the input's lashes sweep out there) but only EXT_IN past the inner one: reaching
    # past it, the lower band took the red under the inner corner as its skin and left a pink spot by the nose
    inner_left = abs(x0 - RES / 2) < abs(x1 - RES / 2)
    past_inner = (px < x0) if inner_left else (px > x1)
    side = np.clip(1 - np.maximum(past, 0) / np.where(past_inner, EXT_IN, EXT), 0, 1)
    above = (np.interp(pxc, lx, lu) - py) * mm                  # mm above the upper line
    below = (py - np.interp(pxc, lx, ll)) * mm                  # mm below the lower line
    col = img[ys, xs]; gr = np.clip(grain[ys, xs], -GRAIN, GRAIN)
    # past the inner corner the caruncle's pink the input model painted fell on the skin by the nose, a pink spot: within CAR mm past
    # that corner and near its height, texels redder than the skin round them take that skin's colour
    inner_x = x0 if abs(x0 - RES / 2) < abs(x1 - RES / 2) else x1
    ci = np.argmin(np.abs(lx - inner_x)); cy = (lu[ci] + ll[ci]) / 2
    dpx = (px - inner_x) * (1 if inner_x == x1 else -1)            # px past the inner corner (towards the nose)
    zone_c = (dpx * mm > -0.3) & (dpx * mm < CAR) & (np.abs(py - cy) * mm < 1.6)
    ring = (dpx * mm > CAR) & (dpx * mm < CAR + 1.2) & (np.abs(py - cy) * mm < 1.6)
    if zone_c.any() and ring.sum() > 10:
        skin_c = np.median(col[ring], 0)
        lab_c = cv2.cvtColor(col[None].clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB)[0].astype(np.float32)
        a_skin = cv2.cvtColor(skin_c[None, None].astype(np.uint8), cv2.COLOR_BGR2LAB)[0, 0, 1].astype(np.float32)
        wc = np.clip((lab_c[:, 1] - a_skin - 2) / 4, 0, 1) * zone_c
        col = col * (1 - wc[:, None]) + (skin_c + gr) * wc[:, None]          # the source the lid bands blend from too
        out[ys, xs] = col
        print('LID_PAINT eye %+d caruncle spot: texels %d' % (sgn, int((wc > 0.5).sum())))
    up_h = UP_H
    if BROW_PTS is not None:
        bp = BROW_PTS[(BROW_PTS[:, 0] > x0 - 10) & (BROW_PTS[:, 0] < x1 + 10)]
        if len(bp):
            gap = (np.interp(np.clip(bp[:, 0], x0, x1), lx, lu) - bp[:, 1]).min() * np.median(mm)
            up_h = float(np.clip(min(UP_H, gap - BROW_GAP), 1.5, UP_H))
            print('LID_PAINT eye %+d: brow %.1f mm above the upper line, upper band to %.1f mm' % (sgn, gap, up_h))
    for name, h, H, keep in (('upper', above, up_h, 0.0), ('lower', below, LO_H, KEEP_LO)):
        # the clean skin just beyond the band, per column of the image (2 px bins), smoothed along x
        ref = (h > H) & (h < H + 1.0) & (past < EXT)
        bins = ((px - x0) / 2).astype(int)
        nb = int((x1 - x0) / 2) + int(EXT / np.median(mm) / 2) * 2 + 10
        bins_c = np.clip(bins + nb // 2 - int((x1 - x0) / 4), 0, nb - 1)
        S = np.zeros((nb, 3)); C = np.zeros(nb)
        for ch in range(3):
            np.add.at(S[:, ch], bins_c[ref], col[ref, ch])
        np.add.at(C, bins_c[ref], 1)
        S = gaussian_filter1d(S, 6, axis=0); C = gaussian_filter1d(C, 6)
        skin = S[bins_c] / np.maximum(C[bins_c], 1e-6)[:, None]
        okc = C[bins_c] > 1e-3
        shade = 1 - (1 - SHADE) * np.clip(1 - (h - keep) / SHADE_H, 0, 1)
        synth = skin * shade[:, None] + gr
        if name == 'upper' and KEEP_FOLD:
            # the fold: the input's lid is darker from the margin up to
            # the double-eyelid fold (~2.5 mm), lighter above it, with a thin line at the fold; filling the band with the skin from
            # above it took both away. Lines along the lid (the fold) are kept and lines across it (painted lashes) dropped: per
            # cell of (column, height above the line) the median colour, then a running median along the lid over FOLD_RUN mm.
            # Within FOLD_FROM mm of the margin (the eyeliner, the lashes' roots) the old fill stays.
            hb = np.clip(((h + 0.5) / 0.25).astype(int), 0, int((H + 1.5) / 0.25))
            nh = int(hb.max()) + 1; key = bins_c * nh + hb
            o_ = np.argsort(key, kind='stable'); ks = key[o_]
            starts = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]; ends = np.r_[starts[1:], len(ks)]
            G = np.full((nb * nh, 3), np.nan)
            for s0, e0 in zip(starts, ends):
                G[ks[s0]] = np.median(col[o_[s0:e0]], 0)
            G = G.reshape(nb, nh, 3)
            run = max(3, int(FOLD_RUN / (2 * np.median(mm))) | 1)
            Gm = np.full_like(G, np.nan)
            for i_ in range(nb):
                blk = G[max(0, i_ - run // 2):i_ + run // 2 + 1].reshape(-1, nh, 3)
                ok_ = np.isfinite(blk[..., 0]).any(0)
                Gm[i_, ok_] = np.nanmedian(blk[:, ok_], 0)
            for j in range(nh):                                       # gaps filled along the lid, then a light blur along it
                v = np.isfinite(Gm[:, j, 0])
                if v.sum() < 2: continue
                for ch in range(3):
                    Gm[:, j, ch] = gaussian_filter1d(np.interp(np.arange(nb), np.flatnonzero(v), Gm[v, j, ch]), 1.5)
            fh = np.clip((h + 0.375) / 0.25, 0, nh - 1); j0 = np.floor(fh).astype(int); j1 = np.minimum(j0 + 1, nh - 1); tj = (fh - j0)[:, None]
            G0, G1 = Gm[bins_c, j0], Gm[bins_c, j1]
            fold = np.where(np.isfinite(G1), G0 * (1 - tj) + np.nan_to_num(G1) * tj, G0)   # between the height cells, not steps
            # under FOLD_FROM: the lid's own colour just above it (not the brighter skin above the fold), shaded towards the margin
            low = Gm[bins_c, min(nh - 1, int((FOLD_FROM + 0.75) / 0.25))]
            okl = np.isfinite(low[:, 0])[:, None]
            synth = np.where(okl, np.nan_to_num(low) * shade[:, None] + gr, synth)
            f_ = (np.clip((h - FOLD_FROM) / 0.5, 0, 1) * np.isfinite(fold[:, 0]))[:, None]
            synth = synth * (1 - f_) + (np.nan_to_num(fold) + gr) * f_
        if name == 'lower' and LO_CLOSE > 0:
            # the lower lid: the input's painted lower lashes reach 3-4 mm
            # down; filling that far with the skin from beyond it put the tear trough's shade on the whole band (a dark half moon).
            # Instead the source itself with its thin dark lines closed (a morphological closing, LO_CLOSE texels) and eased:
            # the lid's own shading stays, the lines go
            synth = closed[ys, xs]
        w = np.clip((H - h) / BLEND, 0, 1) * np.clip((h - keep) / 0.15, 0, 1) * side * okc
        if name == 'lower' and LO_CLOSE > 0: w = np.clip((H - h) / BLEND, 0, 1) * np.clip((h - keep) / 0.15, 0, 1) * side
        w = w * (h > keep - 0.2)
        sel = w > 0
        out[ys[sel], xs[sel]] = col[sel] * (1 - w[sel, None]) + synth[sel] * w[sel, None]
        print('LID_PAINT eye %+d %s: texels %d (full %d), clean-skin samples %d' % (sgn, name, sel.sum(), (w > 0.99).sum(), ref.sum()))
cv2.imwrite(dst, np.clip(out, 0, 255).round().astype(np.uint8))
print('LID_PAINT wrote', dst)
