"""Skin texture for the warped basemesh from the input colours: each texel takes the colour of the closest
point on the input surface; away from the head (or on the T-shirt) it falls back to the MPFB skin,
recoloured to match the input neck.

python tripo_tex.py TEXELS_NPZ TRIPO_IN_MPFB_NPZ TRIPO_BASECOLOR WARP_NPZ BASE_SKIN OUT_PNG
"""
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree


def bilinear(img, uv):
    h, w = img.shape[:2]
    x = np.clip(uv[:, 0] * (w - 1), 0, w - 1.001)
    y = np.clip((1 - uv[:, 1]) * (h - 1), 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


def closest_bary(p, a, b, c):
    """Barycentric coordinates (w_a, w_b, w_c) of the point on triangle abc closest to p, all arrays (n, 3) (Ericson, vectorised)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b; d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp_ = p - c; d5, d6 = (ab * cp_).sum(1), (ac * cp_).sum(1)
    vc = d1 * d4 - d3 * d2; vb = d5 * d2 - d1 * d6; va = d3 * d6 - d5 * d4
    n = len(p); out = np.zeros((n, 3), np.float64)
    done = np.zeros(n, bool)
    def put(m, w):
        m = m & ~done; out[m] = w[m] if w.ndim == 2 else w; done[m] = True
    one = lambda i: np.tile(np.eye(3)[i], (n, 1))
    put((d1 <= 0) & (d2 <= 0), one(0))
    put((d3 >= 0) & (d4 <= d3), one(1))
    put((d6 >= 0) & (d5 <= d6), one(2))
    with np.errstate(all='ignore'):
        v = d1 / (d1 - d3); put((vc <= 0) & (d1 >= 0) & (d3 <= 0), np.stack([1 - v, v, 0 * v], 1))
        w = d2 / (d2 - d6); put((vb <= 0) & (d2 >= 0) & (d6 <= 0), np.stack([1 - w, 0 * w, w], 1))
        w2 = (d4 - d3) / ((d4 - d3) + (d5 - d6)); put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), np.stack([0 * w2, 1 - w2, w2], 1))
        den = 1 / (va + vb + vc); v2, w3 = vb * den, vc * den
        put(np.ones(n, bool), np.stack([1 - v2 - w3, v2, w3], 1))
    return out


def main():
    texels, tripo, basecolor, warp, base_skin, out = sys.argv[1:7]
    tx = np.load(texels)
    pos, have = tx['pos'], tx['have']
    m = np.load(tripo)
    tex = np.asarray(Image.open(basecolor).convert('RGB'), np.float32) / 255
    steps = int(os.environ.get('BAKE_STEPS', 12))        # samples per triangle edge: a low-poly input head needs more, or the bake turns to mosaic
    g = [(i, j) for i in range(steps + 1) for j in range(steps + 1 - i)]
    Bc = np.array([[(steps - i - j) / steps, i / steps, j / steps] for i, j in g], np.float32)
    P = np.einsum('gk,tkd->tgd', Bc, m['co'][m['tris']].astype(np.float32)).reshape(-1, 3)
    UV = np.einsum('gk,tkd->tgd', Bc, m['tuv'].astype(np.float32)).reshape(-1, 2)
    tree = cKDTree(P)

    ys, xs = np.where(have)
    q = pos[ys, xs]
    w = np.load(warp)
    chin = float(w['z_hi']) + 0.015
    above = q[:, 2] > chin - 0.14                                     # nothing below the collar takes an input colour
    dist = np.full(len(q), np.inf, np.float32)
    col = np.zeros((len(q), 3), np.float32)
    dist[above], j = tree.query(q[above], workers=-1)
    if os.environ.get('TEX_EXACT') == '1':
        # TEX_EXACT=1: the nearest sample only picks the triangle; the colour comes from the exact closest point on it (the samples are
        # further apart than a texel, so their own UVs make the bake blocky)
        tri = j // len(g)
        T3 = m['co'][m['tris']].astype(np.float64)[tri]; U3 = m['tuv'].astype(np.float64)[tri]
        qa = q[above].astype(np.float64)
        bw = closest_bary(qa, T3[:, 0], T3[:, 1], T3[:, 2])
        dist[above] = np.linalg.norm(qa - np.einsum('nk,nkd->nd', bw, T3), axis=1)
        col[above] = bilinear(tex, np.einsum('nk,nkd->nd', bw, U3))
    else:
        col[above] = bilinear(tex, UV[j])

    mx, mn = col.max(1), col.min(1)
    sat = (mx - mn) / (mx + 1e-6)
    shirt = (sat < 0.12) & (mx > 0.45) & (os.environ.get('SHIRT', '1') in ('1', 'neck'))   # SHIRT=0: pale highlights of a fair face stay the input's
    if os.environ.get('SHIRT') == 'neck':
        # SHIRT=neck: the face keeps its pale highlights; under the chin, no input colour within SHIRT_GAP_MM of the input's
        # own shirt (its samples pale and grey, under the chin). There the input's neck had the knit's collar shadow and the knit's edge,
        # which on MPFB's neck (its shirt sits lower) were a grey band across the front and white lines at the nape
        Sc = tex[np.clip(((1 - UV[:, 1]) * (tex.shape[0] - 1)).round().astype(int), 0, tex.shape[0] - 1), np.clip((UV[:, 0] * (tex.shape[1] - 1)).round().astype(int), 0, tex.shape[1] - 1)]
        smx, smn = Sc.max(1), Sc.min(1)
        sp = P[((smx - smn) / (smx + 1e-6) < 0.15) & (smx > 0.45) & (P[:, 2] < chin - 0.02)]
        gap = float(os.environ.get('SHIRT_GAP_MM', 12)) / 1000
        shirt = np.zeros(len(q), bool)
        if len(sp):
            dsh, _ = cKDTree(sp[::4]).query(q, workers=-1)
            shirt = (dsh < gap) & (q[:, 2] < chin)
        print('SHIRT neck: %d input shirt samples, %d texels kept off' % (len(sp), shirt.sum()))
    near = np.clip((0.008 - dist) / 0.004, 0, 1)                      # full within 4 mm, none past 8 mm
    # NECK_REACH: below the chin MPFB's neck is not fitted to the input's and lies further off; with the 8 mm reach
    # it turned to the MPFB skin along a sharp line under the jaw. There the nearest input point is still the neck: reach further
    # NECK_CUT=1 (face-maker: any input head, its neck cut anywhere): under the chin the head's UV island meets the body's at the
    # neck; with the 8 mm reach the head's side took the input's colour and the body's side the base skin, a line across the neck.
    # There the reach is NECK_REACH (default 4 cm), not where it picks dark painted hair, and the input's colour fades out by
    # height alone, ending 1 cm above the input neck's cut (its dark rim left ticks along the line); the neck below is toned (NECK_TONE)
    NECK_CUT = os.environ.get('NECK_CUT', '0') == '1'
    NR = float(os.environ.get('NECK_REACH', 0.04 if NECK_CUT else 0))
    if NR > 0:
        under = (q[:, 2] < chin) & ((mx >= 0.3) if NECK_CUT else True)   # NECK_CUT: not where it picks dark painted hair (a nape painted with hair turned black)
        near = np.where(under, np.clip((NR - dist) / (0.3 * NR), 0, 1), near)
    # NECK_NEAR_MM: under the chin only input points this close (full within it, none past twice it). Where the input's
    # neck goes into its collar, MPFB's neck lay 4-7 mm off and took the collar's shadow: a grey band above the shirt
    NN = float(os.environ.get('NECK_NEAR_MM', 0)) / 1000
    if NN > 0:
        near = np.where(q[:, 2] < chin, np.minimum(near, np.clip((2 * NN - dist) / NN, 0, 1)), near)
    # HEAD_REACH: above the chin the input's colour from this far (full within 70% of it). A bald head's back is not
    # fitted (the fit follows the face) and lay 14-22 mm off: it took MPFB's own skin there, with its painted stubble (brown)
    HR = float(os.environ.get('HEAD_REACH', 0))
    if HR > 0:
        over = q[:, 2] >= chin + 0.02
        near = np.where(over, np.maximum(near, np.clip((HR - dist) / (0.3 * HR), 0, 1)), near)
    if NECK_CUT:
        z_cut = float(m['co'][:, 2].min())
        z_low = max(chin - 0.11, z_cut + 0.01)
        zramp = np.clip((q[:, 2] - z_low) / float(os.environ.get('NECK_FADE', 0.04)), 0, 1)   # neck fades out towards the collar
    else:
        zramp = np.clip((q[:, 2] - (chin - 0.11)) / 0.03, 0, 1)          # neck fades out towards the collar
    # NECK_END_MM: the input's neck colour ends this far under the chin (fading over 10 mm below it).
    # its collarbones with their crease shaded in; MPFB's neck is longer, and the crease lay across it just over the shirt: a band
    NE = float(os.environ.get('NECK_END_MM', 0)) / 1000
    if NE > 0:
        zramp = np.minimum(zramp, np.clip((q[:, 2] - (chin - NE - 0.01)) / 0.01, 0, 1))
    wt = near * zramp * (~shirt)
    # the scalp sits inside the input's hair shell: take the hair colour from further away (painted-on hair)
    # only above the eyes or behind the ears (nape): the shadow under the jaw is dark too
    hair = (mx < 0.3) & (dist < 0.03) & ((q[:, 2] > chin + 0.075) | ((q[:, 1] > -0.03) & (q[:, 2] > chin - 0.02)))
    wt = np.maximum(wt, hair.astype(np.float32))

    base = np.asarray(Image.open(base_skin).convert('RGB').resize(have.shape[::-1]), np.float32) / 255
    bcol = base[ys, xs]
    # recolour the MPFB skin: per-channel gain from texels on the neck/jaw that are clearly skin
    if NECK_CUT:   # by nearness and height, not the faded weight (a short input neck left none)
        ref = (near > 0.9) & (q[:, 2] < chin) & (q[:, 2] > z_low) & (sat > 0.15) & ~hair
    else:
        ref = (wt > 0.9) & (q[:, 2] < chin) & (sat > 0.15)
    gain = np.median(col[ref], 0) / np.median(bcol[ref], 0)
    print('neck texels', int(ref.sum()), 'gain', gain.round(3))
    # NECK_GAIN_FRONT=1: the gain from the front of the throat, where the base skin shows. The base skin is much
    # paler there than over the texels above, so a tanned face got a gain over 1 and a pale throat and chest (the input's throat 190,145,108,
    # ours 228,190,155). Per texel: the input's colour at the closest point (up to 30 mm off; hair left out) over the base skin's
    if os.environ.get('NECK_GAIN_FRONT') == '1':
        nrm = tx['nrm'][ys, xs]
        front = above & (q[:, 2] < chin - 0.015) & (q[:, 2] > chin - 0.06) & (np.abs(q[:, 0]) < 0.04) & (nrm[:, 1] < -0.5) & (dist < 0.03) & (sat > 0.15) & (mx > 0.35)
        gain = np.median(col[front] / np.maximum(bcol[front], 1e-3), 0)
        print('NECK_GAIN_FRONT texels', int(front.sum()), 'gain', gain.round(3))

    # round the neck (NECK_TONE, default on with NECK_CUT): the base skin under the input's neck had its own bright highlights (white patches at
    # the neck's foot, read as bulges) and another tone, a step and a line across the neck. There it keeps only the base skin's fine
    # detail (its lightness against a local blur, within +-10 %) on the input neck's colour, fading back to the base skin from
    # NECK_TONE_FULL to NECK_TONE_END metres under the chin.
    if os.environ.get('NECK_TONE', '1' if NECK_CUT else '0') != '0':
        neck_c = np.median(col[ref], 0)
        Lb = base.mean(2)
        detail = np.clip(Lb / np.maximum(gaussian_filter(Lb, 12), 1e-3), 0.9, 1.1)
        z_full, z_end = chin - float(os.environ.get('NECK_TONE_FULL', 0.20)), chin - float(os.environ.get('NECK_TONE_END', 0.30))
        zn = np.zeros(have.shape, np.float32)
        zn[ys, xs] = np.clip((q[:, 2] - z_end) / (z_full - z_end), 0, 1)
        zn = gaussian_filter(zn, 6)
        toned = neck_c[None, None, :] * detail[..., None]
        base_g = np.clip(base * gain, 0, 1)
        base = (toned * zn[..., None] + base_g * (1 - zn[..., None])) / np.maximum(gain, 1e-6)   # divided back: gain is applied below
        print('NECK_TONE neck colour', (neck_c * 255).round().tolist(), 'texels toned', int((zn > 0.5).sum()))
    if os.environ.get('TEX_DEBUG'):   # TEX_DEBUG=x,y: what one texel took
        dx, dy = map(int, os.environ['TEX_DEBUG'].split(',')); k = np.flatnonzero((ys == dy) & (xs == dx))
        if len(k): k = k[0]; print('TEX_DEBUG', 'z-chin %.3f dist %.2f mm near %.2f zramp %.2f shirt %d hair %d wt %.2f col' % (q[k, 2] - chin, dist[k] * 1000, near[k], zramp[k], shirt[k], hair[k], wt[k]), (col[k] * 255).round())
    W = np.zeros(have.shape, np.float32)
    W[ys, xs] = wt
    # soft seam in UV space, normalised inside the islands: a plain blur took in the zeros outside each island, so every island's
    # border fell back to the MPFB skin, a thin light line along each UV seam
    Hv = have.astype(np.float32)
    W = gaussian_filter(W, 3) / np.maximum(gaussian_filter(Hv, 3), 1e-6) * Hv
    res = np.clip(base * gain, 0, 1)
    C = res.copy()
    C[ys, xs] = col
    res = C * W[..., None] + res * (1 - W[..., None])
    # pad each UV island: the texels just outside it held the MPFB skin, and texture filtering drew that across the islands'
    # seams as a thin light line. PAD texels outside take the nearest island texel's colour
    from scipy.ndimage import distance_transform_edt
    PAD = int(os.environ.get('UV_PAD', 8))
    if PAD > 0:
        dist_out, (iy, ix) = distance_transform_edt(~have, return_indices=True)
        gut = (~have) & (dist_out <= PAD)
        res[gut] = res[iy[gut], ix[gut]]
    Image.fromarray((np.clip(res, 0, 1) * 255).round().astype(np.uint8)).save(out)
    print('texels', len(q), 'from tripo', int((wt > 0.5).sum()), 'median dist mm', round(float(np.median(dist[wt > 0.5]) * 1000), 2))


if __name__ == '__main__':
    main()
