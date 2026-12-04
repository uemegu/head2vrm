"""The lips drawn on a finished VRM: the input's lip texture is not pasted; the shape, colour, light and seam are our own, with only their fine detail.
python lip_draw.py IN.vrm OUT.vrm PERSON_OUT_DIR [--design DIR]      (the last step of the mouth; PERSON_OUT_DIR/mouthfit/
lip_coords.npz from lip_paint.py names the approved outline's texels)

Why: the input's painted lips did not sit inside the approved
outline (dark horns ran up and out past the corners, the cupid's bow stood over the top line), and the closed mouth's shading was
in them (the upper lip dark). Every fix on top of them left some of both.

How: everything is drawn in a front view of the finished mesh (the viewer's face view: from 3.5 degrees above, at 0.43 m), then
projected into the texture.
- Outline: the lower line is the approved one. The upper line's sides run straight from each corner to the approved line at
  u = UT, then the approved top with a shallow cupid's bow (BOW_PEAK, BOW_DIP, mm).
- Skin: round the mouth (over, under and past the corners) the skin is filled anew from the skin outside, with fine grain, so
  none of the input's lip colour or corner shading is left outside the outline.
- Lip: one colour per lip (from the person's own lips' median; the lower redder and a little darker than measured), the volume
  from the mesh's own surface (a soft light from above and in front on its normals, so the lower lip rounds and the upper
  faces down a little), a broad soft sheen, then the fine detail and colour drift of the person's own input lips (nothing
  broader of their lightness: that holds the seam's and corners' shadows), a soft border, a thin contact shadow where the
  lips meet, and a small dot at each corner. No creases are drawn by us (drawn as dark lines they did not read as lips).
- Inner sides (hidden while closed): the colour of the same lip's visible part (upper or lower by the surface's edges, not by
  the nearest point in space), redder; as dark as the contact shadow where they meet it, and the deeper in
  the darker again.
--design DIR writes before.png, design.png (the drawn view) and outline.png (orange: the approved lines as the mesh shows them,
blue: the drawn outline, magenta: the line between the lips).
"""
import io, os, sys
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import (binary_dilation, binary_closing, binary_fill_holes, distance_transform_edt,
                           gaussian_filter, gaussian_filter1d, label, map_coordinates, maximum_filter,
                           median_filter)
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'look'))
import glb_tex

src, dst, O = sys.argv[1:4]
DESIGN = sys.argv[5] if len(sys.argv) > 5 and sys.argv[4] == '--design' else None
E = lambda k, d: float(os.environ.get(k, d))
PX = E('LD_PXMM', 18.0)                       # the design view's pixels per mm
PITCH, DIST = np.radians(E('LD_PITCH', 3.5)), E('LD_DIST', 0.43)
UT = E('LD_UT', 0.31)                          # the upper line's straight sides end here (0 = corner, .5 = middle)
BOW_PEAK, BOW_DIP = E('LD_BOW_PEAK', 0.45), E('LD_BOW_DIP', 0.45)   # mm
UP_DARK = E('LD_UP_DARK', 3.0)
KD, KS, SHINE = E('LD_KD', 16.0), E('LD_KS', 8.0), E('LD_SHINE', 24.0)   # the soft light's L* span, the sheen's L*, its sharpness
AO_U, AO_L = E('LD_AO_U', 8.5), E('LD_AO_L', 6.0)
SEED = int(E('LD_SEED', 3))
W_IMG, H_IMG = int(66 * PX), int(48 * PX)

js, bs = glb_tex.load(src)
node = next(n for n in js['nodes'] if n.get('name') == 'Human')
prim = js['meshes'][node['mesh']]['primitives'][0]
V = glb_tex.accessor(js, bs, prim['attributes']['POSITION']).reshape(-1, 3).astype(np.float64)
UVn = glb_tex.accessor(js, bs, prim['attributes']['TEXCOORD_0']).reshape(-1, 2).astype(np.float64)
F = glb_tex.accessor(js, bs, prim['indices']).reshape(-1, 3).astype(np.int64)
mat = js['materials'][prim['material']]
img_i = js['textures'][mat['pbrMetallicRoughness']['baseColorTexture']['index']]['source']
img_name = js['images'][img_i].get('name')
tex = np.asarray(Image.open(io.BytesIO(glb_tex.view(js, bs, js['images'][img_i]['bufferView']))).convert('RGB')).astype(np.float32) / 255
TH, TW = tex.shape[:2]
UVp = UVn * [TW, TH]

c = np.load(f'{O}/mouthfit/lip_coords.npz')
k_ = (c['side'] != 0) & (c['inside'] > 0) & (c['u'] > 0) & (c['u'] < 1)
side_t = np.zeros((TH, TW), np.int8); side_t[c['ys'][k_], c['xs'][k_]] = np.sign(c['side'][k_])


def raster(pts, tris, size, depth=None, attrs=(), eps=1e-6):
    """barycentric raster of 2D triangles pts[tris] into (h, w); with depth (per corner, camera distance) a z-buffer with
    perspective-correct attributes; without, later triangles win"""
    h, w = size
    out = [np.full((h, w, a.shape[1]), np.nan, np.float64) for a in attrs]
    Z = np.full((h, w), np.inf)
    for f in range(len(tris)):
        a, b, cc = pts[tris[f]]
        x0, y0 = np.floor(np.minimum(np.minimum(a, b), cc) - 0.5).astype(int); x1, y1 = np.ceil(np.maximum(np.maximum(a, b), cc)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w - 1), min(y1, h - 1)
        if x1 < x0 or y1 < y0: continue
        den = (b[1] - cc[1]) * (a[0] - cc[0]) + (cc[0] - b[0]) * (a[1] - cc[1])
        if abs(den) < 1e-12: continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        l0 = ((b[1] - cc[1]) * (gx - cc[0]) + (cc[0] - b[0]) * (gy - cc[1])) / den
        l1 = ((cc[1] - a[1]) * (gx - cc[0]) + (a[0] - cc[0]) * (gy - cc[1])) / den
        l2 = 1 - l0 - l1
        ins = (l0 >= -eps) & (l1 >= -eps) & (l2 >= -eps)
        if not ins.any(): continue
        yy, xx = gy[ins].astype(int), gx[ins].astype(int); L = np.stack([l0[ins], l1[ins], l2[ins]], 1)
        if depth is not None:
            iz = L / depth[tris[f]][None, :]; z = 1 / iz.sum(1); L = iz * z[:, None]
            win = z < Z[yy, xx]; yy, xx, L = yy[win], xx[win], L[win]; Z[yy, xx] = z[win]
        for o, at in zip(out, attrs):
            o[yy, xx] = L @ at[tris[f]]
    return out, Z


# ---- the mouth's centre (the approved lips' texels in 3D) and the design camera
lipy, lipx = np.nonzero(side_t)
u_lo, u_hi = np.array([lipx.min(), lipy.min()]) - 80, np.array([lipx.max(), lipy.max()]) + 80
tri_uv = UVp[F]
face_isle = np.flatnonzero(((tri_uv.max(1) > u_lo) & (tri_uv.min(1) < u_hi)).all(1))
(pm,), _ = raster(UVp, F[face_isle], (TH, TW), attrs=(V,), eps=0.02)
lp = pm[(side_t != 0) & np.isfinite(pm[..., 0])]
# the face's lips only (the approved lines also named a few texels inside the mouth's bag)
M = np.median(lp, 0); M[2] = np.percentile(lp[:, 2], 80)
fwd = -np.array([0.0, np.sin(PITCH), np.cos(PITCH)])
Cc = M - fwd * DIST
right = np.array([1.0, 0.0, 0.0]); upv = np.cross(right, fwd); upv /= np.linalg.norm(upv)
FOC = PX * 1000 * DIST


def project(P):
    q = P - Cc; d = q @ fwd
    return np.stack([W_IMG / 2 + FOC * (q @ right) / d, H_IMG / 2 - FOC * (q @ upv) / d], -1), d


# every triangle within 60 mm of the mouth: the view's z-buffer and the texels' places
near = np.flatnonzero((np.linalg.norm(V[F].mean(1) - M, axis=1) < 0.060))
Sp, Sd = project(V)
(suv,), Z = raster(Sp, F[near], (H_IMG, W_IMG), depth=Sd, attrs=(UVp,))
seen = np.isfinite(suv[..., 0])
si = np.clip(np.nan_to_num(suv[..., 0]).astype(int), 0, TW - 1); sj = np.clip(np.nan_to_num(suv[..., 1]).astype(int), 0, TH - 1)


def bil(img, x, y):
    return np.stack([map_coordinates(img[..., k], [y - 0.5, x - 0.5], order=1, mode='nearest') for k in range(img.shape[2])], -1)


view0 = bil(tex, np.nan_to_num(suv[..., 0]), np.nan_to_num(suv[..., 1])).astype(np.float32) * seen[..., None]
lab0 = cv2.cvtColor(view0.astype(np.float32), cv2.COLOR_RGB2LAB)
mm = PX


def main_blob(m):
    lb, n = label(m)
    if not n: return m
    sz = np.bincount(lb.ravel()); sz[0] = 0
    return lb == sz.argmax()


up_m = main_blob(binary_closing((side_t[sj, si] == 1) & seen, iterations=3))
lo_m = main_blob(binary_closing((side_t[sj, si] == -1) & seen, iterations=3))
both = main_blob(binary_closing(up_m | lo_m, iterations=3))
cols = np.flatnonzero(both.any(0)); xL, xR = float(cols[0]), float(cols[-1] + 1)
ys_c = lambda col: np.flatnonzero(both[:, col]).mean()
yL, yR = ys_c(cols[1]), ys_c(cols[-2])
xs = np.arange(int(xL), int(xR) + 1).astype(float)
U = (xs - xL) / (xR - xL)


def edge(mask, pick):
    r = np.full(len(xs), np.nan)
    for k, x in enumerate(xs.astype(int)):
        q = np.flatnonzero(mask[:, min(x, W_IMG - 1)])
        if len(q): r[k] = pick(q)
    ok = np.isfinite(r)
    return np.interp(xs, xs[ok], r[ok])


top_a = edge(up_m, lambda q: q.min()); bot_a = edge(lo_m, lambda q: q.max() + 1)
seam = edge(up_m, lambda q: q.max() + 1)
seam_l = edge(lo_m, lambda q: q.min())
seam = np.where(np.abs(seam - seam_l) < 1.5 * mm, 0.5 * (seam + seam_l), seam)
seam = gaussian_filter1d(seam, 0.5 * mm)
yc = np.where(U < 0.5, yL, yR)
# the corners' ends: the seam runs into the corner points
tc = np.clip(np.minimum(U, 1 - U) / 0.06, 0, 1)
seam = yc + (seam - yc) * tc
ys_top = gaussian_filter1d(top_a, 0.9 * mm); bot = gaussian_filter1d(bot_a, 0.9 * mm)
bot = yc + (bot - yc) * np.clip(np.minimum(U, 1 - U) / 0.05, 0, 1)
# the upper line
top = ys_top.copy()
for left in (True, False):
    uu = U if left else 1 - U
    y_ut = np.interp(UT if left else 1 - UT, U, ys_top)
    y0_ = yL if left else yR
    line = y0_ + (y_ut - y0_) * (uu / UT)
    top = np.where(uu <= UT, line, top)
bow = BOW_PEAK * (np.exp(-((U - 0.365) / 0.05) ** 2) + np.exp(-((U - 0.635) / 0.05) ** 2)) - BOW_DIP * np.exp(-((U - 0.5) / 0.055) ** 2)
top = top - bow * mm
# the joint rounded, the corners kept pointed
sm = gaussian_filter1d(top, 0.7 * mm, mode='nearest')
wj = np.clip((np.minimum(U, 1 - U) - 0.1) / 0.08, 0, 1)
top = top * (1 - wj) + sm * wj
top = np.minimum(top, seam - 0.02)
bot = np.maximum(bot, seam + 0.02)

gy, gx = np.mgrid[0:H_IMG, 0:W_IMG].astype(np.float32) + 0.5
poly = np.concatenate([np.stack([xs, top], 1), np.stack([xs[::-1], bot[::-1]], 1)])
mask_t = np.zeros((H_IMG, W_IMG), np.uint8)
cv2.fillPoly(mask_t, [np.round(poly * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
mask_t = mask_t > 0
inside_mm = (distance_transform_edt(mask_t) - distance_transform_edt(~mask_t)) / mm     # + inside, mm

def noise2(shape, sy, sx, seed):
    r = np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
    r = gaussian_filter(r, (sy, sx), mode='wrap')
    return r / r.std()


# ---- 1. the skin plate: the mouth's surroundings filled from the skin outside
zone = binary_dilation(mask_t | both, iterations=int(1.5 * mm))
for x_, y_ in ((xL, yL), (xR, yR)):
    out_ = -1 if x_ == xL else 1
    zone |= ((gx - (x_ + out_ * 0.4 * mm)) / (E('LD_CORNER_RX', 6.0) * mm)) ** 2 + ((gy - y_) / (E('LD_CORNER_RY', 5.2) * mm)) ** 2 < 1
# the cupid's bow's own overhang in the input's paint above the approved top
zone |= np.roll(binary_dilation(up_m, iterations=int(1.2 * mm)), -int(0.8 * mm), 0)
zone &= seen
zone = binary_fill_holes(zone)


def harmonic(img, hole):
    """each channel inside hole = the average of its neighbours, from the values round it"""
    idx = -np.ones(hole.shape, int); n = int(hole.sum()); idx[hole] = np.arange(n)
    yy, xx = np.nonzero(hole)
    rows_, cols_, vals = [np.arange(n)], [np.arange(n)], [np.zeros(n)]
    rhs = np.zeros((n, img.shape[2]))
    deg = np.zeros(n)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        y2, x2 = yy + dy, xx + dx
        ok = (y2 >= 0) & (y2 < hole.shape[0]) & (x2 >= 0) & (x2 < hole.shape[1])
        inh = np.zeros(n, bool); inh[ok] = hole[y2[ok], x2[ok]]
        rows_.append(np.flatnonzero(inh)); cols_.append(idx[y2[inh], x2[inh]]); vals.append(-np.ones(inh.sum()))
        bnd = ok & ~inh
        bnd[bnd] &= seen[y2[bnd], x2[bnd]]
        rhs[bnd] += img[y2[bnd], x2[bnd]]
        deg += inh | bnd
    vals[0] = np.maximum(deg, 1)
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows_), np.concatenate(cols_))), (n, n)).tocsr()
    res = img.copy()
    for k in range(img.shape[2]):
        res[yy, xx, k] = spsolve(A, rhs[:, k])
    return res


smooth0 = np.stack([gaussian_filter(lab0[..., k] * seen, 0.35 * mm) / np.maximum(gaussian_filter(seen.astype(np.float32), 0.35 * mm), 1e-3) for k in range(3)], -1)
plate = harmonic(smooth0.astype(np.float64), zone).astype(np.float32)
# fine grain like the skin's round the zone
ring = binary_dilation(zone, iterations=int(3 * mm)) & ~zone & seen
hp = lab0[..., 0] - gaussian_filter(lab0[..., 0], 0.35 * mm)
g_sd = float(np.clip(1.4826 * np.median(np.abs(hp[ring] - np.median(hp[ring]))), 0.25, 1.2))
grain = noise2((H_IMG, W_IMG), 0.12 * mm, 0.12 * mm, SEED + 11) * g_sd + 0.5 * g_sd * noise2((H_IMG, W_IMG), 0.3 * mm, 0.3 * mm, SEED + 12)
plate[..., 0] += grain * zone

# the line between the lips, from the surfaces themselves: which lip each pixel's surface belongs to, and per column where
# the upper's surface ends. (From the approved lines' texels and smoothed, it passed over the upper lip's middle swell, which
# took the lower lip's lighter colour: a pale triangle on the opened upper lip)
seam_p = np.interp(np.clip(gx, xs[0], xs[-1]), xs, seam)
upper0 = gy < seam_p
tmm0 = np.abs(gy - seam_p) / mm
# upper or lower, and how far from the visible lip, along the surface: from each visible lip's vertices over the mesh's edges
# (by the nearest visible point in space, neighbouring texels of one inner side took the upper's and the lower's colour in turn:
# rows of dots on the open lips)
# vertices split along UV seams are joined again; the zipped lips' vertices share places too but face apart, and are not
Nv = glb_tex.accessor(js, bs, prim['attributes']['NORMAL']).reshape(-1, 3).astype(np.float64)
uniq, weld = np.unique(np.concatenate([np.round(V / 2e-6), np.round(Nv * 2.5)], 1).astype(np.int64), axis=0, return_inverse=True)
weld = weld.ravel(); nW = len(uniq)
PW = np.zeros((nW, 3)); PW[weld] = V
Fw = weld[F[near]]
ed = np.unique(np.sort(np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), axis=1), axis=0)
ed = ed[ed[:, 0] != ed[:, 1]]
ln = np.maximum(np.linalg.norm(PW[ed[:, 0]] - PW[ed[:, 1]], axis=1), 1e-7)
graph = coo_matrix((np.r_[ln, ln], (np.r_[ed[:, 0], ed[:, 1]], np.r_[ed[:, 1], ed[:, 0]])), (nW, nW)).tocsr()
sw, dw = project(PW)
wx = np.clip(sw[:, 0], 0, W_IMG - 1).astype(int); wy = np.clip(sw[:, 1], 0, H_IMG - 1).astype(int)
zm_ = maximum_filter(np.where(np.isfinite(Z), Z, -np.inf), 3)
vseen = (sw[:, 0] > 1) & (sw[:, 0] < W_IMG - 2) & (sw[:, 1] > 1) & (sw[:, 1] < H_IMG - 2) & (dw <= zm_[wy, wx] + 0.0005)
used = np.zeros(nW, bool); used[Fw] = True
seed_ok = used & vseen & (inside_mm[wy, wx] > 0.6) & (np.abs(tmm0[wy, wx]) > 1.0)
geo = {}
for flag in (True, False):
    sd_ = np.flatnonzero(seed_ok & (upper0[wy, wx] == flag))
    geo[flag] = np.minimum(dijkstra(graph, directed=False, indices=sd_, min_only=True), 0.03)
wup_v = (1 / (1 + np.exp(-np.clip((geo[False] - geo[True]) / 0.0008, -30, 30))))
gmin_v = np.minimum(geo[True], geo[False])
att = np.stack([wup_v, gmin_v], 1)[weld]
(wscr,), _ = raster(Sp, F[near], (H_IMG, W_IMG), depth=Sd, attrs=(att,))
wimg = np.nan_to_num(wscr[..., 0], nan=0.5)
seam_geo = seam.copy()
for k_, x_ in enumerate(np.clip(xs.astype(int), 0, W_IMG - 1)):
    y0_, y1_ = int(seam[k_] - 2.2 * mm), int(seam[k_] + 2.2 * mm)
    lo_i = np.flatnonzero(wimg[y0_:y1_, x_] < 0.5)
    if len(lo_i) and lo_i[0] > 0: seam_geo[k_] = y0_ + lo_i[0]
seam_geo = gaussian_filter1d(median_filter(seam_geo, 7, mode='nearest'), 0.1 * mm)
w_g = np.clip((np.minimum(U, 1 - U) - 0.04) / 0.07, 0, 1)
print('LIP_DRAW seam from the surfaces: moved up to %.2f mm' % (np.abs(seam_geo - seam)[w_g > 0.5].max() / mm))
seam = seam * (1 - w_g) + seam_geo * w_g
top = np.minimum(top, seam - 0.02); bot = np.maximum(bot, seam + 0.02)

# ---- 2. the lips
Lmed = {}
for sd, m_ in ((1, up_m), (-1, lo_m)):
    core = m_ & (inside_mm > 0.9) & (np.abs(gy - np.interp(gx, xs, seam)) > 1.2 * mm) & (np.abs(gx - W_IMG / 2) < 0.3 * (xR - xL))
    p = lab0[core]
    lo_, hi_ = np.percentile(p[:, 0], [20, 75])
    p = p[(p[:, 0] >= lo_) & (p[:, 0] <= hi_)]
    Lmed[sd] = np.median(p, 0)
    print('LIP_DRAW the person\'s %s lip, median Lab %s' % ('upper' if sd > 0 else 'lower', np.round(Lmed[sd], 1)))
# the upper: the measured lower lip's colour, a little darker, its hue halfway to the upper's. The lower lip's own: darker and
# redder than measured (the lit texture's lower lip is pale with its highlight; in the person's own unlit input render the
# lower lip is about as dark as the upper and much redder, and painted as measured it read chalky; our light and sheen go on top)
mea = np.array([E('LD_L', Lmed[-1][0]), E('LD_A', Lmed[-1][1]), E('LD_B', Lmed[-1][2])])
base_up = mea.copy(); base_up[0] -= UP_DARK; base_up[1] = 0.5 * (mea[1] + Lmed[1][1]); base_up[2] = 0.5 * (mea[2] + Lmed[1][2])
base_lo = mea + np.array([E('LD_LO_DL', -5.0), E('LD_LO_DA', 3.5), E('LD_LO_DB', 1.0)])

xi = np.clip(gx, xs[0], xs[-1])
u2 = (xi - xL) / (xR - xL)
top2, bot2, seam2 = np.interp(xi, xs, top), np.interp(xi, xs, bot), np.interp(xi, xs, seam)
upper = gy < seam2
height = np.where(upper, seam2 - top2, bot2 - seam2) / mm                    # mm
tmm = np.where(upper, seam2 - gy, gy - seam2) / mm                           # mm from the seam into the lip
v2 = np.clip(tmm / np.maximum(height, 0.4), 0, 1.3)
s_mm = (gx - W_IMG / 2) / mm


# ---- the person's own lips, their fine detail and colour variation only.
# Taken: the lightness finer than HP_MM (creases, grain, small glints) and the colour's drift from each lip's median (a*, b*).
# Not taken: any broader lightness (the seam's shadow, the corners', the upper lip's dark), which our surface light replaces;
# the band SRC_SEAM mm round the input's painted seam and the outline's rim are left out before filtering, so no halo of either
# comes in. Mapped to our shape by lip coordinates (u along the mouth, v from the seam to the outline, in each lip)
OUTER_U = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291)
OUTER_L = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291)
cpts = {int(r.split()[0]): np.array([float(v) for v in r.split()[1:]]) for r in open(f'{O}/mouthfit/check_lines.txt') if r.strip()}
scur = np.load(f'{O}/mouthfit/seam_curve.npz')


def line_y(ids):
    from scipy.interpolate import CubicSpline
    Q = np.array([cpts[i] for i in ids]); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    d = CubicSpline(t, Q)(np.linspace(0, t[-1], 3000)); o = np.argsort(d[:, 0])
    return lambda x: np.interp(x, d[o, 0], d[o, 1])


s_up, s_lo = line_y(OUTER_U), line_y(OUTER_L)
s_seam = lambda x: np.interp(x, scur['x'], scur['y'])
sx0, sx1 = cpts[61][0], cpts[291][0]
camj = __import__('json').load(open(f'{O}/lidfit/warp/v0_cam.json'))
SPX = camj['res'][1] / (camj['width_m'] * 1000)                              # the source camera's px per mm


def from_source(path, off, K):
    """(lightness detail, a* drift, b* drift, weight) of the design's lip pixels, from an image of the input's lips seen by the
    lid-fit camera (its pixel (x, y) at ((x - off) * K) in the image)"""
    im = np.asarray(Image.open(path).convert('RGB'), np.float32) / 255
    sl = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)
    iy_, ix_ = np.mgrid[0:im.shape[0], 0:im.shape[1]].astype(np.float32) + 0.5
    X, Y = ix_ / K + off[0], iy_ / K + off[1]
    px_mm = SPX * K
    us = (X - sx0) / (sx1 - sx0); sm_ = s_seam(X); up_ = Y < sm_
    hgt = np.maximum(np.where(up_, sm_ - s_up(X), s_lo(X) - sm_), 1.0)
    inside = np.where(up_, Y - s_up(X), s_lo(X) - Y)
    rim_ = np.where(up_, E('LD_SRC_RIM_UP', 1.1), E('LD_SRC_RIM_LO', 0.7))     # mm inside the outline left out (the upper's rim
    core = (us > 0.12) & (us < 0.88) & (np.abs(Y - sm_) > E('LD_SRC_SEAM', 0.75) * SPX) & (inside > rim_ * SPX)   # light drew two bright lines)

    def local(v, m, sig):
        return gaussian_filter(v * m, sig) / np.maximum(gaussian_filter(m.astype(np.float32), sig), 1e-4)
    hp = np.zeros(X.shape, np.float32); drift = np.zeros(X.shape + (2,), np.float32)
    for flag in (True, False):
        m_ = core & (up_ == flag)
        hp_ = sl[..., 0] - local(sl[..., 0], m_, E('LD_HP_MM', 0.6) * px_mm)
        hp[m_] = np.clip(hp_[m_], -E('LD_HP_CLIP', 7.0), E('LD_HP_CLIP', 7.0))
        for k in range(2):
            c_ = sl[..., k + 1] - np.median(sl[..., k + 1][m_])
            near_ = local(c_, m_, 0.25 * px_mm); far_ = local(c_, m_, 1.2 * px_mm)
            w_ = np.clip(gaussian_filter(m_.astype(np.float32), 0.25 * px_mm) * 2, 0, 1)
            lip_ = (up_ == flag)
            drift[..., k][lip_] = (near_ * w_ + far_ * (1 - w_))[lip_]
    msoft = np.clip(gaussian_filter(core.astype(np.float32), 0.2 * px_mm) * 1.6 - 0.3, 0, 1) * core
    # at the design's lip pixels: the same u in the source, and across the lip the design's height spread over the rows the
    # source gives (from past the seam's band to inside the rim; reflected there instead, it drew a mirrored line across)
    ud = 0.13 + 0.74 * np.clip(u2, 0, 1); ud = np.where((u2 > 0.2) & (u2 < 0.8), np.clip(u2, 0, 1), ud)
    ud = np.clip(u2, 0, 1) * (1 - np.clip((np.abs(u2 - 0.5) - 0.25) / 0.25, 0, 1)) + ud * np.clip((np.abs(u2 - 0.5) - 0.25) / 0.25, 0, 1)
    xs_ = sx0 + ud * (sx1 - sx0)
    hh = np.maximum(np.where(upper, s_seam(xs_) - s_up(xs_), s_lo(xs_) - s_seam(xs_)), 1.0)
    vmin = np.minimum((E('LD_SRC_SEAM', 0.75) + 0.15) * SPX / hh, 0.45)
    vmax = np.maximum(1 - (np.where(upper, E('LD_SRC_RIM_UP', 1.1), E('LD_SRC_RIM_LO', 0.7)) + 0.15) * SPX / hh, vmin + 0.2)
    vs = vmin + np.clip(v2, 0, 1) * (vmax - vmin)
    ys_ = s_seam(xs_) + np.where(upper, -1.0, 1.0) * vs * hh
    cx, cy = (xs_ - off[0]) * K - 0.5, (ys_ - off[1]) * K - 0.5
    at = lambda v: map_coordinates(v, [cy, cx], order=1, mode='nearest')
    seen_ = gaussian_filter((msoft > 0.05).astype(np.float32), 0.3 * px_mm)
    return at(hp), np.clip(at(drift[..., 0]), -3, 2.5), np.clip(at(drift[..., 1]), -2.5, 2.5), at(np.maximum(msoft, np.clip(seen_ * 2 - 0.6, 0, 1) * (np.abs(hp) > 0)))


lab = np.zeros((H_IMG, W_IMG, 3), np.float32)
lipc = np.where(upper[..., None], base_up, base_lo).astype(np.float32)
lab[:] = lipc
du = u2 - 0.5
# the lips' volume from their own surface: a soft light from above and in front on the mesh's normals (the set that shows
# them is unlit, so the light is painted in). No creases are drawn by us: drawn as dark lines they did not read as lips
(nimg,), _ = raster(Sp, F[near], (H_IMG, W_IMG), depth=Sd, attrs=(glb_tex.accessor(js, bs, prim['attributes']['NORMAL']).reshape(-1, 3).astype(np.float64),))
nimg = np.nan_to_num(nimg)
nsm = np.zeros_like(nimg)
for m_ in (upper & seen, ~upper & seen):                                     # smoothed within each lip, not across the seam
    den = gaussian_filter(m_.astype(np.float64), 0.7 * mm)
    sm_ = np.stack([gaussian_filter(nimg[..., k] * m_, 0.7 * mm) / np.maximum(den, 1e-6) for k in range(3)], -1)
    nsm[m_] = sm_[m_]
nsm /= np.linalg.norm(nsm, axis=-1, keepdims=True) + 1e-9
Ld = np.array([0.0, E('LD_LIGHT_UP', 0.72), 1.0]); Ld /= np.linalg.norm(Ld)
Hd = Ld - fwd; Hd /= np.linalg.norm(Hd)
dif = np.clip((nsm @ Ld + 0.35) / 1.35, 0, 1)
spc = np.clip(nsm @ Hd, 0, 1) ** SHINE
core_ = mask_t & (np.abs(du) < 0.3)
shade = KD * (dif - np.median(dif[core_]))
shade = np.where(upper, np.clip(shade, -3.0, 5.0), np.clip(shade, -9.0, 7.0))   # the upper not dark
lab[..., 0] += shade - 6.0 * np.clip((np.abs(du) - 0.3) / 0.2, 0, 1) ** 1.5     # and the corners a little darker
# the sheen: broad, on the lower lip mostly, fading to the corners and the border (the source's own detail breaks it up)
sheen = KS * spc * np.where(upper, 0.35, 1.0) * np.clip((0.42 - np.abs(du)) / 0.2, 0, 1) * np.clip(inside_mm / 0.9, 0, 1)
lab[..., 0] += sheen
lab[..., 1] -= 0.3 * sheen
# fuller colour in the lower lip's middle
lab[..., 1] += np.where(upper, 0.0, E('LD_RICH', 2.5) * np.exp(-(du / 0.3) ** 2 - ((v2 - 0.45) / 0.4) ** 2))
# the person's own detail: the unlit input render (what the approved lines were read from), and LD_SRC2 (another render, its
# image path, x offset, y offset and scale) when given
# (path, offset, scale, gain on the upper lip, gain on the lower). With a lit render too (lip_source.py: mouthfit/lips_lit.png,
# for a person with TEX_GLB) the lower lip's detail comes mostly from it (its creases and glints), the upper's from the unlit
unlit_ = f'{O}/lidfit/warp/v0_tripo.png'
lit_ = f'{O}/mouthfit/lips_lit.png'
if os.path.exists(lit_):
    j_ = __import__('json').load(open(lit_[:-4] + '.json'))
    srcs = [(unlit_, (0.0, 0.0), 1.0, E('LD_SRC_UP', 1.2), E('LD_SRC_LO', 0.3)),
            (lit_, tuple(j_['offset']), float(j_['scale']), E('LD_SRC2_UP', 0.0), E('LD_SRC2_LO', 1.0))]
else:
    srcs = [(unlit_, (0.0, 0.0), 1.0, E('LD_SRC_UP', 1.3), E('LD_SRC_LO', 1.5))]
fade_ = np.clip(inside_mm / 0.8, 0, 1) * np.clip((np.minimum(u2, 1 - u2) - 0.06) / 0.14, 0, 1)
for i_, (path_, off_, K_, gu_, gd_) in enumerate(srcs):
    hp_, da_, db_, ws_ = from_source(path_, off_, K_)
    gl_ = np.where(upper, gu_, gd_)
    lab[..., 0] += gl_ * hp_ * ws_ * fade_
    if i_ == 0:
        lab[..., 1] += E('LD_SRC_C', 0.6) * da_ * fade_
        lab[..., 2] += E('LD_SRC_C', 0.6) * db_ * fade_
    print('LIP_DRAW detail from %s: L* spread (95th - 5th) %.1f, a* drift %.1f..%.1f' % (os.path.basename(path_), np.ptp(np.percentile((gl_ * hp_ * ws_)[mask_t], [5, 95])), np.percentile(da_[mask_t], 5), np.percentile(da_[mask_t], 95)))
lab[..., 0] += 0.2 * noise2((H_IMG, W_IMG), 0.13 * mm, 0.13 * mm, SEED + 23)
lab_noseam = lab.copy()                                                       # what the inner sides take: no contact shadow
# the contact shadow where the lips meet: narrow, fading before the corners
dsy = (gy - seam2) / mm
cu = np.clip(np.minimum(u2, 1 - u2) / 0.05, 0, 1)
ao = np.where(upper, AO_U * np.exp(-(dsy / 0.5) ** 2) + 0.3 * AO_U * np.exp(-(dsy / 1.4) ** 2), AO_L * np.exp(-(dsy / 0.42) ** 2))
ao = ao * (0.55 + 0.45 * cu)
ao *= 1 + 0.16 * map_coordinates(noise2((8, 2048), 1, 14, SEED + 31), [np.zeros_like(gx), gx], order=1, mode='wrap')
lab[..., 0] -= ao
lab[..., 1] += 0.12 * ao

# the border: soft, a little uneven, the lip turning toward the skin just inside it
edge_n = noise2((H_IMG, W_IMG), 0.45 * mm, 0.45 * mm, SEED + 41)
din = inside_mm + 0.07 * edge_n
bw = np.where(upper, E('LD_BW_UP', 0.85), E('LD_BW_LO', 1.05))
alpha = np.clip(0.5 + din / bw, 0, 1); alpha = alpha * alpha * (3 - 2 * alpha)
tow = np.clip(1 - (din - 0.1) / np.where(upper, 1.1, 1.5), 0, 1) * np.where(upper, 0.3, 0.3)
# by the seam the lip stays lip right up to the corners (where the lips thin out, mixing toward skin there showed as pale
# slivers on the opened lips' edges)
core = np.clip(1 - (tmm - 0.25) / 0.45, 0, 1) * np.clip(din / 0.12 + 0.5, 0, 1)
tow = tow * (1 - core)
alpha = np.maximum(alpha, core)
lab = lab * (1 - tow[..., None]) + plate * tow[..., None]
# the skin just over the upper line catches a little more light
roll = np.exp(-((inside_mm + 0.75) / 0.5) ** 2) * upper * np.clip((np.minimum(u2, 1 - u2) - 0.12) / 0.15, 0, 1)
plate_r = plate.copy(); plate_r[..., 0] += E('LD_ROLL', 2.0) * roll
comp = plate_r * (1 - alpha[..., None]) + lab * alpha[..., None]
# the corners: a small soft dot where the lips end, drawn inward along the seam
for x_, y_, inward in ((xL, yL, 1), (xR, yR, -1)):
    dxm = (gx - (x_ + inward * 0.9 * mm)) / mm; dym = (gy - np.interp(np.clip(gx, xs[0], xs[-1]), xs, seam)) / mm
    dot = np.exp(-(dxm / np.where(dxm * inward < 0, 0.75, 1.9)) ** 2 - (dym / 0.38) ** 2)
    dcol = np.array([base_lo[0] - E('LD_CORNER', 17.0), base_lo[1] + 0.5, base_lo[2]], np.float32)
    w_ = (E('LD_CORNER_W', 0.7) * dot)[..., None]
    comp = comp * (1 - w_) + dcol * w_
# the zone's edge feathered into the skin as it was
zf = np.clip(distance_transform_edt(zone) / (0.9 * mm), 0, 1)
zf = gaussian_filter(zf.astype(np.float32), 0.25 * mm) * zone
design = lab0 * (1 - zf[..., None]) + comp * zf[..., None]
design_rgb = np.clip(cv2.cvtColor(design.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1)

if DESIGN:
    os.makedirs(DESIGN, exist_ok=True)
    Image.fromarray((design_rgb * 255 * seen[..., None]).astype(np.uint8)).save(f'{DESIGN}/design.png')
    Image.fromarray((view0 * 255).astype(np.uint8)).save(f'{DESIGN}/before.png')
    ov = (view0 * 255).astype(np.uint8).copy()
    ct, _ = cv2.findContours(both.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(ov, ct, -1, (255, 140, 0), 2, cv2.LINE_AA)
    cv2.polylines(ov, [np.round(poly).astype(np.int32)], True, (0, 230, 255), 2, cv2.LINE_AA)
    cv2.polylines(ov, [np.round(np.stack([xs, seam], 1)).astype(np.int32)], False, (255, 0, 255), 1, cv2.LINE_AA)
    Image.fromarray(ov).save(f'{DESIGN}/outline.png')

# ---- 3. into the texture
# every texel of the triangles near the mouth, 3 x 3 places in each: seen from the design camera, it takes the design there
S = 3
cent = UVp[F[near]].mean(1)
# the face's and the mouth bag's islands lie far apart in the texture: rastered each in its own box
groups = [near[cent[:, 1] < 0.73 * TH], near[cent[:, 1] >= 0.73 * TH]]
tex_att = np.full((TH, TW, 2), np.nan)
for g in groups:
    if not len(g): continue
    q = UVp[F[g]].reshape(-1, 2)
    x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - 2, 0); x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 2, [TW, TH])
    (am,), _ = raster((UVp - [x0, y0]) * S, F[g], ((y1 - y0) * S, (x1 - x0) * S), attrs=(att,), eps=0.02)
    ok = np.isfinite(am[..., 0]); yy, xx = np.nonzero(ok)
    sm_ = np.zeros((y1 - y0, x1 - x0, 2)); n_ = np.zeros((y1 - y0, x1 - x0))
    np.add.at(n_, (yy // S, xx // S), 1)
    for k_ in range(2): np.add.at(sm_[..., k_], (yy // S, xx // S), am[yy, xx, k_])
    tex_att[y0:y1, x0:x1][n_ > 0] = sm_[n_ > 0] / n_[n_ > 0][:, None]
acc = np.zeros((TH, TW, 3), np.float64); cnt = np.zeros((TH, TW)); wacc = np.zeros((TH, TW))
P_all = np.full((TH, TW, 3), np.nan); vis_t = np.zeros((TH, TW), bool); have_t = np.zeros((TH, TW), bool)
for g in groups:
    if not len(g): continue
    q = UVp[F[g]].reshape(-1, 2)
    x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - 2, 0); x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 2, [TW, TH])
    (pm3,), _ = raster((UVp - [x0, y0]) * S, F[g], ((y1 - y0) * S, (x1 - x0) * S), attrs=(V,), eps=0.02)
    ok = np.isfinite(pm3[..., 0])
    yy, xx = np.nonzero(ok); P = pm3[yy, xx]
    scr, d = project(P)
    sx_ = np.clip(scr[:, 0], 0, W_IMG - 1.001); sy_ = np.clip(scr[:, 1], 0, H_IMG - 1.001)
    onimg = (scr[:, 0] > 1) & (scr[:, 0] < W_IMG - 2) & (scr[:, 1] > 1) & (scr[:, 1] < H_IMG - 2)
    # seen: not behind the front surface (the nearest of the pixel and its neighbours, 0.5 mm allowed)
    vis = onimg & (d <= zm_[sy_.astype(int), sx_.astype(int)] + E('LD_ZTOL', 0.0005))
    # an upper texel at the line reads the upper's side only: across it the lower lip's lighter colour mixed in (a pale thread
    # along the opened upper lip). Small bits of the upper surface also stand in front of the lower lip up to 0.7 mm under
    # the line: closed they lie on the lower lip, opened on the upper's edge, so they take a colour between the two
    wt_ = np.nan_to_num(tex_att[yy // S + y0, xx // S + x0, 0], nan=0.5)
    ln_ = np.interp(sx_, xs, seam)
    uu_ = (sx_ - xL) / (xR - xL)
    under = sy_ - ln_                                                       # px under the line
    mix_ = np.interp(under, [1.0, 3.0, 0.5 * mm, 0.75 * mm], [1.0, E('LD_BITS', 0.9), E('LD_BITS', 0.9), 0.0])
    mix_ = mix_ * ((wt_ > 0.8) & (under > -1.0) & (uu_ > 0.07) & (uu_ < 0.93))
    col = bil(design_rgb, sx_, sy_)
    up_ = bil(design_rgb, sx_, ln_ - 1.0)
    col = col * (1 - mix_[:, None]) + up_ * mix_[:, None]
    wz = map_coordinates(zf, [sy_ - 0.5, sx_ - 0.5], order=1)
    ty, tx_ = yy // S + y0, xx // S + x0
    np.add.at(cnt, (ty[vis], tx_[vis]), 1)
    for k in range(3): np.add.at(acc[..., k], (ty[vis], tx_[vis]), col[vis, k])
    np.add.at(wacc, (ty[vis], tx_[vis]), (wz[vis] > 0.001).astype(float) * np.clip(wz[vis] * 50, 0, 1))
    have_t[ty, tx_] = True
    # each texel's place: the mean of its samples
    ps = np.zeros((y1 - y0, x1 - x0, 3)); pc = np.zeros((y1 - y0, x1 - x0))
    np.add.at(pc, (yy // S, xx // S), 1)
    for k in range(3): np.add.at(ps[..., k], (yy // S, xx // S), P[:, k])
    m_ = pc > 0
    P_all[y0:y1, x0:x1][m_] = ps[m_] / pc[m_][:, None]

vis_t = cnt >= E('LD_MINVIS', 2)
out = tex.copy()
newc = (acc / np.maximum(cnt, 1)[..., None]).astype(np.float32)
touched = vis_t & (wacc > 0)
out[touched] = newc[touched]

# ---- 4. the inner sides and what else near the lips the design view cannot see
vy, vx = np.nonzero(vis_t)
vP = P_all[vy, vx]
vs, _ = project(vP)
vsx = np.clip(vs[:, 0].astype(int), 0, W_IMG - 1); vsy = np.clip(vs[:, 1].astype(int), 0, H_IMG - 1)
is_lip = (inside_mm[vsy, vsx] > 0.15) & (np.abs(vs[:, 0] - W_IMG / 2) < (xR - xL) / 2 + 2)
lipP = vP[is_lip]
noseam_rgb = np.clip(cv2.cvtColor((plate * (1 - alpha[..., None]) + lab_noseam * alpha[..., None]).astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1)
# the inner sides take the lip a little way in from the visible border (not the contact line or the pale rim)
good = (inside_mm[vsy, vsx] > 0.8) & (np.abs(tmm[vsy, vsx]) < 2.2)
srcP = vP[good]; src_col = noseam_rgb[vsy[good], vsx[good]]; src_up = upper[vsy[good], vsx[good]]
tree_lip = cKDTree(lipP)
hy, hx = np.nonzero(have_t & ~vis_t)
hP = P_all[hy, hx]
dl = tree_lip.query(hP)[0]
INNER = E('LD_INNER', 7.0) / 1000
nearl = (dl < INNER) & (np.abs(hP[:, 0] - M[0]) < (xR - xL) / mm / 2000 + 0.002)
hy, hx, hP, dl = hy[nearl], hx[nearl], hP[nearl], dl[nearl]
wup = np.nan_to_num(tex_att[hy, hx, 0], nan=0.5); gd = np.nan_to_num(tex_att[hy, hx, 1], nan=0.003)
sides = {}
for flag in (True, False):
    tr = cKDTree(srcP[src_up == flag])
    dd, jj = tr.query(hP, k=64)
    wgt = 1 / (dd + 0.0012) ** 2; wgt /= wgt.sum(1, keepdims=True)
    cc = (src_col[src_up == flag][jj] * wgt[..., None]).sum(1)
    lb = cv2.cvtColor(cc.astype(np.float32)[None], cv2.COLOR_RGB2LAB)[0]
    # the inner side starts as dark as the contact shadow it meets and comes back slowly: opened, the closed seam's shadow lies
    # partway into the inner side, and a lighter inner side made it a second lip line
    ramp = np.clip(gd / (E('LD_RIM_MM', 2.5) / 1000), 0, 1); ramp = ramp * ramp * (3 - 2 * ramp)
    a0 = 1.15 * AO_U if flag else 1.2 * AO_L
    lb[:, 0] -= a0 + (E('LD_IN_L', 8.0) - a0) * ramp
    lb[:, 1] += 1.2 + 2.3 * np.clip(gd / 0.004, 0, 1)
    sides[flag] = lb
lb = sides[True] * wup[:, None] + sides[False] * (1 - wup[:, None])
# a faint unevenness, broad enough for the texture's 0.3 mm a texel, and darker the deeper in (no folds drawn in here
# either: with the lips' creases gone, they were the last lines)
xm_ = (hP[:, 0] - M[0]) * 1000
lb[:, 0] += E('LD_IN_MOTTLE', 0.8) * map_coordinates(noise2((400, 800), 6, 6, SEED + 51), [(hP[:, 1] - M[1]) * 8000 + 200, xm_ * 8 + 400], order=1, mode='wrap')
lb[:, 0] -= E('LD_IN_DEEP', 3.0) * np.clip((gd - 0.0015) / 0.004, 0, 1)
col_in = np.clip(cv2.cvtColor(lb.astype(np.float32)[None], cv2.COLOR_LAB2RGB)[0], 0, 1)
w_in = np.clip((INNER - dl) / 0.002, 0, 1)[:, None]
out[hy, hx] = out[hy, hx] * (1 - w_in) + col_in * w_in
# padding: the texels just outside the triangles take the nearest painted one (bilinear reads at the islands' edges)
painted = np.zeros((TH, TW), bool); painted[touched] = True; painted[hy[w_in[:, 0] > 0.5], hx[w_in[:, 0] > 0.5]] = True
pad = binary_dilation(painted, iterations=3) & ~have_t
if pad.any():
    ys_, xs_ = np.nonzero(painted); y0, y1, x0, x1 = ys_.min() - 4, ys_.max() + 5, xs_.min() - 4, xs_.max() + 5
    for yy0, yy1, xx0, xx1 in ((y0, min(y1, int(0.73 * TH)), x0, x1), (max(y0, int(0.73 * TH)), y1, x0, x1)):
        if yy1 <= yy0: continue
        sub = painted[yy0:yy1, xx0:xx1]
        if not sub.any(): continue
        idx = distance_transform_edt(~sub, return_distances=False, return_indices=True)
        p_ = pad[yy0:yy1, xx0:xx1]
        o_ = out[yy0:yy1, xx0:xx1]
        o_[p_] = o_[idx[0][p_], idx[1][p_]]
print('LIP_DRAW texels: seen %d, inner %d, padded %d; mouth %.1f mm wide' % (touched.sum(), (w_in > 0.5).sum(), pad.sum(), (xR - xL) / mm))
buf = io.BytesIO(); Image.fromarray((np.clip(out, 0, 1) * 255).round().astype(np.uint8)).save(buf, 'PNG')
glb_tex.save(dst, js, bs, {img_name: buf.getvalue()})
print('LIP_DRAW wrote', dst)
