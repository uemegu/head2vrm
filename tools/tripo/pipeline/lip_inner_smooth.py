"""The lips tidied where the open mouth's edge and the closed seam showed small steps and chips.
usage: lip_inner_smooth.py IN.vrm OUT.vrm PERSON_OUT_DIR      (after lip_subdivide.py, before lip_draw.py)
  LIS_IT (12): the number of Taubin steps' pairs; LIS_UNDER (0.05 mm), LIS_ABOVE (0.05 mm), LIS_WIDTH (0.72): the lift

1. LIFT: bits of the upper lip standing in front of the lower one under the line the lips meet on (closed they showed as
small chips on the lower lip, dark dots in a lit view) go up to the line: upper-lip vertices (they do not follow the jaw)
seen from the front or turned 25 or 50 degrees, below the line, within LIS_WIDTH of the half width. Nearer the corners it
drew streaks down from them (0.95 was tried). Pushing them into the lower lip along its normals was tried too: at the
contact those point up, and it dragged the upper's resting edge down. Left: two slivers at the seam in a lit 3/4 view at
4x, the upper lip's underside where it overlaps the lower one.
2. EVEN: on the opened mouth's edge two or three rows of vertices lie almost on one another, and the outline stepped from
row to row (small teeth along the upper lip's edge at 4x). The vertices round the mouth that the closed mouth does not show (behind its front, seen from the design view of lip_draw.py) are evened, in the
rest shape and in every morph target's moves, by Taubin's two steps (shrink then grow back, so the lips do not thin). The
visible vertices do not move in this step: the closed mouth looks as it did. Neighbours are taken on a mesh joined by place
and facing (the zipped lips' vertices share places).

"""
import os, sys

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.sparse import coo_matrix, diags

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'look'))
import glb_tex

src, dst, O = sys.argv[1:4]
E = lambda k, d: float(os.environ.get(k, d))
IT = int(os.environ.get('LIS_IT', 12))
js, bs = glb_tex.load(src)
node = next(n for n in js['nodes'] if n.get('name') == 'Human')
prim = js['meshes'][node['mesh']]['primitives'][0]


def span(ai):
    a = js['accessors'][ai]; v = js['bufferViews'][a['bufferView']]
    return a, v.get('byteOffset', 0) + a.get('byteOffset', 0)


P = glb_tex.accessor(js, bs, prim['attributes']['POSITION']).reshape(-1, 3).astype(np.float64)
N = glb_tex.accessor(js, bs, prim['attributes']['NORMAL']).reshape(-1, 3).astype(np.float64)
F = glb_tex.accessor(js, bs, prim['indices']).reshape(-1, 3).astype(np.int64)
co = np.load(f'{O}/uvmesh.npz')['co']; s = np.load(f'{O}/mouthfit/seam_curve.npz')
rows = co[np.r_[s['rowU'], s['rowL']]]
YM = float(np.median(rows[:, 2])); HW = float(np.abs(rows[:, 0]).max())          # the base mesh's z is the VRM's y
zf = P[(np.abs(P[:, 0]) < 0.01) & (np.abs(P[:, 1] - YM) < 0.01), 2].max()

# ---- what the closed mouth shows: a z-buffer from lip_draw.py's view
M = np.array([0.0, YM, zf - 0.006]); pitch = np.radians(3.5)
fwd = -np.array([0.0, np.sin(pitch), np.cos(pitch)]); Cc = M - fwd * 0.43
right = np.array([1.0, 0.0, 0.0]); up = np.cross(right, fwd); up /= np.linalg.norm(up)
PX = 12.0; W, H = int(70 * PX), int(50 * PX); FOC = PX * 1000 * 0.43


def project(X):
    q = X - Cc; d = q @ fwd
    return np.stack([W / 2 + FOC * (q @ right) / d, H / 2 - FOC * (q @ up) / d], -1), d


def seen_from(X, yaw):
    """which vertices the closed mouth shows from lip_draw.py's view turned yaw degrees about the vertical through M"""
    c_, s_ = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    Rm = np.array([[c_, 0, s_], [0, 1, 0], [-s_, 0, c_]])
    Y = (X - M) @ Rm.T + M
    Sp, Sd = project(Y)
    Z = np.full((H, W), np.inf)
    for t in F[np.linalg.norm(X[F].mean(1) - M, axis=1) < 0.05]:
        a, b, c = Sp[t]
        x0, y0 = np.floor(np.minimum(np.minimum(a, b), c) - 0.5).astype(int); x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if x1 < x0 or y1 < y0 or abs(den) < 1e-12: continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        l0 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / den
        l1 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / den
        l2 = 1 - l0 - l1; ins = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        z = 1 / (l0 / Sd[t[0]] + l1 / Sd[t[1]] + l2 / Sd[t[2]])
        sub = Z[y0:y1 + 1, x0:x1 + 1]; win = ins & (z < sub); sub[win] = z[win]
    zm = maximum_filter(np.where(np.isfinite(Z), Z, -np.inf), 3)
    ix = np.clip(Sp[:, 0], 0, W - 1).astype(int); iy = np.clip(Sp[:, 1], 0, H - 1).astype(int)
    return Sd <= zm[iy, ix] + 0.0004


visible = seen_from(P, 0)

# ---- bits of the upper lip standing in front of the lower one under the line they meet on, seen from the front or turned:
# lifted to the line (closed they showed as small chips on the lower lip, dark dots in a lit view; opened, as pale threads).
# Pushing them into the lower lip along its normals was tried: at the contact those point up, and it dragged the upper's
# resting edge down with them
presets = js['extensions']['VRMC_vrm']['expressions']['preset']
hn = js['nodes'].index(node)
Da = np.zeros_like(P)
for b_ in presets['aa']['morphTargetBinds']:
    if b_['node'] == hn: Da += b_['weight'] * glb_tex.accessor(js, bs, prim['targets'][b_['index']]['POSITION']).reshape(-1, 3)
jaw = Da[:, 1] < 0.5 * Da[:, 1].min()                                     # goes down with the jaw: the lower lip's side
raw_ = glb_tex.load(f'{O}/face_raw.vrm')
n_ = next(n for n in raw_[0]['nodes'] if n.get('name') == 'Human')
P0 = glb_tex.accessor(raw_[0], raw_[1], raw_[0]['meshes'][n_['mesh']]['primitives'][0]['attributes']['POSITION']).reshape(-1, 3).astype(np.float64)
B2G = lambda c: np.stack([c[:, 0], c[:, 2], -c[:, 1]], 1)
from scipy.spatial import cKDTree
rid = cKDTree(P0).query(B2G(rows))[1]                                      # the seam rows' vertex numbers (kept by the splitting)
row = P[rid]; row = row[np.argsort(row[:, 0])]                            # the line the lips meet on: height by x
bins = np.linspace(row[0, 0], row[-1, 0], 25); mid_ = 0.5 * (bins[1:] + bins[:-1])
sel_ = [(row[:, 0] >= lo) & (row[:, 0] <= hi) for lo, hi in zip(bins[:-1], bins[1:])]
hl = np.array([np.median(row[k, 1]) if k.any() else np.nan for k in sel_])
hl = np.interp(mid_, mid_[np.isfinite(hl)], hl[np.isfinite(hl)])
under = np.interp(P[:, 0], mid_, hl) - P[:, 1]                             # m under the line
any_view = visible.copy()
for yaw in (-50, -25, 25, 50):
    any_view |= seen_from(P, yaw)
bits = (~jaw) & any_view & (under > E('LIS_UNDER', 0.05) / 1000) & (under < 0.0016) & (np.abs(P[:, 0]) < E('LIS_WIDTH', 0.72) * HW) & (P[:, 2] > zf - 0.016)
lift = np.where(bits, under + E('LIS_ABOVE', 0.05) / 1000, 0.0)
print('LIP_INNER_SMOOTH %d upper vertices under the line lifted to it, at most %.2f mm' % (bits.sum(), lift.max() * 1000))
P = P.copy(); P[:, 1] += lift
visible = seen_from(P, 0)

# ---- the mesh joined by place and facing
_, weld = np.unique(np.concatenate([np.round(P / 2e-6), np.round(N * 2.5)], 1).astype(np.int64), axis=0, return_inverse=True)
weld = weld.ravel(); nw = weld.max() + 1
rep = np.zeros(nw, int); rep[weld] = np.arange(len(P))
vis_w = np.zeros(nw, bool); np.logical_or.at(vis_w, weld, visible)
WP = P[rep]
zone = (np.abs(WP[:, 0]) < HW + 0.003) & (np.abs(WP[:, 1] - YM) < 0.010) & (WP[:, 2] > zf - 0.02) & ~vis_w
Fw = weld[F]
ed = np.unique(np.sort(np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), axis=1), axis=0)
ed = ed[ed[:, 0] != ed[:, 1]]
A = coo_matrix((np.ones(2 * len(ed)), (np.r_[ed[:, 0], ed[:, 1]], np.r_[ed[:, 1], ed[:, 0]])), (nw, nw)).tocsr()
L = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
# full strength in the zone, half on its ring next to what is visible
near_vis = np.asarray(A @ vis_w.astype(float)).ravel() > 0
w = zone.astype(float) * np.where(near_vis, 0.5, 1.0)


def taubin(X):
    Y = X.copy()
    for k in range(2 * IT):
        f = 0.5 if k % 2 == 0 else -0.53
        Y = Y + f * w[:, None] * (L @ Y - Y)
    return Y


def put(ai, X):
    global bs
    a, o = span(ai)
    data = X.astype('<f4').tobytes()
    bs = bs[:o] + data + bs[o + len(data):]
    a['min'] = X.min(0).tolist(); a['max'] = X.max(0).tolist()


bs = bytes(bs)
newW = taubin(WP)
dP = (newW - WP)[weld] * (w[weld] > 0)[:, None]
put(prim['attributes']['POSITION'], P + dP)       # P already holds the pushed bits
for t in prim.get('targets', []):
    if 'POSITION' not in t: continue
    D = glb_tex.accessor(js, bs, t['POSITION']).reshape(-1, 3).astype(np.float64)
    DW = D[rep]
    if np.abs(DW[zone]).max() < 1e-6: continue
    nD = taubin(DW)
    put(t['POSITION'], D + (nD - DW)[weld] * (w[weld] > 0)[:, None])
print('LIP_INNER_SMOOTH %d vertex places evened (hidden when closed), rest moved at most %.2f mm' % (zone.sum(), np.linalg.norm(dP, axis=1).max() * 1000))
glb_tex.save(dst, js, bs, {})
