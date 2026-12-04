"""The mouth made the same on both sides: one side's shape, moves and texture mirrored onto the other.

usage: mirror_mouth.py IN.vrm OUT.vrm PERSON_OUT_DIR      (late in the mouth stage, before lip_subdivide.py; uvmesh.npz = the fitted base mesh)
  MIRROR_KEEP (-): the side kept ('-' the picture's left, the face's right, x < 0; '+' the other)
  MIRROR_RX (40) / MIRROR_RY (24): mm, the half sizes of the ellipse round the mouth that is mirrored (fading over its outer 30%)

Why: the face round the
mouth is not the same on both sides (the closed mouth's right corner higher, the open "a" pointed at one end and round at the
other, the picture's right corner folding on every vowel). Patching each symptom did not reach it. Here every vertex on the
mirrored side takes the mirror of the kept side's surface at its mirrored place (the closest point on the kept side's
triangles, its moves interpolated there too, for every morph target), and every texel there takes the kept side's colour at
the mirrored surface point, so shape, every expression and the texture are symmetric round the mouth.
"""
import io, json, os, struct, sys

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

src, dst = sys.argv[1:3]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from mouth_y import mouth_y
YM = mouth_y(sys.argv[3] if len(sys.argv) > 3 else None)   # the mouth's height (mouth_y.py)
KEEP = os.environ.get('MIRROR_KEEP', '-'); RX = float(os.environ.get('MIRROR_RX', 40)) / 1000; RY = float(os.environ.get('MIRROR_RY', 24)) / 1000
raw = open(src, 'rb').read(); jl = struct.unpack_from('<I', raw, 12)[0]
g = json.loads(raw[20:20 + jl]); binary = raw[20 + jl + 8:]
views = [bytearray(binary[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]) for v in g['bufferViews']]
DT = {5126: '<f4', 5125: '<u4', 5123: '<u2'}; NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3}


def acc(i):
    a = g['accessors'][i]; n = NC[a['type']]
    x = np.frombuffer(bytes(views[a['bufferView']]), DT[a['componentType']], a['count'] * n, a.get('byteOffset', 0))
    return (x.reshape(-1, n) if n > 1 else x).astype(float if a['componentType'] == 5126 else np.int64)


def put(i, X):
    a = g['accessors'][i]; data = X.astype('<f4').tobytes()
    views[a['bufferView']][a.get('byteOffset', 0):a.get('byteOffset', 0) + len(data)] = data
    a['min'] = X.min(0).tolist(); a['max'] = X.max(0).tolist()


head = next(n for n in g['nodes'] if n.get('name') == 'Human'); prim = g['meshes'][head['mesh']]['primitives'][0]
P = acc(prim['attributes']['POSITION']); UV = acc(prim['attributes']['TEXCOORD_0']); T = acc(prim['indices']).reshape(-1, 3)
sg = -1.0 if KEEP == '-' else 1.0                  # the kept side's sign of x
zf = P[(np.abs(P[:, 0]) < 0.01) & (np.abs(P[:, 1] - YM) < 0.01), 2].max()
cy = YM


def weight(X):
    e = np.sqrt((X[:, 0] / RX) ** 2 + ((X[:, 1] - cy) / RY) ** 2)
    t = np.clip((1.0 - e) / 0.3, 0, 1); w = t * t * (3 - 2 * t)
    return w * (X[:, 2] > zf - 0.035) * (X[:, 0] * sg < 0)       # the other side only


# the kept side's triangles round the mouth (a margin past the middle so the middle is covered)
near = (np.abs(P[:, 0]) < RX * 1.1) & (np.abs(P[:, 1] - cy) < RY * 1.1) & (P[:, 2] > zf - 0.04)
srcT = T[near[T].all(1) & (P[T][:, :, 0] * sg > -0.0015).all(1)]
A, B, C = P[srcT[:, 0]], P[srcT[:, 1]], P[srcT[:, 2]]
cent = (A + B + C) / 3; ctree = cKDTree(cent)


TN = np.cross(B - A, C - A); TN /= np.linalg.norm(TN, axis=1, keepdims=True) + 1e-30
presets = g['extensions']['VRMC_vrm']['expressions']['preset']; hn = g['nodes'].index(head)
Da = np.zeros_like(P)
for b_ in presets['aa']['morphTargetBinds']:
    if b_['node'] == hn: Da += b_['weight'] * acc(prim['targets'][b_['index']]['POSITION'])
JAW = Da[:, 1] < 0.5 * Da[:, 1].min()                     # goes with the jaw on "a" (the lower lip) or not
TJAW = JAW[srcT].sum(1) >= 2


def closest(Q, k=24, QN=None, QJ=None):
    """The closest point on the kept side's triangles to each of Q (only triangles facing the same way and on the same lip as
    the query, where QN / QJ are given: where the lips meet, the nearest surface is often the other lip's): (triangle, barycentrics)."""
    _, cand = ctree.query(Q, k=k)
    best_d = np.full(len(Q), np.inf); best_t = np.zeros(len(Q), int); best_b = np.zeros((len(Q), 3))
    for j in range(k):
        t = cand[:, j]; a, b, c = A[t], B[t], C[t]
        ab, ac, ap = b - a, c - a, Q - a
        d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
        n = np.cross(ab, ac); nn = (n * n).sum(1) + 1e-30
        # project to the plane, barycentrics, then clamp onto the triangle (edges by projection)
        qp = Q - ((Q - a) * n).sum(1)[:, None] * n / nn[:, None]
        v0, v1, v2 = ab, ac, qp - a
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1); d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = d00 * d11 - d01 * d01 + 1e-30
        bv = (d11 * d20 - d01 * d21) / den; bw = (d00 * d21 - d01 * d20) / den; bu = 1 - bv - bw
        bary = np.stack([bu, bv, bw], 1)
        out = (bary < 0).any(1)
        if out.any():   # outside: the closest point on the three edges
            cands = []
            for (p0, p1, i0, i1) in ((a, b, 0, 1), (b, c, 1, 2), (c, a, 2, 0)):
                e = p1 - p0; s = np.clip(((Q - p0) * e).sum(1) / ((e * e).sum(1) + 1e-30), 0, 1)
                pt = p0 + s[:, None] * e; bb = np.zeros((len(Q), 3)); bb[np.arange(len(Q)), i0] = 1 - s; bb[np.arange(len(Q)), i1] = s
                cands.append((np.linalg.norm(Q - pt, axis=1), bb))
            de = np.stack([c_[0] for c_ in cands], 1); ie = de.argmin(1)
            be = np.stack([c_[1] for c_ in cands], 1)[np.arange(len(Q)), ie]
            bary[out] = be[out]
        pt = bary[:, :1] * a + bary[:, 1:2] * b + bary[:, 2:3] * c
        d = np.linalg.norm(Q - pt, axis=1)
        if QN is not None:
            d = np.where((TN[t] * QN).sum(1) > 0.2, d, np.inf)
        if QJ is not None:
            d = np.where(TJAW[t] == QJ, d, np.inf)
        better = d < best_d
        best_d[better] = d[better]; best_t[better] = t[better]; best_b[better] = bary[better]
    return best_t, best_b, best_d


M = np.array([-1.0, 1.0, 1.0])
# ---- the left-right pairs from the base mesh (MakeHuman's template is exactly symmetric; the fitted face keeps its numbering) ----
O = sys.argv[3]
co = np.load(f'{O}/uvmesh.npz')['co']; B2G = lambda c: np.stack([c[:, 0], c[:, 2], -c[:, 1]], 1)
TPL = os.environ.get('MIRROR_TEMPLATE') or next(p_ for p_ in (os.path.join(os.environ.get('MPFB_DATA', '/-'), '3dobjs/base.obj'),
      os.path.expanduser('~/Library/Application Support/Blender/5.2/extensions/blender_org/mpfb/data/3dobjs/base.obj'),
      os.path.expanduser('~/Library/Application Support/Blender/5.2/extensions/.user/blender_org/mpfb/data/3dobjs/base.obj')) if os.path.exists(p_))
tv = np.array([[float(x) for x in l.split()[1:4]] for l in open(TPL) if l.startswith('v ')])
assert len(tv) == len(co), 'the template and the fitted base mesh differ'
dm, mi = cKDTree(tv).query(tv * [-1, 1, 1]); assert dm.max() < 1e-5
d_, base = cKDTree(B2G(co)).query(P)                      # each file vertex's base vertex
onbase = d_ < 2e-5
first = {}                                                 # base vertex -> one file vertex
for v_ in np.where(onbase)[0]: first.setdefault(base[v_], v_)
w = weight(P) * onbase
idx = np.array([v_ for v_ in np.where(w > 0)[0] if mi[base[v_]] in first], int)
mv = np.array([first[mi[base[v_]]] for v_ in idx], int)    # its mirror's file vertex
newP = P.copy(); newP[idx] = (1 - w[idx, None]) * P[idx] + w[idx, None] * (P[mv] * M)
print(f'MIRROR_MOUTH {len(idx)} vertices from their mirror on the {"x<0" if sg < 0 else "x>0"} side (base mesh pairs); moved at most {np.linalg.norm(newP - P, axis=1).max() * 1000:.2f} mm')
put(prim['attributes']['POSITION'], newP)
for t_ in prim.get('targets', []):
    for key in ('POSITION', 'NORMAL'):
        if key not in t_: continue
        D = acc(t_[key]); Dn = D.copy(); Dn[idx] = (1 - w[idx, None]) * D[idx] + w[idx, None] * (D[mv] * M); put(t_[key], Dn)
if 'NORMAL' in prim['attributes']:
    N = acc(prim['attributes']['NORMAL']); Nn = N.copy(); Nn[idx] = (1 - w[idx, None]) * N[idx] + w[idx, None] * (N[mv] * M)
    Nn[idx] /= np.linalg.norm(Nn[idx], axis=1, keepdims=True) + 1e-12; put(prim['attributes']['NORMAL'], Nn)

# ---- the texture: each texel of a mirrored-side triangle takes the colour at the same barycentrics of its mirror triangle ----
img_i = g['textures'][g['materials'][prim['material']]['pbrMetallicRoughness']['baseColorTexture']['index']]['source']
im = Image.open(io.BytesIO(bytes(views[g['images'][img_i]['bufferView']]))); mode = im.mode
a0 = np.asarray(im.convert('RGBA')).astype(np.float32); H, Wd = a0.shape[:2]; out = a0.copy()
# MIRROR_DETAIL=1: on the skin the mirrored side takes the kept side's colour without its fine grain (blur of MIRROR_DETAIL_PX)
# and keeps its own grain; mirrored pores met at the middle in a light streak below the lower lip. The lips (mouthfit/lip_mask.npy)
# are mirrored whole, so their outline stays one line
from scipy import ndimage as _nd
DETAIL = os.environ.get('MIRROR_DETAIL', '0') == '1'
low = a0; lipw = None
if DETAIL:
    sg = float(os.environ.get('MIRROR_DETAIL_PX', 3))
    low = np.stack([_nd.gaussian_filter(a0[..., c], sg) for c in range(4)], -1)
    lipw = np.zeros((H, Wd), np.float32)
    lp = os.path.join(sys.argv[3], 'mouthfit', 'lip_mask.npy')
    if os.path.exists(lp):
        lm = np.load(lp).astype(np.float32)
        if lm.shape == (H, Wd):
            red = a0[..., 0] - a0[..., 1]
            if (red * lm[::-1]).sum() > (red * lm).sum(): lm = lm[::-1]   # the mask's rows the other way up
            lipw = np.clip(_nd.gaussian_filter(_nd.binary_dilation(lm > 0.5, iterations=6).astype(np.float32), 3) * 1.5, 0, 1)
tri_of = {}
for k, t in enumerate(T):
    if onbase[t].all(): tri_of.setdefault(tuple(sorted(base[t])), []).append(k)
done = 0
for k, t in enumerate(T):
    wt3 = w[t]
    if not onbase[t].all() or wt3.max() <= 0: continue
    key = tuple(sorted(mi[base[t]]))
    if key not in tri_of: continue
    # the mirror triangle on the same UV island: of its copies, the one whose UVs lie nearest... any copy has the same colour
    # only if it is on the same island; choose by the island of the kept side's own vertex copies (nearest in UV to the others)
    cands = tri_of[key]
    tm = T[cands[0]]
    order = [list(base[tm]).index(mi[b_]) for b_ in base[t]]   # tm's vertex for each of t's
    uvd = UV[t] * [Wd, H]; uvs = UV[tm[order]] * [Wd, H]
    x0, y0 = np.floor(uvd.min(0)).astype(int); x1, y1 = np.ceil(uvd.max(0)).astype(int)
    if (x1 - x0) * (y1 - y0) > 40000: continue
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
    (ax, ay), (bx, by), (cx_, cy_) = uvd
    den = (by - cy_) * (ax - cx_) + (cx_ - bx) * (ay - cy_)
    if abs(den) < 1e-12: continue
    l1 = ((by - cy_) * (gx - cx_) + (cx_ - bx) * (gy - cy_)) / den; l2 = ((cy_ - ay) * (gx - cx_) + (ax - cx_) * (gy - cy_)) / den; l3 = 1 - l1 - l2
    m = (l1 >= -0.02) & (l2 >= -0.02) & (l3 >= -0.02)
    if not m.any(): continue
    px_, py_ = (gx[m] - .5).astype(int), (gy[m] - .5).astype(int)
    ok = (px_ >= 0) & (py_ >= 0) & (px_ < Wd) & (py_ < H)
    L1, L2, L3 = l1[m][ok], l2[m][ok], l3[m][ok]; px_, py_ = px_[ok], py_[ok]
    s_ = L1[:, None] * uvs[0] + L2[:, None] * uvs[1] + L3[:, None] * uvs[2] - 0.5
    sx0 = np.clip(np.floor(s_[:, 0]).astype(int), 0, Wd - 2); sy0 = np.clip(np.floor(s_[:, 1]).astype(int), 0, H - 2)
    fx = np.clip(s_[:, 0] - sx0, 0, 1)[:, None]; fy = np.clip(s_[:, 1] - sy0, 0, 1)[:, None]
    col = a0[sy0, sx0] * (1 - fx) * (1 - fy) + a0[sy0, sx0 + 1] * fx * (1 - fy) + a0[sy0 + 1, sx0] * (1 - fx) * fy + a0[sy0 + 1, sx0 + 1] * fx * fy
    if DETAIL:
        cl = low[sy0, sx0] * (1 - fx) * (1 - fy) + low[sy0, sx0 + 1] * fx * (1 - fy) + low[sy0 + 1, sx0] * (1 - fx) * fy + low[sy0 + 1, sx0 + 1] * fx * fy
        lw = lipw[py_, px_][:, None]
        col = lw * col + (1 - lw) * (cl + a0[py_, px_] - low[py_, px_])
    wt = (L1 * wt3[0] + L2 * wt3[1] + L3 * wt3[2])[:, None]
    out[py_, px_] = (1 - wt) * a0[py_, px_] + wt * col
    done += len(px_)
oim = Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8), 'RGBA')
if mode != 'RGBA': oim = oim.convert(mode if mode in ('RGB', 'L') else 'RGB')
buf = io.BytesIO(); oim.save(buf, 'PNG'); views[g['images'][img_i]['bufferView']] = bytearray(buf.getvalue())
print(f'MIRROR_MOUTH texels mirrored: {done}')

out_bin = bytearray()
for v, dta in zip(g['bufferViews'], views):
    out_bin += b'\0' * (-len(out_bin) % 4)
    v['byteOffset'] = len(out_bin); v['byteLength'] = len(dta); out_bin += dta
out_bin += b'\0' * (-len(out_bin) % 4)
g['buffers'][0]['byteLength'] = len(out_bin)
js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
open(dst, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(out_bin)) + struct.pack('<I', len(js)) + b'JSON' + js
                      + struct.pack('<I', len(out_bin)) + b'BIN\0' + out_bin)
