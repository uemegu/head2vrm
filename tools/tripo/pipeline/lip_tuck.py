"""The lips' inner sides kept tucked in on each vowel: they move with their lip's rim, as they lie in the closed mouth.

usage: lip_tuck.py IN.vrm OUT.vrm PERSON_OUT_DIR      (after vowels.py and lip_rim_smooth.py; into each vowel's fix_<vowel> target)
  TUCK_LIPS (U): which lips (U upper, L lower, UL both); TUCK_REACH (1.0): mm past the inner side the hold fades over

Why: the closed mouth's line between the lips is the
texture's dark band by the seam, which the closed mouth must keep. Opened, the vowels rolled each lip's inner side (hidden
when closed) out below that band, so the upper lip showed lip, dark band, a light strip, then the mouth: a band across the
lip instead of an edge. Here every vertex of a lip's inner side (the triangles the closed mouth hides, by z-buffer from the
front and 45 degrees each way, within 4 mm of the seam) moves on each vowel as its nearest rim vertex (the seam row) does,
so it stays behind the rim as it is closed and the band lies along the opening's edge.
"""
import json, os, struct, sys

import numpy as np
from scipy.spatial import cKDTree

src, dst, O = sys.argv[1:4]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from mouth_y import mouth_y
YM = mouth_y(sys.argv[3] if len(sys.argv) > 3 else None)   # the mouth's height (mouth_y.py)
LIPS = os.environ.get('TUCK_LIPS', 'U'); REACH = float(os.environ.get('TUCK_REACH', 1.0)) / 1000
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


hn = next(i for i, n in enumerate(g['nodes']) if n.get('name') == 'Human')
mesh = g['meshes'][g['nodes'][hn]['mesh']]; prim = mesh['primitives'][0]; names = mesh.get('extras', {}).get('targetNames') or []
P = acc(prim['attributes']['POSITION']); T = acc(prim['indices']).reshape(-1, 3)
co = np.load(f'{O}/uvmesh.npz')['co']; s = np.load(f'{O}/mouthfit/seam_curve.npz')
B2G = lambda c: np.stack([c[:, 0], c[:, 2], -c[:, 1]], 1)
rowU, rowL = B2G(co[s['rowU']]), B2G(co[s['rowL']])
vt = cKDTree(P)
rim = {k: np.unique(np.concatenate([vt.query_ball_point(x, 2e-5) for x in r])).astype(int) for k, r in (('U', rowU), ('L', rowL))}

# the triangles the closed mouth hides (as lip_inner_paint.py finds them)
zf = P[(np.abs(P[:, 0]) < 0.01) & (np.abs(P[:, 1] - YM) < 0.01), 2].max()
near = (np.abs(P[:, 0]) < 0.04) & (np.abs(P[:, 1] - YM) < 0.03) & (P[:, 2] > zf - 0.05)
Tn = T[near[T].all(1)]; seen = np.zeros(len(Tn), bool)
for ang in (0.0, -0.785, 0.785):
    c, sn = np.cos(ang), np.sin(ang)
    X = P[:, 0] * c + P[:, 2] * sn; Z = -P[:, 0] * sn + P[:, 2] * c; Y = P[:, 1]; px = 1e-4
    x0, y0 = X[Tn].min(), Y[Tn].min()
    zb = np.full((int((Y[Tn].max() - y0) / px) + 2, int((X[Tn].max() - x0) / px) + 2), -np.inf); own = np.full(zb.shape, -1)
    for k, t in enumerate(Tn):
        xs, ys, zs = (X[t] - x0) / px, (Y[t] - y0) / px, Z[t]
        gx, gy = np.meshgrid(np.arange(int(xs.min()), int(np.ceil(xs.max())) + 1) + .5, np.arange(int(ys.min()), int(np.ceil(ys.max())) + 1) + .5)
        den = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(den) < 1e-12: continue
        l1 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / den
        l2 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / den; l3 = 1 - l1 - l2
        m = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
        if not m.any(): continue
        z = (l1 * zs[0] + l2 * zs[1] + l3 * zs[2])[m]; iy, ix = (gy[m] - .5).astype(int), (gx[m] - .5).astype(int)
        b = z > zb[iy, ix]; zb[iy[b], ix[b]] = z[b]; own[iy[b], ix[b]] = k
    seen[np.unique(own[own >= 0])] = True
cent = Tn.mean(1) if False else P[Tn].mean(1)
dU = cKDTree(rowU).query(cent)[0]; dL = cKDTree(rowL).query(cent)[0]
hidden = (~seen) & (np.minimum(dU, dL) < 0.004)
# only the lips' own UV island (the mouth's lining joins there and must keep moving with the jaw)
UV = acc(prim['attributes']['TEXCOORD_0'])
rim_uv = UV[np.concatenate([rim['U'], rim['L']])]
hidden &= cKDTree(rim_uv).query(UV[Tn].mean(1))[0] < 60 / 4096
presets = g['extensions']['VRMC_vrm']['expressions']['preset']


def pose(v):
    D = np.zeros_like(P); fw = 0; fi = names.index(f'fix_{v}') if f'fix_{v}' in names else -1
    for b in presets[v]['morphTargetBinds']:
        if b['node'] != hn: continue
        D += b['weight'] * acc(prim['targets'][b['index']]['POSITION'])
        if b['index'] == fi: fw = b['weight']
    return D, fi, fw


# each inner-side vertex follows the rim it already moves with on "a" (the upper lip's or the lower's: in the closed mouth the
# two inner sides lie close, and by distance alone part of the lower lip's went to the upper rim and was pulled 12 mm)
Da = pose('aa')[0]
inner = np.unique(Tn[hidden].ravel()); inner = inner[~np.isin(inner, np.concatenate([rim['U'], rim['L']]))]
_, weld = np.unique(P.round(6), axis=0, return_inverse=True); weld = weld.ravel()
inner = np.where(np.isin(weld, weld[inner]))[0]                  # every copy of a place (no cracks at UV seams)
inner = inner[~np.isin(inner, np.concatenate([rim['U'], rim['L']]))]
w = np.zeros(len(P)); follow = np.zeros(len(P), int)
cand = {}
for k in 'UL':
    d, jj = cKDTree(P[rim[k]]).query(P[inner]); cand[k] = rim[k][jj]
errU = np.linalg.norm(Da[inner] - Da[cand['U']], axis=1); errL = np.linalg.norm(Da[inner] - Da[cand['L']], axis=1)
isU = errU <= errL
for k in LIPS:
    sel = isU if k == 'U' else ~isU
    w[inner[sel]] = 1.0; follow[inner[sel]] = cand[k][sel]
    print(f'LIP_TUCK {k}: {int(sel.sum())} inner-side vertices')
for v in ('aa', 'ih', 'ou', 'ee', 'oh'):
    if f'fix_{v}' not in names: continue
    fi = names.index(f'fix_{v}')
    D, fi, fw = pose(v)
    if not fw: continue
    change = w[:, None] * (D[follow] - D)
    F = acc(prim['targets'][fi]['POSITION']); put(prim['targets'][fi]['POSITION'], F + change / fw)
    if os.environ.get('TUCK_DEBUG') and v == 'aa':
        big = np.where(np.linalg.norm(change, axis=1) > 0.003)[0]
        for i in big[:12]:
            print('   v', i, 'rest', (P[i] * 1000).round(1), 'D', (D[i] * 1000).round(1), 'rim D', (D[follow[i]] * 1000).round(1), 'rim rest', (P[follow[i]] * 1000).round(1), 'isU' if i in set(inner[isU]) else 'L')
        print('   n big', len(big))
    print(f'LIP_TUCK {v}: most change {np.linalg.norm(change, axis=1).max() * 1000:.2f} mm')

out_bin = bytearray()
for v, dta in zip(g['bufferViews'], views):
    out_bin += b'\0' * (-len(out_bin) % 4)
    v['byteOffset'] = len(out_bin); v['byteLength'] = len(dta); out_bin += dta
out_bin += b'\0' * (-len(out_bin) % 4)
g['buffers'][0]['byteLength'] = len(out_bin)
js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
open(dst, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(out_bin)) + struct.pack('<I', len(js)) + b'JSON' + js
                      + struct.pack('<I', len(out_bin)) + b'BIN\0' + out_bin)
