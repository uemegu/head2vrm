"""The lips' inner rims made smooth along the mouth, in a VRM's rest shape.

usage: lip_rim_smooth.py IN.vrm OUT.vrm PERSON_OUT_DIR      (after vowels.py: the evening goes into each vowel's fix_<vowel> target)
  PERSON_OUT_DIR: the person's run folder (out/): mouthfit/seam_curve.npz (the seam rows), uvmesh.npz (the base mesh's places)
  RIM_SIGMA (1.5): the evening along each row, in rows' points; RIM_REACH (2.5): mm round a row point its move fades over

Why: with the mouth open on "u" and "o" the upper lip's inner edge was a saw: the seam rows (mouth_arap.py fitted
them to the portrait's line seen from the front) zigzag front to back by about 1 mm and up and down by 0.4 mm from point to
point. Closed, the lips touch there and it doesn't show; opened, the rim is the lip's outline. Each row's points are evened
along the row (up-down and front-back; across and the two corners kept), and the vertices round each point move with it,
fading over RIM_REACH. The evening goes into each vowel's corrective target only, so the closed mouth keeps its own rim.
"""
import json, os, struct, sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

src, dst, O = sys.argv[1:4]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from mouth_y import mouth_y
YM = mouth_y(sys.argv[3] if len(sys.argv) > 3 else None)   # the mouth's height (mouth_y.py)
SIGMA = float(os.environ.get('RIM_SIGMA', 1.5)); REACH = float(os.environ.get('RIM_REACH', 2.5)) / 1000
raw = open(src, 'rb').read()
jl = struct.unpack_from('<I', raw, 12)[0]
g = json.loads(raw[20:20 + jl]); binary = raw[20 + jl + 8:]
views = [bytearray(binary[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]) for v in g['bufferViews']]
head = next(n for n in g['nodes'] if n.get('name') == 'Human')
prim = g['meshes'][head['mesh']]['primitives'][0]
ai = prim['attributes']['POSITION']; a = g['accessors'][ai]
P = np.frombuffer(bytes(views[a['bufferView']]), '<f4', a['count'] * 3, a.get('byteOffset', 0)).reshape(-1, 3).astype(float)

co = np.load(f'{O}/uvmesh.npz')['co']; s = np.load(f'{O}/mouthfit/seam_curve.npz')
B2G = lambda c: np.stack([c[:, 0], c[:, 2], -c[:, 1]], 1)
SYM = os.environ.get('RIM_SYM', '1') == '1'
END_FADE = float(os.environ.get('RIM_END_FADE', 5)) / 1000
mesh = g['meshes'][head['mesh']]; names = mesh.get('extras', {}).get('targetNames') or []
hn = g['nodes'].index(head)
presets = g['extensions']['VRMC_vrm']['expressions']['preset']


def tacc(i):
    ta = g['accessors'][i]
    return np.frombuffer(bytes(views[ta['bufferView']]), '<f4', ta['count'] * 3, ta.get('byteOffset', 0)).reshape(-1, 3).astype(float)


def total(v):
    D = np.zeros_like(P); fw = 0; fi = names.index(f'fix_{v}') if f'fix_{v}' in names else -1
    for b in presets[v]['morphTargetBinds']:
        if b['node'] != hn: continue
        D += b['weight'] * tacc(prim['targets'][b['index']]['POSITION'])
        if b['index'] == fi: fw = b['weight']
    return D, fi, fw


tree = cKDTree(P)
rows = {}
for name in ('rowU', 'rowL'):
    q = np.unique(B2G(co[s[name]]).round(6), axis=0); q = q[np.argsort(q[:, 0])]
    rows[name] = (q, [tree.query_ball_point(x, 2e-5) for x in q])
# the lips' outer edges (where lip meets skin), upper and lower: their vertices from the lip mask (in the texture), ordered across
# the mouth; on the vowels they are evened by place across (a Gaussian of OUT_SIGMA mm) and mirrored like the rows
OUT = os.environ.get('RIM_OUT', '0') == '1'   # off: the lip-skin border runs across triangles here (a staircase), not along edges; OUT_SIGMA = float(os.environ.get('OUT_SIGMA', 2.0)) / 1000
outer = {}
if OUT:
    Mlip = np.load(f'{O}/mouthfit/lip_mask.npy') > 0.5
    UVa = g['accessors'][prim['attributes']['TEXCOORD_0']]
    UV = np.frombuffer(bytes(views[UVa['bufferView']]), '<f4', UVa['count'] * 2, UVa.get('byteOffset', 0)).reshape(-1, 2)
    Ia = g['accessors'][prim['indices']]
    Tri = np.frombuffer(bytes(views[Ia['bufferView']]), {5125: '<u4', 5123: '<u2'}[Ia['componentType']], Ia['count'], Ia.get('byteOffset', 0)).reshape(-1, 3)
    hh, ww = Mlip.shape
    islip = Mlip[np.clip((UV[:, 1] * hh).astype(int), 0, hh - 1), np.clip((UV[:, 0] * ww).astype(int), 0, ww - 1)]
    near_mouth = (np.abs(P[:, 0]) < 0.03) & (np.abs(P[:, 1] - YM) < 0.02)
    skin_nb = np.zeros(len(P), bool)
    for t in Tri:
        l = islip[t]
        if l.any() and not l.all(): skin_nb[t[l]] = True
    rowsP = np.vstack([q for q, _ in rows.values()])
    away = cKDTree(rowsP).query(P)[0] > 0.0015                  # not the rims
    border = np.where(skin_nb & near_mouth & away)[0]
    zf = P[(np.abs(P[:, 0]) < 0.01) & (np.abs(P[:, 1] - YM) < 0.01), 2].max()
    border = border[P[border, 2] > zf - 0.012]                    # the front, not the lining
    outer = {'outU': border[P[border, 1] > YM + 0.0], 'outL': border[P[border, 1] <= YM]}
    for k, b_ in outer.items():
        print(f'LIP_RIM {k}: {len(b_)} border vertices')
# a row's moves spread only to its own lip (the lips lie half a millimetre apart when closed): the vertices that go with the jaw
# on "a" for the lower row, the others for the upper
Da = total('aa')[0]; jaw = Da[:, 1] < 0.5 * Da[:, 1].min()
for v in ('aa', 'ih', 'ou', 'ee', 'oh'):
    if f'fix_{v}' not in names: continue
    D, fi, fw = total(v)
    if not fw: continue
    move = np.zeros_like(P); weight = np.zeros(len(P)); most = []; exact = []
    for name, (q, ids) in rows.items():
        Q = np.array([q[k] + D[ids[k][0]] if ids[k] else q[k] for k in range(len(q))])   # the row on the vowel
        tgt = Q.copy()
        if SYM:   # the same on both sides: each point averaged with the row's point at the mirrored rest place, mirrored
            rx = q[:, 0]
            Qm = np.stack([-np.interp(-rx, rx, Q[:, 0]), np.interp(-rx, rx, Q[:, 1]), np.interp(-rx, rx, Q[:, 2])], 1)
            tgt = (Q + Qm) / 2
        tgt[:, 1:] = gaussian_filter1d(tgt[:, 1:], SIGMA, axis=0, mode='nearest')   # and even along the row
        tgt[[0, -1]] = Q[[0, -1]]                                  # the corners stay (corner_hold.py holds them)
        # and fading in from the corners over END_FADE mm (moving the points next to a corner, which stays, folded the left
        # corner's lips over each other)
        de = np.minimum(q[:, 0] - q[0, 0], q[-1, 0] - q[:, 0]); fe = np.clip(de / END_FADE, 0, 1); fe = fe * fe * (3 - 2 * fe)
        d = (tgt - Q) * fe[:, None]; most.append(np.abs(d).max())
        own = ~jaw if name == 'rowU' else jaw
        for p, dp in zip(q, d):
            idx = np.array(tree.query_ball_point(p, REACH), int)
            idx = idx[own[idx]] if len(idx) else idx
            if not len(idx): continue
            w = np.exp(-(np.linalg.norm(P[idx] - p, axis=1) / (REACH / 2)) ** 2)
            move[idx] += w[:, None] * dp; weight[idx] += w
        exact.append((ids, d))
    for name, bv in outer.items():
        if not len(bv): continue
        Q = P[bv] + D[bv]; rx = P[bv, 0]
        o_ = np.argsort(rx); Qs = Q[o_]; rxs = rx[o_]
        tgt = Q.copy()
        if SYM:
            Qm = np.stack([-np.interp(-rx, rxs, Qs[:, 0]), np.interp(-rx, rxs, Qs[:, 1]), np.interp(-rx, rxs, Qs[:, 2])], 1)
            tgt = (Q + Qm) / 2
        kw = np.exp(-((rx[:, None] - rx[None]) / OUT_SIGMA) ** 2)
        sm = (kw @ tgt) / kw.sum(1, keepdims=True)
        tgt[:, 1:] = sm[:, 1:]
        ends = np.abs(rx) > np.abs(rx).max() - 0.004                 # by the corners: as they are
        tgt[ends] = Q[ends]
        d = tgt - Q; most.append(np.abs(d).max())
        grp = jaw if name == 'outL' else ~jaw
        for p, dp in zip(P[bv], d):
            idx = np.array(tree.query_ball_point(p, REACH), int)
            idx = idx[grp[idx]] if len(idx) else idx
            if not len(idx): continue
            w = np.exp(-(np.linalg.norm(P[idx] - p, axis=1) / (REACH / 2)) ** 2)
            move[idx] += w[:, None] * dp; weight[idx] += w
        exact.append((list(bv[:, None]), d))
    has = weight > 0
    M = np.zeros_like(P); M[has] = move[has] / np.maximum(weight[has], 1.0)[:, None]
    for ids, d in exact:   # the rows' own vertices take their moves whole (the averaging above thinned them)
        for k, i in enumerate(ids):
            M[i] = d[k]
    ti = prim['targets'][fi]['POSITION']; F = tacc(ti) + M / fw
    ta = g['accessors'][ti]; data = F.astype('<f4').tobytes()
    views[ta['bufferView']][ta.get('byteOffset', 0):ta.get('byteOffset', 0) + len(data)] = data
    ta['min'] = F.min(0).tolist(); ta['max'] = F.max(0).tolist()
    print(f'LIP_RIM {v}: rows moved at most {max(most) * 1000:.2f} mm (evened{" and mirrored" if SYM else ""})')

out_bin = bytearray()
for v, dta in zip(g['bufferViews'], views):
    out_bin += b'\0' * (-len(out_bin) % 4)
    v['byteOffset'] = len(out_bin); v['byteLength'] = len(dta); out_bin += dta
out_bin += b'\0' * (-len(out_bin) % 4)
g['buffers'][0]['byteLength'] = len(out_bin)
js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
open(dst, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(out_bin)) + struct.pack('<I', len(js)) + b'JSON' + js
                      + struct.pack('<I', len(out_bin)) + b'BIN\0' + out_bin)
print(f'LIP_RIM vertices moved {int(has.sum())}')
