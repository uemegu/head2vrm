"""The lower lip rounded on the pursed vowels: its front evened (Laplacian, on the vowel's shape), into the vowel's fix target.

usage: lip_round.py IN.vrm OUT.vrm      (after vowels.py)
  ROUND_VOWELS (oh,ou): which vowels; ROUND_ITERS (6), ROUND_LAMBDA (0.5): the evening's steps and strength

Why: on "o" the lower lip's lower edge came to a point in the middle (a V, the reference's is round): the base mesh
has few vertices there, and the pursing pulls its middle vertex down and forward. Here the vowel's shape is evened over the
lower lip's front (welded neighbours, so UV seams don't matter), fading out at its edge; the closed mouth is not touched.
"""
import json, os, struct, sys
from collections import defaultdict

import numpy as np

src, dst = sys.argv[1:3]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from mouth_y import mouth_y
YM = mouth_y(sys.argv[3] if len(sys.argv) > 3 else None)   # the mouth's height (mouth_y.py)
VOW = os.environ.get('ROUND_VOWELS', 'oh,ou').split(','); IT = int(os.environ.get('ROUND_ITERS', 15)); LAM = float(os.environ.get('ROUND_LAMBDA', 0.5)); MU = float(os.environ.get('ROUND_MU', -0.53))
raw = open(src, 'rb').read(); jl = struct.unpack_from('<I', raw, 12)[0]
g = json.loads(raw[20:20 + jl]); binary = raw[20 + jl + 8:]
views = [bytearray(binary[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]) for v in g['bufferViews']]


def acc(i, n=3, dt='<f4'):
    a = g['accessors'][i]
    return np.frombuffer(bytes(views[a['bufferView']]), dt, a['count'] * n, a.get('byteOffset', 0)).reshape(-1, n) if n > 1 else \
        np.frombuffer(bytes(views[a['bufferView']]), dt, a['count'], a.get('byteOffset', 0))


hn = next(i for i, n in enumerate(g['nodes']) if n.get('name') == 'Human')
mesh = g['meshes'][g['nodes'][hn]['mesh']]; prim = mesh['primitives'][0]; names = mesh.get('extras', {}).get('targetNames') or []
P = acc(prim['attributes']['POSITION']).astype(float)
ia = g['accessors'][prim['indices']]; T = acc(prim['indices'], 1, {5125: '<u4', 5123: '<u2'}[ia['componentType']]).reshape(-1, 3)
_, weld = np.unique(P.round(6), axis=0, return_inverse=True); weld = weld.ravel(); nw = weld.max() + 1
nb = defaultdict(set)
for t in weld[T]:
    for a_ in range(3):
        nb[t[a_]].update((t[(a_ + 1) % 3], t[(a_ + 2) % 3]))
rep = np.zeros(nw, int); rep[weld] = np.arange(len(P))
W = P[rep]
zf = P[(np.abs(P[:, 0]) < 0.01) & (np.abs(P[:, 1] - YM) < 0.01), 2].max()
presets = g['extensions']['VRMC_vrm']['expressions']['preset']


def total(v):
    D = np.zeros_like(P); fw = 0; fi = names.index(f'fix_{v}') if f'fix_{v}' in names else -1
    for b in presets[v]['morphTargetBinds']:
        if b['node'] != hn: continue
        D += b['weight'] * acc(prim['targets'][b['index']]['POSITION']).astype(float)
        if b['index'] == fi: fw = b['weight']
    return D, fi, fw


# the lower lip's front: with the jaw on "a", in front, round the middle (16 x 9 mm, below the mouth's line), fading at its edge
Da = total('aa')[0]
jaw = (Da[rep, 1] < 0.5 * Da[:, 1].min())
e = np.sqrt((W[:, 0] / 0.016) ** 2 + ((W[:, 1] - (YM - 0.005)) / 0.009) ** 2)
x = np.clip((1.4 - e) / 0.4, 0, 1); wgt = x * x * (3 - 2 * x) * jaw * (W[:, 2] > zf - 0.008)
for v in VOW:
    if f'fix_{v}' not in names: continue
    D, fi, fw = total(v)
    if not fw: continue
    X = W + D[rep]; Y = X.copy()
    for k_ in range(2 * IT):   # Taubin's two steps (shrink, then grow back): a plain average thinned the lip
        f_ = LAM if k_ % 2 == 0 else MU
        avg = np.array([Y[list(nb[i])].mean(0) if nb[i] else Y[i] for i in range(nw)])
        Y = Y + f_ * wgt[:, None] * (avg - Y)
    ch = (Y - X)[weld]
    a = g['accessors'][prim['targets'][fi]['POSITION']]
    F = acc(prim['targets'][fi]['POSITION']).astype(float) + ch / fw
    data = F.astype('<f4').tobytes(); views[a['bufferView']][a.get('byteOffset', 0):a.get('byteOffset', 0) + len(data)] = data
    a['min'] = F.min(0).tolist(); a['max'] = F.max(0).tolist()
    print(f'LIP_ROUND {v}: most change {np.linalg.norm(ch, axis=1).max() * 1000:.2f} mm over {int((wgt > 0).sum())} places')

out_bin = bytearray()
for v, dta in zip(g['bufferViews'], views):
    out_bin += b'\0' * (-len(out_bin) % 4)
    v['byteOffset'] = len(out_bin); v['byteLength'] = len(dta); out_bin += dta
out_bin += b'\0' * (-len(out_bin) % 4)
g['buffers'][0]['byteLength'] = len(out_bin)
js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
open(dst, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(out_bin)) + struct.pack('<I', len(js)) + b'JSON' + js
                      + struct.pack('<I', len(out_bin)) + b'BIN\0' + out_bin)
