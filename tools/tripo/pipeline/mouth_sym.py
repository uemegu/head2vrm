"""Each vowel's move made the same on both sides of the face (the closed mouth, a little uneven as the face is, kept as it is).

usage: mouth_sym.py IN.vrm OUT.vrm      (after vowels.py; into each vowel's fix_<vowel> target)
  SYM_R (35): mm round the mouth where the moves are evened, fading out over SYM_FADE (15) mm

Why: the open mouth's dark opening leaned 0.9-1.9 degrees (the
picture's right side higher) on every vowel, the reference photos' 0.5 or less, while the closed mouth is level (0.2). The
face is not quite the same on both sides (the input's), so the same keys open it unevenly. Here each vertex's vowel move is
averaged with its mirror's (up-down and front-back as they are, across mirrored), the mirror being the face's vertices nearest
the mirrored place (three, by inverse distance).
"""
import json, os, struct, sys

import numpy as np
from scipy.spatial import cKDTree

src, dst = sys.argv[1:3]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from mouth_y import mouth_y
YM = mouth_y(sys.argv[3] if len(sys.argv) > 3 else None)   # the mouth's height (mouth_y.py)
R = float(os.environ.get('SYM_R', 35)) / 1000; FADE = float(os.environ.get('SYM_FADE', 15)) / 1000
raw = open(src, 'rb').read(); jl = struct.unpack_from('<I', raw, 12)[0]
g = json.loads(raw[20:20 + jl]); binary = raw[20 + jl + 8:]
views = [bytearray(binary[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]) for v in g['bufferViews']]


def acc(i):
    a = g['accessors'][i]
    return np.frombuffer(bytes(views[a['bufferView']]), '<f4', a['count'] * 3, a.get('byteOffset', 0)).reshape(-1, 3).astype(float)


def put(i, X):
    a = g['accessors'][i]; data = X.astype('<f4').tobytes()
    views[a['bufferView']][a.get('byteOffset', 0):a.get('byteOffset', 0) + len(data)] = data
    a['min'] = X.min(0).tolist(); a['max'] = X.max(0).tolist()


hn = next(i for i, n in enumerate(g['nodes']) if n.get('name') == 'Human')
mesh = g['meshes'][g['nodes'][hn]['mesh']]; prim = mesh['primitives'][0]; names = mesh.get('extras', {}).get('targetNames') or []
P = acc(prim['attributes']['POSITION'])
zf = P[(np.abs(P[:, 0]) < 0.01) & (np.abs(P[:, 1] - YM) < 0.01), 2].max()
centre = np.array([0.0, YM, zf - 0.01])
r = np.linalg.norm(P - centre, axis=1)
x = np.clip((R + FADE - r) / FADE, 0, 1); w = x * x * (3 - 2 * x)
presets = g['extensions']['VRMC_vrm']['expressions']['preset']
SHAPE = os.environ.get('SYM_SHAPE', '1') == '1'
# the lips and just round them (an ellipse 30 x 14 mm, fading to 45 x 21)
e = np.sqrt((P[:, 0] / 0.030) ** 2 + ((P[:, 1] - YM) / 0.014) ** 2) * (P[:, 2] > zf - 0.03)
xs_ = np.clip((1.5 - e) / 0.5, 0, 1); ws = np.where(P[:, 2] > zf - 0.03, xs_ * xs_ * (3 - 2 * xs_), 0)


def total(v):
    D = np.zeros_like(P); fw = 0; fi = names.index(f'fix_{v}') if f'fix_{v}' in names else -1
    for b in presets[v]['morphTargetBinds']:
        if b['node'] != hn: continue
        D += b['weight'] * acc(prim['targets'][b['index']]['POSITION'])
        if b['index'] == fi: fw = b['weight']
    return D, fi, fw


# the mirror is looked for among vertices that go the same way on "a" (with the jaw or not): where the lips meet, the upper
# lip's mirror would otherwise often be the lower lip's vertex, half a millimetre away
Da = total('aa')[0]; jaw = Da[:, 1] < 0.5 * Da[:, 1].min()
M = P * [-1, 1, 1]; j = np.zeros((len(P), 3), int); d = np.zeros((len(P), 3))
for grp in (jaw, ~jaw):
    idx = np.where(grp)[0]
    dd, jj = cKDTree(P[idx]).query(M[grp], k=3); d[grp] = dd; j[grp] = idx[jj]
iw = 1 / np.maximum(d, 1e-6); iw /= iw.sum(1, keepdims=True)
for v in ('aa', 'ih', 'ou', 'ee', 'oh'):
    if f'fix_{v}' not in names: continue
    fi = names.index(f'fix_{v}')
    D, fi, fw = total(v)
    if not fw: continue
    if SHAPE:   # the vowel's shape (rest + move) made the same on both sides round the lips: the lips' own unevenness (the upper
        # lip thicker on the picture's left) leaned the opening even with even moves
        X = P + D; Xm = (X[j] * iw[..., None]).sum(1) * [-1, 1, 1]
        change = ws[:, None] * ((X + Xm) / 2 - X)
    else:
        Dm = (D[j] * iw[..., None]).sum(1) * [-1, 1, 1]          # the mirror's move, mirrored
        change = w[:, None] * ((D + Dm) / 2 - D)
    put(prim['targets'][fi]['POSITION'], acc(prim['targets'][fi]['POSITION']) + change / fw)
    print(f'MOUTH_SYM {v}: most change {np.linalg.norm(change, axis=1).max() * 1000:.2f} mm, mean {np.linalg.norm(change[w > 0.5], axis=1).mean() * 1000:.2f} mm')

out_bin = bytearray()
for v, dta in zip(g['bufferViews'], views):
    out_bin += b'\0' * (-len(out_bin) % 4)
    v['byteOffset'] = len(out_bin); v['byteLength'] = len(dta); out_bin += dta
out_bin += b'\0' * (-len(out_bin) % 4)
g['buffers'][0]['byteLength'] = len(out_bin)
js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
open(dst, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(out_bin)) + struct.pack('<I', len(js)) + b'JSON' + js
                      + struct.pack('<I', len(out_bin)) + b'BIN\0' + out_bin)
