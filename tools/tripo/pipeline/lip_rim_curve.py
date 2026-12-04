"""The lips' inner rims made curves: after lip_subdivide.py each rim edge's new vertex sits at the edge's middle, so an opened lip
keeps the base mesh's polygon corners; here it goes onto the 4-point interpolating curve through the rim's neighbours, in the
rest shape and in every morph target (the old vertices stay, so the closed line moves by at most the curve's bulge).

usage: lip_rim_curve.py IN.vrm OUT.vrm PERSON_OUT_DIR      (right after lip_subdivide.py)

Why: near the corners the open lip's edge
read as a staircase of ~1 mm steps (the base mesh's rim edges). The rule (Dyn-Levin-Gregory, as subdivide_eyelids.py uses on the
eyelid rings): new = 9/16 (b + c) - 1/16 (a + d) for the edge b-c with a before it and d after it; at either end of a row (the
corner) the missing neighbour is the end itself mirrored (a = 2b - c).
"""
import json, struct, sys
import numpy as np
from scipy.spatial import cKDTree

src, dst, O = sys.argv[1:4]
raw = bytearray(open(src, 'rb').read())
jl = struct.unpack_from('<I', raw, 12)[0]; g = json.loads(raw[20:20 + jl]); B0 = 20 + jl + 8
head = next(n for n in g['nodes'] if n.get('name') == 'Human'); prim = g['meshes'][head['mesh']]['primitives'][0]


def view(i):
    a = g['accessors'][i]; v = g['bufferViews'][a['bufferView']]; o = B0 + v.get('byteOffset', 0) + a.get('byteOffset', 0)
    return a, o, np.frombuffer(bytes(raw[o:o + a['count'] * 12]), '<f4').reshape(-1, 3).astype(float).copy()


pa, po, P = view(prim['attributes']['POSITION'])
targets = [view(t['POSITION']) for t in prim.get('targets', []) if 'POSITION' in t]


def positions(path):
    r = open(path, 'rb').read(); n = struct.unpack_from('<I', r, 12)[0]; gg = json.loads(r[20:20 + n]); b0 = 20 + n + 8
    hh = next(x for x in gg['nodes'] if x.get('name') == 'Human'); pp = gg['meshes'][hh['mesh']]['primitives'][0]
    aa = gg['accessors'][pp['attributes']['POSITION']]; vv = gg['bufferViews'][aa['bufferView']]; o = b0 + vv.get('byteOffset', 0) + aa.get('byteOffset', 0)
    return np.frombuffer(r[o:o + aa['count'] * 12], '<f4').reshape(-1, 3).astype(float)


P0 = positions(f'{O}/face_raw.vrm'); t0 = cKDTree(P0)
co = np.load(f'{O}/uvmesh.npz')['co']; s = np.load(f'{O}/mouthfit/seam_curve.npz')
B2G = lambda c: np.stack([c[:, 0], c[:, 2], -c[:, 1]], 1)
tree = cKDTree(P); done = 0
for name in ('rowU', 'rowL'):
    idx = np.unique(t0.query(B2G(co[s[name]]))[1])              # the row's vertices (old numbers, kept by lip_subdivide.py)
    idx = idx[np.argsort(P[idx, 0])]
    chain = P[idx]
    for k in range(len(idx) - 1):
        b, c = idx[k], idx[k + 1]
        mid = (P[b] + P[c]) / 2
        cand = tree.query_ball_point(mid, 2e-6)                  # the new vertex (and its UV-seam copies) at the edge's middle
        cand = [i for i in cand if i not in (b, c)]
        if not cand: continue
        a_ = idx[k - 1] if k > 0 else None; d_ = idx[k + 2] if k + 2 < len(idx) else None
        def curve(X):
            A = X[a_] if a_ is not None else 2 * X[b] - X[c]
            D = X[d_] if d_ is not None else 2 * X[c] - X[b]
            return 9 / 16 * (X[b] + X[c]) - 1 / 16 * (A + D)
        newP = curve(P)
        for i in cand: P[i] = newP
        for ta, to, T in targets:
            # the target's offset: the curve through the moved row minus the new rest place
            moved = {j: P[j] + T[j] for j in (b, c) + tuple(x for x in (a_, d_) if x is not None)}
            A = moved[a_] if a_ is not None else 2 * moved[b] - moved[c]
            D = moved[d_] if d_ is not None else 2 * moved[c] - moved[b]
            q = 9 / 16 * (moved[b] + moved[c]) - 1 / 16 * (A + D)
            for i in cand: T[i] = q - newP
        done += 1
raw[po:po + pa['count'] * 12] = P.astype('<f4').tobytes(); pa['min'] = P.min(0).tolist(); pa['max'] = P.max(0).tolist()
for ta, to, T in targets:
    raw[to:to + ta['count'] * 12] = T.astype('<f4').tobytes(); ta['min'] = T.min(0).tolist(); ta['max'] = T.max(0).tolist()
js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
raw = raw[:12] + struct.pack('<II', len(js), 0x4E4F534A) + js + raw[B0 - 8:]
struct.pack_into('<I', raw, 8, len(raw))
open(dst, 'wb').write(raw)
print('LIP_RIM_CURVE %d rim edges given curve middles' % done)
