"""The mouth's corners held together on each vowel: the vertices round a corner move with the corner.

usage: corner_hold.py IN.vrm OUT.vrm PERSON_OUT_DIR      (after vowels.py: each vowel's preset binds its fix_<vowel> target)
  PERSON_OUT_DIR: the person's run folder (out/): mouthfit/seam_curve.npz (the seam rows), uvmesh.npz (the base mesh's places)
  HOLD_IN (1.5) / HOLD_OUT (3.5): mm from a corner (rest shape) within which a vertex takes the corner's move fully / not at all

Why: the open mouth's left corner showed a small pink hook pointing out over the cheek on every vowel. Rendering the
mesh itself showed what it was: the lips' inner rim 1-2 mm inside the corner (where the mouth's lining joins the lips) slid out
past the corner's skin and up to 1.0 mm in front of it, with the lining's first triangles; the vowel's keys move those few
vertices differently from the corner they sit next to. Closed, they are 0.5-0.7 mm behind the lips. Here each vowel's whole move
(its keys and its fix target) is evened round each corner: a vertex within HOLD_IN of the corner moves as the corner does, fading
to its own move at HOLD_OUT. So round the corners the vowel keeps the closed mouth's layout (nothing pokes out), and the closed
mouth is not changed. The difference goes into the vowel's fix_<vowel> target.
"""
import json, os, struct, sys

import numpy as np

src, dst, O = sys.argv[1:4]
R0 = float(os.environ.get('HOLD_IN', 1.5)) / 1000; R1 = float(os.environ.get('HOLD_OUT', 3.5)) / 1000
raw = open(src, 'rb').read()
jl = struct.unpack_from('<I', raw, 12)[0]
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
mesh = g['meshes'][g['nodes'][hn]['mesh']]; prim = mesh['primitives'][0]
names = mesh.get('extras', {}).get('targetNames') or []
P = acc(prim['attributes']['POSITION'])
co = np.load(f'{O}/uvmesh.npz')['co']; s = np.load(f'{O}/mouthfit/seam_curve.npz')
B2G = lambda c: np.stack([c[:, 0], c[:, 2], -c[:, 1]], 1)
U, L = B2G(co[s['rowU']]), B2G(co[s['rowL']])
ends = []
for fn in (np.argmin, np.argmax):   # each corner: the upper and the lower row's last vertices
    ends.append((np.argmin(np.linalg.norm(P - U[fn(U[:, 0])], axis=1)), np.argmin(np.linalg.norm(P - L[fn(L[:, 0])], axis=1))))
w = np.zeros(len(P)); which = np.zeros(len(P), int)
for k, (iu, il) in enumerate(ends):
    r = np.linalg.norm(P - (P[iu] + P[il]) / 2, axis=1)
    x = np.clip((R1 - r) / (R1 - R0), 0, 1); x = x * x * (3 - 2 * x)
    take = x > w; w[take] = x[take]; which[take] = k
if os.environ.get('HOLD_INNER', '1') == '1':   # only the mouth's lining and the vertices it shares a place with (the lips' inner rim)
    UV = np.frombuffer(bytes(views[g['accessors'][prim['attributes']['TEXCOORD_0']]['bufferView']]), '<f4', len(P) * 2).reshape(-1, 2) * 4096
    tri = np.frombuffer(bytes(views[g['accessors'][prim['indices']]['bufferView']]), {5125: '<u4', 5123: '<u2'}[g['accessors'][prim['indices']]['componentType']], g['accessors'][prim['indices']]['count']).reshape(-1, 3)
    U2, L2 = [], []
    lipT = np.zeros(len(tri), bool)
    # the lips' UV island: round the seam rows' texels (lip_inner_paint.py finds the same)
    from scipy.spatial import cKDTree
    # each row point's copy on the lips' own island: of its copies (UV seams), the one nearest the other row's copies
    tr = cKDTree(P)
    cu = [UV[tr.query_ball_point(x, 2e-5)] for x in U]; cl = [UV[tr.query_ball_point(x, 2e-5)] for x in L]
    cu = [c for c in cu if len(c)]; cl = [c for c in cl if len(c)]
    allL = np.vstack(cl); Uu = np.array([c[np.argmin(cKDTree(allL).query(c)[0])] for c in cu])
    Lu = np.array([c[np.argmin(cKDTree(Uu).query(c)[0])] for c in cl])
    rows_uv = np.vstack([Uu, Lu])
    lipT = cKDTree(rows_uv).query(UV[tri].mean(1))[0] < 120
    inner = np.zeros(len(P), bool); inner[tri[~lipT].ravel()] = True
    _, weld = np.unique(P.round(6), axis=0, return_inverse=True); weld = weld.ravel()
    inner = np.isin(weld, weld[inner])
    # the lips' vertices next to the held ones follow partly (fading over HOLD_SPREAD mm), or the rim kinks where the held part ends
    SPREAD = float(os.environ.get('HOLD_SPREAD', 0.8)) / 1000
    held = np.where(inner & (w > 0))[0]
    if SPREAD > 0 and len(held):
        dn, jn = cKDTree(P[held]).query(P)
        w = np.where(inner, w, w[held][jn] * np.exp(-(dn / SPREAD) ** 2))
    else:
        w = np.where(inner, w, 0.0)
presets = g['extensions']['VRMC_vrm']['expressions']['preset']
for v in ('aa', 'ih', 'ou', 'ee', 'oh'):
    if f'fix_{v}' not in names: continue
    fi = names.index(f'fix_{v}')
    D = np.zeros_like(P); fixw = None
    for b in presets[v]['morphTargetBinds']:
        if b['node'] != hn: continue
        D += b['weight'] * acc(prim['targets'][b['index']]['POSITION'])
        if b['index'] == fi: fixw = b['weight']
    if not fixw: continue
    Dc = np.array([(D[iu] + D[il]) / 2 for iu, il in ends])[which]
    change = w[:, None] * (Dc - D)
    F = acc(prim['targets'][fi]['POSITION'])
    put(prim['targets'][fi]['POSITION'], F + change / fixw)
    print(f'CORNER_HOLD {v}: {int((w > 0).sum())} vertices round the corners, most change {np.linalg.norm(change, axis=1).max() * 1000:.2f} mm')

out_bin = bytearray()
for v, dta in zip(g['bufferViews'], views):
    out_bin += b'\0' * (-len(out_bin) % 4)
    v['byteOffset'] = len(out_bin); v['byteLength'] = len(dta); out_bin += dta
out_bin += b'\0' * (-len(out_bin) % 4)
g['buffers'][0]['byteLength'] = len(out_bin)
js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
open(dst, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(out_bin)) + struct.pack('<I', len(js)) + b'JSON' + js
                      + struct.pack('<I', len(out_bin)) + b'BIN\0' + out_bin)
