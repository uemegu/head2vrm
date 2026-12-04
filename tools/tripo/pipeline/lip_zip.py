"""The closed lips' seam closed where the upper lip's edge stands above the lower one's.
Where the upper row is above the lower row (seen from the front), both rows go to their middle height and depth, the skin round
them following within ZIP_R mm (smooth falloff). Where the upper lip already tucks behind the lower one nothing moves.
The base shape only: the morph targets are offsets and move from the closed lips as before.
usage: lip_zip.py IN.vrm OUT.vrm PERSON_OUT_DIR   (out/: uvmesh.npz, mouthfit/seam_curve.npz)"""
import json, os, struct, sys
import numpy as np
from scipy.spatial import cKDTree

src, dst, O = sys.argv[1:4]
R = float(os.environ.get('ZIP_R', 1.5)) / 1000
raw = bytearray(open(src, 'rb').read())
jl = struct.unpack_from('<I', raw, 12)[0]
g = json.loads(raw[20:20 + jl]); B0 = 20 + jl + 8
head = next(n for n in g['nodes'] if n.get('name') == 'Human')
p = g['meshes'][head['mesh']]['primitives'][0]
a = g['accessors'][p['attributes']['POSITION']]; v = g['bufferViews'][a['bufferView']]
off = B0 + v.get('byteOffset', 0) + a.get('byteOffset', 0)
P = np.frombuffer(bytes(raw[off:off + a['count'] * 12]), '<f4').reshape(-1, 3).copy()
co = np.load(f'{O}/uvmesh.npz')['co']; s = np.load(f'{O}/mouthfit/seam_curve.npz')
B2G = lambda c: np.stack([c[:, 0], c[:, 2], -c[:, 1]], 1)
# the rows as vertex numbers of this mesh, found by place in the VRM as exported (out/face_raw.vrm: the same vertices in the same
# order until lip_subdivide.py), then read where they are now (mirror_mouth.py has moved the one side)
def positions(path):
    r = open(path, 'rb').read(); n = struct.unpack_from('<I', r, 12)[0]; gg = json.loads(r[20:20 + n]); b0 = 20 + n + 8
    hh = next(x for x in gg['nodes'] if x.get('name') == 'Human'); pp = gg['meshes'][hh['mesh']]['primitives'][0]
    aa = gg['accessors'][pp['attributes']['POSITION']]; vv = gg['bufferViews'][aa['bufferView']]; o = b0 + vv.get('byteOffset', 0) + aa.get('byteOffset', 0)
    return np.frombuffer(r[o:o + aa['count'] * 12], '<f4').reshape(-1, 3)
P0 = positions(f'{O}/face_raw.vrm')
if len(P0) != len(P):   # another mesh (the body's VRM) or after lip_subdivide.py: left as it is
    print('LIP_ZIP skipped: not the face VRM as exported'); open(dst, 'wb').write(raw); sys.exit(0)
t0 = cKDTree(P0)
def row(name):
    i = t0.query(B2G(co[s[name]]))[1]; q = P[i]; return q[np.argsort(q[:, 0])]
U, L = row('rowU'), row('rowL')
# the target at each row point: the other row at the same x (interpolated)
interp = lambda Q, x: np.stack([np.interp(x, Q[:, 0], Q[:, k]) for k in (1, 2)], 1)
Lu = interp(L, U[:, 0]); Ul = interp(U, L[:, 0])
handles, moves = [], []
for row, other, sgn in ((U, Lu, 1), (L, Ul, -1)):
    dy = (row[:, 1] - other[:, 0]) * sgn               # > 0: the upper row above the lower one there (a slit)
    for k in np.flatnonzero(dy > 0.00005):
        mid_y, mid_z = (row[k, 1] + other[k, 0]) / 2, (row[k, 2] + other[k, 1]) / 2
        handles.append(row[k]); moves.append([0, mid_y - row[k, 1], mid_z - row[k, 2]])
handles, moves = np.array(handles), np.array(moves)
if len(handles):
    # each vertex moves by the nearest handle's move, falling off smoothly to nothing at R
    d, j = cKDTree(handles).query(P)
    w = np.clip(1 - d / R, 0, 1); w = w * w * (3 - 2 * w)
    P += moves[j] * w[:, None]
    raw[off:off + a['count'] * 12] = P.astype('<f4').tobytes()
    a['min'] = P.min(0).tolist(); a['max'] = P.max(0).tolist()
    js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
    raw = raw[:12] + struct.pack('<II', len(js), 0x4E4F534A) + js + raw[B0 - 8:]
    struct.pack_into('<I', raw, 8, len(raw))
print('LIP_ZIP %d seam points closed, moved at most %.2f mm, %d vertices touched' % (len(handles), np.linalg.norm(moves, axis=1).max() * 1000 if len(handles) else 0, int((w > 0).sum()) if len(handles) else 0))
open(dst, 'wb').write(raw)
