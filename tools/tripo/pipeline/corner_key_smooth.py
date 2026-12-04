"""The mouth keys' moves evened round the mouth's corners, so an opened corner is a smooth curve.

usage: corner_key_smooth.py IN.vrm OUT.vrm PERSON_OUT_DIR      (in mouth(), before lip_subdivide.py)

Why: closed, the corners were smooth; on "a"
and "o" the lip's edge by each corner was a staircase of ~1 mm steps, though neither the rims (lip_rim_curve.py) nor the mouth's
dark inside (mouth_inside.py) changed it: the ARKit keys (MPFB's, carried onto this face) move neighbouring vertices there by
uneven amounts. Each mouth key's offsets are Laplacian-smoothed (CKS_ITER passes, half-way to the neighbours' mean) on the
welded mesh, weighted by the distance to the nearer corner (full within CKS_R0 mm, none past CKS_R1 mm). The smoothing is
linear, so every expression built from these keys is evened the same way; the rest shape (the closed mouth) is not touched.
"""
import json, os, re, struct, sys
import numpy as np
from scipy.spatial import cKDTree

src, dst, O = sys.argv[1:4]
E = lambda k, d: float(os.environ.get(k, d))
IT, R0, R1 = int(E('CKS_ITER', 12)), E('CKS_R0', 3) / 1000, E('CKS_R1', 7) / 1000
KEYS = re.compile(os.environ.get('CKS_KEYS', r'^(jaw|mouth)'))
raw = bytearray(open(src, 'rb').read())
jl = struct.unpack_from('<I', raw, 12)[0]; g = json.loads(raw[20:20 + jl]); B0 = 20 + jl + 8
head = next(n for n in g['nodes'] if n.get('name') == 'Human'); prim = g['meshes'][head['mesh']]['primitives'][0]
names = g['meshes'][head['mesh']].get('extras', {}).get('targetNames') or []


def view(i, n=3, dt='<f4'):
    a = g['accessors'][i]; v = g['bufferViews'][a['bufferView']]; o = B0 + v.get('byteOffset', 0) + a.get('byteOffset', 0)
    dt = {5126: '<f4', 5125: '<u4', 5123: '<u2'}[a['componentType']]; sz = np.dtype(dt).itemsize
    return a, o, np.frombuffer(bytes(raw[o:o + a['count'] * n * sz]), dt).reshape(-1, n) if n > 1 else np.frombuffer(bytes(raw[o:o + a['count'] * sz]), dt)


_, _, P = view(prim['attributes']['POSITION']); P = P.astype(float)
_, _, F = view(prim['indices'], 1); F = F.reshape(-1, 3)
co = np.load(f'{O}/uvmesh.npz')['co']; s = np.load(f'{O}/mouthfit/seam_curve.npz')
B2G = lambda c: np.stack([c[:, 0], c[:, 2], -c[:, 1]], 1)


def positions(path):
    r = open(path, 'rb').read(); n = struct.unpack_from('<I', r, 12)[0]; gg = json.loads(r[20:20 + n]); b0 = 20 + n + 8
    hh = next(x for x in gg['nodes'] if x.get('name') == 'Human'); pp = gg['meshes'][hh['mesh']]['primitives'][0]
    aa = gg['accessors'][pp['attributes']['POSITION']]; vv = gg['bufferViews'][aa['bufferView']]; o = b0 + vv.get('byteOffset', 0) + aa.get('byteOffset', 0)
    return np.frombuffer(r[o:o + aa['count'] * 12], '<f4').reshape(-1, 3).astype(float)


t0 = cKDTree(positions(f'{O}/face_raw.vrm'))
rows = np.vstack([P[t0.query(B2G(co[s[k]]))[1]] for k in ('rowU', 'rowL')])
corners = np.array([rows[np.argmin(rows[:, 0])], rows[np.argmax(rows[:, 0])]])
dc = np.min(np.linalg.norm(P[:, None, :] - corners[None], axis=2), 1)
wv = np.clip((R1 - dc) / (R1 - R0), 0, 1); wv = wv * wv * (3 - 2 * wv)
# welded neighbours (the UV seams split vertices)
_, wid = np.unique(np.round(P, 6), axis=0, return_inverse=True); nw = wid.max() + 1
pairs = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); pw = wid[pairs]; pw = pw[pw[:, 0] != pw[:, 1]]
pw = np.unique(np.sort(pw, 1), axis=0)
deg = np.bincount(pw.ravel(), minlength=nw).astype(float)
ww = np.zeros(nw); np.maximum.at(ww, wid, wv)
n = 0
for i, t in enumerate(prim.get('targets', [])):
    if i >= len(names) or not KEYS.search(names[i]) or 'POSITION' not in t: continue
    a, o, D = view(t['POSITION']); D = D.astype(float)
    Dw = np.zeros((nw, 3)); Dw[wid] = D
    for _ in range(IT):
        acc_ = np.zeros((nw, 3)); np.add.at(acc_, pw[:, 0], Dw[pw[:, 1]]); np.add.at(acc_, pw[:, 1], Dw[pw[:, 0]])
        mean = acc_ / np.maximum(deg, 1)[:, None]
        Dw += 0.5 * ww[:, None] * (mean - Dw)
    D = Dw[wid]
    raw[o:o + a['count'] * 12] = D.astype('<f4').tobytes(); a['min'] = D.min(0).tolist(); a['max'] = D.max(0).tolist(); n += 1
js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
raw = raw[:12] + struct.pack('<II', len(js), 0x4E4F534A) + js + raw[B0 - 8:]
struct.pack_into('<I', raw, 8, len(raw))
open(dst, 'wb').write(raw)
print('CORNER_KEY_SMOOTH %d mouth keys evened within %.0f-%.0f mm of the corners (%d vertices)' % (n, R0 * 1000, R1 * 1000, int((wv > 0).sum())))
