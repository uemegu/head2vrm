"""The lips' inner rims evened near the corners in the rest shape, so every open mouth shows a smooth lip line there.

usage: lip_rim_rest.py IN.vrm OUT.vrm PERSON_OUT_DIR      (in mouth(), after mouth_reshape.py, before lip_subdivide.py)

Why: the seam rows (mouth_arap.py
fitted them to the portrait's line seen from the front) zigzag front to back by about 1 mm and up and down by 0.4 mm from point
to point. Closed, the lips touch and it doesn't show; opened, the rim is the lip's outline. lip_rim_smooth.py evens the rims into
the vowels' corrective targets, which only people with fitted vowels have; this one evens the rest shape itself, and only toward
the corners (from RRC_IN to RRC_FULL of the half width; the middle, where the closed line is seen, is left), so the ARKit keys
and every expression built on them open onto smooth rims.
How: each row (upper, lower) is averaged with its mirror (left = right), then smoothed along the row (a Gaussian of RRC_SIGMA
points) in up-down and front-back; the corners themselves stay and the change fades in from them over RRC_END mm. Each row
point's move spreads to the vertices of its own lip within RRC_REACH mm (the upper lip's for the upper row: the vertices that do
not follow the jaw on jawOpen).
"""
import json, os, struct, sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

src, dst, O = sys.argv[1:4]
E = lambda k, d: float(os.environ.get(k, d))
SIGMA, REACH, END, CIN, CFULL = E('RRC_SIGMA', 2.0), E('RRC_REACH', 2.0) / 1000, E('RRC_END', 1.5) / 1000, E('RRC_IN', 0.35), E('RRC_FULL', 0.6)
raw = bytearray(open(src, 'rb').read())
jl = struct.unpack_from('<I', raw, 12)[0]; g = json.loads(raw[20:20 + jl]); B0 = 20 + jl + 8
head = next(n for n in g['nodes'] if n.get('name') == 'Human'); prim = g['meshes'][head['mesh']]['primitives'][0]
names = g['meshes'][head['mesh']].get('extras', {}).get('targetNames') or []


def acc_off(i):
    a = g['accessors'][i]; v = g['bufferViews'][a['bufferView']]
    return a, B0 + v.get('byteOffset', 0) + a.get('byteOffset', 0)


a, off = acc_off(prim['attributes']['POSITION'])
P = np.frombuffer(bytes(raw[off:off + a['count'] * 12]), '<f4').reshape(-1, 3).astype(float).copy()
ja, jo = acc_off(prim['targets'][names.index('jawOpen')]['POSITION'])
J = np.frombuffer(bytes(raw[jo:jo + ja['count'] * 12]), '<f4').reshape(-1, 3)
jaw = J[:, 1] < 0.5 * J[:, 1].min()                                # the vertices that go down with the jaw: the lower lip's side

co = np.load(f'{O}/uvmesh.npz')['co']; s = np.load(f'{O}/mouthfit/seam_curve.npz')
B2G = lambda c: np.stack([c[:, 0], c[:, 2], -c[:, 1]], 1)
# the rows as they are now (mouth_reshape.py moved them): the face_raw.vrm vertex numbers of the base mesh's row places
def positions(path):
    r = open(path, 'rb').read(); n = struct.unpack_from('<I', r, 12)[0]; gg = json.loads(r[20:20 + n]); b0 = 20 + n + 8
    hh = next(x for x in gg['nodes'] if x.get('name') == 'Human'); pp = gg['meshes'][hh['mesh']]['primitives'][0]
    aa = gg['accessors'][pp['attributes']['POSITION']]; vv = gg['bufferViews'][aa['bufferView']]; o = b0 + vv.get('byteOffset', 0) + aa.get('byteOffset', 0)
    return np.frombuffer(r[o:o + aa['count'] * 12], '<f4').reshape(-1, 3).astype(float)
P0 = positions(f'{O}/face_raw.vrm'); t0 = cKDTree(P0)
move = np.zeros_like(P); wsum = np.zeros(len(P)); tree = cKDTree(P); report = []
for name in ('rowU', 'rowL'):
    idx0 = t0.query(B2G(co[s[name]]))[1]
    q = P[idx0]; order = np.argsort(q[:, 0]); q = q[order]; ids = [np.flatnonzero(np.linalg.norm(P - p, axis=1) < 2e-5) for p in q]
    rx = q[:, 0]; hw = np.abs(rx).max()
    qm = np.stack([-np.interp(-rx, rx, q[:, 0]), np.interp(-rx, rx, q[:, 1]), np.interp(-rx, rx, q[:, 2])], 1)
    tgt = (q + qm) / 2
    tgt[:, 1:] = gaussian_filter1d(tgt[:, 1:], SIGMA, axis=0, mode='nearest')
    de = np.minimum(rx - rx[0], rx[-1] - rx); fe = np.clip(de / END, 0, 1); fe = fe * fe * (3 - 2 * fe)
    r_ = np.abs(rx) / hw; fc = np.clip((r_ - CIN) / (CFULL - CIN), 0, 1); fc = fc * fc * (3 - 2 * fc)
    d = (tgt - q) * (fe * fc)[:, None]; d[:, 0] = 0                 # across the mouth: as it is
    report.append('%s %d points, moved at most %.2f mm' % (name, len(q), np.abs(d).max() * 1000))
    own = ~jaw if name == 'rowU' else jaw
    for p, dp, ii in zip(q, d, ids):
        if not np.any(dp): continue
        nb = np.array(tree.query_ball_point(p, REACH), int); nb = nb[own[nb]] if len(nb) else nb
        nb = np.union1d(nb, ii)                                     # the row point's own copies always
        w = np.exp(-(np.linalg.norm(P[nb] - p, axis=1) / (REACH / 2)) ** 2)
        move[nb] += w[:, None] * dp; wsum[nb] += w
sel = wsum > 0
P[sel] += move[sel] / np.maximum(wsum[sel], 1)[:, None] * np.minimum(wsum[sel], 1)[:, None]
raw[off:off + a['count'] * 12] = P.astype('<f4').tobytes(); a['min'] = P.min(0).tolist(); a['max'] = P.max(0).tolist()
js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
raw = raw[:12] + struct.pack('<II', len(js), 0x4E4F534A) + js + raw[B0 - 8:]
struct.pack_into('<I', raw, 8, len(raw))
open(dst, 'wb').write(raw)
print('LIP_RIM_REST ' + '; '.join(report) + '; %d vertices moved' % int(sel.sum()))
