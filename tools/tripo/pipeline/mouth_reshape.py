"""The closed mouth reshaped toward the portrait's: in the front plane, each
vertex's height over the seam is scaled by SU above it (the upper lip) and SL below it (the lower lip), up to the lip's own
thickness (TU / TL mm) and fading back to no change over FADE mm beyond; and the mouth's corners lowered by CD mm (most at the
corner, falling off as (|x| / half width)^2 toward the middle, and over CR mm round the corner). Base shape only: the morph
targets are offsets and move from the new closed mouth. Before lip_subdivide.py (the seam rows are found by the exported
VRM's vertex numbers, as lip_zip.py does).
usage: mouth_reshape.py IN.vrm OUT.vrm PERSON_OUT_DIR"""
import json, os, struct, sys
import numpy as np
from scipy.spatial import cKDTree

src, dst, O = sys.argv[1:4]
E = lambda k, d: float(os.environ.get(k, d))
SU, SL, TU, TL, FADE, CD, CR = E('SU', 1), E('SL', 1), E('TU', 8) / 1000, E('TL', 11) / 1000, E('FADE', 6) / 1000, E('CD', 0) / 1000, E('CR', 9) / 1000
# SX: the mouth wider: x scaled by SX about the middle up to the corners, the
# corners' push carried on past them and fading out over SXR mm; up and down, full within SXH mm of the seam, none at 2 SXH
SX, SXR, SXH = E('SX', 1), E('SXR', 10) / 1000, E('SXH', 12) / 1000
raw = bytearray(open(src, 'rb').read())
jl = struct.unpack_from('<I', raw, 12)[0]; g = json.loads(raw[20:20 + jl]); B0 = 20 + jl + 8
head = next(n for n in g['nodes'] if n.get('name') == 'Human'); p = g['meshes'][head['mesh']]['primitives'][0]
a = g['accessors'][p['attributes']['POSITION']]; v = g['bufferViews'][a['bufferView']]
off = B0 + v.get('byteOffset', 0) + a.get('byteOffset', 0)
P = np.frombuffer(bytes(raw[off:off + a['count'] * 12]), '<f4').reshape(-1, 3).copy()
def positions(path):
    r = open(path, 'rb').read(); n = struct.unpack_from('<I', r, 12)[0]; gg = json.loads(r[20:20 + n]); b0 = 20 + n + 8
    hh = next(x for x in gg['nodes'] if x.get('name') == 'Human'); pp = gg['meshes'][hh['mesh']]['primitives'][0]
    aa = gg['accessors'][pp['attributes']['POSITION']]; vv = gg['bufferViews'][aa['bufferView']]; o = b0 + vv.get('byteOffset', 0) + aa.get('byteOffset', 0)
    return np.frombuffer(r[o:o + aa['count'] * 12], '<f4').reshape(-1, 3)
P0 = positions(f'{O}/face_raw.vrm')
if len(P0) != len(P):
    print('MOUTH_RESHAPE skipped: not the face VRM as exported'); open(dst, 'wb').write(raw); sys.exit(0)
co = np.load(f'{O}/uvmesh.npz')['co']; s = np.load(f'{O}/mouthfit/seam_curve.npz')
B2G = lambda c: np.stack([c[:, 0], c[:, 2], -c[:, 1]], 1)
t0 = cKDTree(P0)
rows = np.vstack([P[t0.query(B2G(co[s[k]]))[1]] for k in ('rowU', 'rowL')])
rows = rows[np.argsort(rows[:, 0])]
hw = np.abs(rows[:, 0]).max(); zf = rows[:, 2].max()
seam_y = lambda x: np.interp(x, rows[:, 0], rows[:, 1])
x, y, z = P[:, 0], P[:, 1], P[:, 2]
d = y - seam_y(np.clip(x, rows[0, 0], rows[-1, 0]))
# only the face round the mouth: in front, within the mouth's width (+ CR) and 25 mm of the seam
near = (z > zf - 0.025) & (np.abs(x) < hw + CR + 0.004) & (np.abs(d) < 0.025)
lat = np.clip(1 - (np.abs(x) - hw) / (CR + 0.004), 0, 1); lat = lat * lat * (3 - 2 * lat)   # fades out past the corners
dy = np.zeros(len(P))
fade = lambda u: np.clip(1 - u / FADE, 0, 1)
up, lo = near & (d > 0), near & (d < 0)
dy[up] = (SU - 1) * np.minimum(d[up], TU) * np.where(d[up] <= TU, 1, fade(d[up] - TU)) * lat[up]
# the lower lip thinner toward the corners: the portrait's lower lip
# falls to 0.41 of its middle at 0.7 of the half width and to nothing by 0.85; this one stayed full to the corners (a square end).
# LOW_TAPER: "r:k,r:k,..." the lower lip's scale at fractions of the half width (1 inside the first)
LT = os.environ.get('LOW_TAPER', '')
if LT:
    rk = np.array([[float(v) for v in t.split(':')] for t in LT.split(',')])
    kk = np.interp(np.abs(x) / hw, rk[:, 0], rk[:, 1], left=rk[0, 1], right=rk[-1, 1])
else:
    kk = np.ones(len(P))
SLk = SL * kk
TLx = np.maximum(TL * np.sqrt(np.clip(1 - (x / hw) ** 2, 0, 1)), 0.002) if LT else np.full(len(P), TL)   # the lower lip thins to the corners
dy[lo] = (SLk[lo] - 1) * np.maximum(d[lo], -TLx[lo]) * np.where(-d[lo] <= TLx[lo], 1, fade(-d[lo] - TLx[lo])) * lat[lo]
if CD:
    r = np.clip(np.abs(x) / hw, 0, 1.6)
    # past the corner it keeps growing (the corner's crease curled up and out: lowering it evenly kept the curl), then fades out over CR
    k = r ** 2 * np.clip(1 - (np.abs(x) - hw - 0.5 * CR) / (0.5 * CR), 0, 1) * np.clip(1 - np.abs(d) / 0.02, 0, 1)
    dy[near] -= CD * k[near]
P[:, 1] += dy
# the corners' small bulge evened: the skin within CSM mm of each corner, not the seam rows, Laplacian-smoothed CSI times (base only; the morphs move it as before)
CSM, CSI = E('CSM', 0) / 1000, int(E('CSI', 6))
if CSM > 0:
    tri = np.frombuffer(bytes(raw[B0 + g['bufferViews'][g['accessors'][p['indices']]['bufferView']].get('byteOffset', 0) + g['accessors'][p['indices']].get('byteOffset', 0):][:g['accessors'][p['indices']]['count'] * (4 if g['accessors'][p['indices']]['componentType'] == 5125 else 2)]),
                        '<u4' if g['accessors'][p['indices']]['componentType'] == 5125 else '<u2').reshape(-1, 3)
    corners = np.array([rows[0], rows[-1]])
    dc = np.min(np.linalg.norm(P[:, None, :] - corners[None], axis=2), 1)
    seam_ids = set(t0.query(rows)[1].tolist())
    # welded neighbours (UV seams split vertices)
    _, wid = np.unique(np.round(P, 6), axis=0, return_inverse=True)
    nb = [set() for _ in range(wid.max() + 1)]
    for a_, b_, c_ in wid[tri]:
        nb[a_].update((b_, c_)); nb[b_].update((a_, c_)); nb[c_].update((a_, b_))
    W_ = np.zeros((wid.max() + 1, 3)); np.add.at(W_, wid, 0); W_[wid] = P
    wsel = np.zeros(len(W_), bool); wsel[wid[dc < CSM]] = True
    for i in seam_ids: wsel[wid[i]] = False
    wt = np.clip(1 - np.min(np.linalg.norm(W_[:, None, :] - corners[None], axis=2), 1) / CSM, 0, 1)
    for _ in range(CSI):
        avg = np.array([W_[list(nb[i])].mean(0) if nb[i] else W_[i] for i in range(len(W_))])
        W_[wsel] += 0.5 * wt[wsel, None] * (avg[wsel] - W_[wsel])
    P[:] = W_[wid]
    print('MOUTH_RESHAPE corners evened: %d vertices within %.1f mm' % (int(wsel.sum()), CSM * 1000))
dx = np.zeros(len(P))
if SX != 1:
    ax = np.abs(x); push = (SX - 1) * np.minimum(ax, hw)
    past = np.clip(1 - (ax - hw) / SXR, 0, 1); past = past * past * (3 - 2 * past)
    vert = np.clip(2 - np.abs(d) / SXH, 0, 1); vert = vert * vert * (3 - 2 * vert)
    m = (z > zf - 0.03) & (ax < hw + SXR) & (np.abs(d) < 2 * SXH)
    dx[m] = (np.sign(x) * push * np.where(ax <= hw, 1, past) * vert)[m]
    P[:, 0] += dx
    # only the closed mouth wider: where a morph target moves a vertex (by SXT mm or more) it takes the push back, so the open
    # mouths stay as they were (widened, "aa" showed the dark of the mouth past the teeth at each corner and "oh" lost its round)
    SXT = E('SXT', 1.5) / 1000; SXS = E('SXS', 5) / 1000
    mv = np.abs(dx) > 1e-7                                  # the vertices the widening moved
    iv = np.flatnonzero(mv); tr_ = cKDTree(P - np.c_[dx, np.zeros((len(P), 2))])   # neighbours in the old (unwidened) shape
    K = 256; dd, nb_idx = tr_.query((P - np.c_[dx, np.zeros((len(P), 2))])[iv], k=K)
    Gw = np.exp(-0.5 * (dd / SXS) ** 2) * (dd < 2.5 * SXS); Gs = Gw.sum(1)
    for t in p.get('targets', []):
        ta = g['accessors'][t['POSITION']]; tv = g['bufferViews'][ta['bufferView']]
        to = B0 + tv.get('byteOffset', 0) + ta.get('byteOffset', 0)
        D = np.frombuffer(bytes(raw[to:to + ta['count'] * 12]), '<f4').reshape(-1, 3).copy()
        w = np.clip(np.linalg.norm(D, axis=1) / SXT, 0, 1)
        if not (w[mv] * np.abs(dx[mv]) > 1e-6).any(): continue
        # evened over SXS mm round each vertex: per vertex, the corner went back while the skin just past it (where the corner's
        # shading is painted) stayed out, and opened, the shading was left on the cheek
        ws = np.zeros(len(P)); ws[mv] = (Gw * w[nb_idx]).sum(1) / Gs
        w = ws
        D[:, 0] -= w * dx
        raw[to:to + ta['count'] * 12] = D.astype('<f4').tobytes(); ta['min'] = D.min(0).tolist(); ta['max'] = D.max(0).tolist()
# the skin between the upper lip and the nose held back on the pursing keys: on "oh" it rose 1.5 mm into the
# nostrils' underside (the reference face's goes down 0.4 mm), and the key light dropped the nose wing's shadow on it as a dark
# dot. PH (0 = off): the keys' offsets kept at 1 up to PH0 mm over the seam and PHK at PH1 mm, for |x| under PHX mm.
PH = E('PH', 0)
if PH:
    PH0, PH1, PHK, PHX = E('PH0', 6) / 1000, E('PH1', 14) / 1000, E('PHK', 0.25), E('PHX', 9) / 1000
    names = g['meshes'][head['mesh']].get('extras', {}).get('targetNames', [])
    t_ = np.clip((d - PH0) / (PH1 - PH0), 0, 1); t_ = t_ * t_ * (3 - 2 * t_)
    lat_ = np.clip(1 - (np.abs(x) - PHX) / 0.004, 0, 1)
    keep = 1 - (1 - PHK) * t_ * lat_ * (d > 0) * (z > zf - 0.02) * (d < PH1 + 0.006)
    for i, t in enumerate(p.get('targets', [])):
        if i >= len(names) or names[i] not in ('mouthFunnel', 'mouthPucker'): continue
        ta = g['accessors'][t['POSITION']]; tv = g['bufferViews'][ta['bufferView']]
        to = B0 + tv.get('byteOffset', 0) + ta.get('byteOffset', 0)
        D = np.frombuffer(bytes(raw[to:to + ta['count'] * 12]), '<f4').reshape(-1, 3).copy() * keep[:, None]
        raw[to:to + ta['count'] * 12] = D.astype('<f4').tobytes(); ta['min'] = D.min(0).tolist(); ta['max'] = D.max(0).tolist()
    print('MOUTH_RESHAPE the skin over the upper lip held back on mouthFunnel/mouthPucker: %d vertices' % int((keep < 0.99).sum()))
raw[off:off + a['count'] * 12] = P.astype('<f4').tobytes()
a['min'] = P.min(0).tolist(); a['max'] = P.max(0).tolist()
js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
raw = raw[:12] + struct.pack('<II', len(js), 0x4E4F534A) + js + raw[B0 - 8:]
struct.pack_into('<I', raw, 8, len(raw))
open(dst, 'wb').write(raw)
print('MOUTH_RESHAPE upper x%.2f lower x%.2f wider x%.2f corners down %.1f mm; %d vertices moved, at most %.2f mm' % (SU, SL, SX, CD * 1000, int((np.hypot(dx, dy) > 1e-5).sum()), np.hypot(dx, dy).max() * 1000))
