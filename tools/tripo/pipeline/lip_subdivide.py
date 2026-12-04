"""The lips' triangles split in four, so a stretched lip has a smooth outline instead of straight runs between vertices.

usage: lip_subdivide.py IN.vrm OUT.vrm [PERSON_OUT_DIR]      (run last: every morph target, the vowels' corrective shapes too,
gets the same rule). With PERSON_OUT_DIR the mouth's height is this person's seam
  LIP_CURVE=1: each new vertex goes onto the 4-point curve through its edge's two ends and the next vertex past each end (the
  neighbour most nearly straight on, within 37 degrees: wider took diagonals and the upper edge came out jagged), 9/16 (a + b) - 1/16 (a' + b'), in the rest shape and every target;
  where there is none (a fold, a pole) the rule above stays. The edge of the open mouth is not the seam rows but a fold
  further in, whose new vertices stayed on the old straight edges. Neighbours are taken on a mesh
  joined by place AND facing: the zipped lips' vertices share places, and a curve run onto the other lip followed its jaw

Why: with the mouth open on "u" and "o" the lower lip's edge showed as a polygon: the base mesh has few vertices
round the lips, and what reads as smooth when closed shows its corners once stretched.
- Which: the head's triangles round the mouth (lips, their inner sides, the skin just round them). Each is split into four at its
  edges' new vertices; a triangle outside sharing one or two split edges is split into two or three, so there are no cracks.
- Where a new vertex goes: Loop subdivision's edge rule, 3/8 of each end and 1/8 of each opposite vertex (on the welded mesh, so
  UV seams don't matter), where the edge's two triangles lie nearly flat; at a fold (the lips' rims) the edge's middle; the old vertices stay where they are. The morph targets' moves take the edge's middle (the Loop rule
  pulled rim vertices towards the other lip when the mouth opened); the normals the Loop rule, normalised. UVs: the edge's middle (a curved rule would make the texture swim). Joints and weights:
  the ends' weights averaged when they share their joints, else the first end's.
- The new vertices go at the end of the primitive: the old ones keep their numbers (the MHR correctives look vertices up by place).
"""
import json, struct, sys
from collections import defaultdict

import numpy as np

src, dst = sys.argv[1:3]
LINEAR = __import__('os').environ.get('LINEAR', '1') == '1'   # new rest places at the edges' middles: the closed mouth's shape unchanged
FLAT_COS = float(__import__('os').environ.get('FLAT_COS', 0.8))   # the Loop rule only where an edge's two triangles are this flat
raw = open(src, 'rb').read()
jl = struct.unpack_from('<I', raw, 12)[0]
g = json.loads(raw[20:20 + jl]); binary = bytearray(raw[20 + jl + 8:])
views = [bytearray(binary[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]) for v in g['bufferViews']]
DT = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


def acc(i):
    a = g['accessors'][i]; v = g['bufferViews'][a['bufferView']]
    n = NC[a['type']]; dt = np.dtype(DT[a['componentType']]).newbyteorder('<')
    stride = v.get('byteStride')
    assert not stride or stride == dt.itemsize * n, 'interleaved buffers are not handled'
    x = np.frombuffer(bytes(views[a['bufferView']]), dt, a['count'] * n, a.get('byteOffset', 0))
    return x.reshape(-1, n) if n > 1 else x


def add(arr, like, target=False):
    """Accessor `like` (each accessor has its own buffer view in these files) now holding arr: its view's bytes are replaced."""
    a0 = g['accessors'][like]
    arr = np.ascontiguousarray(arr.astype(np.dtype(DT[a0['componentType']]).newbyteorder('<')))
    assert a0.get('byteOffset', 0) == 0
    views[a0['bufferView']] = bytearray(arr.tobytes())
    a0['count'] = len(arr)
    if 'min' in a0 or a0['type'] == 'VEC3':
        flat = arr.reshape(len(arr), -1)
        a0['min'] = flat.min(0).tolist(); a0['max'] = flat.max(0).tolist()
    return like


head = next(n for n in g['nodes'] if n.get('name') == 'Human')
prim = g['meshes'][head['mesh']]['primitives'][0]
P = acc(prim['attributes']['POSITION']).astype(float)
tri = acc(prim['indices']).reshape(-1, 3).astype(np.int64)
nv = len(P)

# the welded mesh (UV seams duplicate places)
places, weld = np.unique(P.round(6), axis=0, return_inverse=True); weld = weld.ravel()
YM = 1.252
if len(sys.argv) > 3:
    O = sys.argv[3]
    co = np.load(f'{O}/uvmesh.npz')['co']; sc = np.load(f'{O}/mouthfit/seam_curve.npz')
    ym = float(np.median(co[np.r_[sc['rowU'], sc['rowL']], 2]))      # the base mesh's z is the VRM's y
    if abs(ym - 1.252) > 0.008: YM = ym                              # the women's base keeps its region exactly as before
print('LIP_SUBDIVIDE mouth height %.4f m' % YM)
zf = P[(np.abs(P[:, 0]) < 0.01) & (np.abs(P[:, 1] - YM) < 0.01), 2].max()
inreg = (np.abs(P[:, 0]) < 0.034) & (np.abs(P[:, 1] - YM) < 0.018) & (P[:, 2] > zf - 0.03)
region = inreg[tri].all(1)

# welded edges -> their two opposite welded vertices
opp = defaultdict(list)
for t in tri:
    w = weld[t]
    for k in range(3):
        a, b, c = w[k], w[(k + 1) % 3], w[(k + 2) % 3]
        opp[(min(a, b), max(a, b))].append(c)
split_w = set()
for t in tri[region]:
    w = weld[t]
    for k in range(3):
        a, b = w[k], w[(k + 1) % 3]; split_w.add((min(a, b), max(a, b)))

# a new vertex per (file vertex a, file vertex b) edge whose welded edge is split
new_of = {}
stencil = []   # (a, b, c, d or -1) file vertices: 3/8 a + 3/8 b + 1/8 c + 1/8 d (boundary edge: the middle)
uv_pair = []
rep = {}   # welded vertex -> one file vertex (for the opposite vertices)
for i, w in enumerate(weld):
    rep.setdefault(w, i)


def flat(a, b, c, d):
    """Do the two triangles on edge ab (opposite c and d) lie nearly flat (normals within ~37 degrees)?"""
    pa, pb, pc, pd = P[a], P[b], P[c], P[d]
    n1 = np.cross(pb - pa, pc - pa); n2 = np.cross(pd - pa, pb - pa)
    return n1 @ n2 > FLAT_COS * np.linalg.norm(n1) * np.linalg.norm(n2)


def mid(a, b):
    key = (min(a, b), max(a, b))
    if key not in new_of:
        wa, wb = weld[a], weld[b]
        o = opp[(min(wa, wb), max(wa, wb))]
        c = rep[o[0]] if len(o) == 2 else -1
        d = rep[o[1]] if len(o) == 2 else -1
        if c >= 0 and not flat(a, b, c, d):   # a fold (the lips' rims): the middle, or the far side drags the new vertex out
            c = d = -1
        new_of[key] = nv + len(stencil); stencil.append((a, b, c, d)); uv_pair.append((a, b))
    return new_of[key]


def is_split(a, b):
    wa, wb = weld[a], weld[b]
    return (min(wa, wb), max(wa, wb)) in split_w


out_tris = []
for t in tri:
    a, b, c = t
    s = [is_split(a, b), is_split(b, c), is_split(c, a)]
    n = sum(s)
    if n == 0:
        out_tris.append((a, b, c)); continue
    if n == 3:
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        out_tris += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]; continue
    # rotate so the pattern starts at the first split edge
    for r in range(3):
        if s[0] and (n == 1 or s[1]): break
        a, b, c = b, c, a; s = s[1:] + s[:1]
    if n == 1:
        ab = mid(a, b); out_tris += [(a, ab, c), (ab, b, c)]
    else:   # edges ab and bc split
        ab, bc = mid(a, b), mid(b, c); out_tris += [(a, ab, c), (ab, b, bc), (ab, bc, c)]
st = np.array(stencil); W = np.where(st[:, 2:3] >= 0, [[3 / 8, 3 / 8, 1 / 8, 1 / 8]], [[0.5, 0.5, 0, 0]])
cd = np.maximum(st, 0)
loop = lambda X: X[cd[:, 0]] * W[:, :1] + X[cd[:, 1]] * W[:, 1:2] + X[cd[:, 2]] * W[:, 2:3] + X[cd[:, 3]] * W[:, 3:4]
middle = lambda X: (X[st[:, 0]] + X[st[:, 1]]) / 2
up = np.array(uv_pair)

NORMAL0 = acc(prim['attributes']['NORMAL']).astype(float).copy()
if __import__('os').environ.get('LIP_CURVE') == '1':
    # the viewer takes the mesh with the most vertices for the body (shoulder-weights.js, shoulder-fix.js): the count from before
    # the lips' splitting is kept for that, so splitting the lips does not change which mesh it picks
    prim.setdefault('extras', {}).setdefault('lipSplitFrom', int(nv))
attrs = {}
for name, ai in prim['attributes'].items():
    X = acc(ai)
    if name == 'POSITION':
        Y = (middle if LINEAR else loop)(X.astype(float))
    elif name == 'NORMAL':
        Y = (middle if LINEAR else loop)(X.astype(float)); Y /= np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12   # as the GPU would interpolate them
    elif name.startswith('TEXCOORD') or name.startswith('COLOR'):
        Y = middle(X.astype(float))
    elif name.startswith('TANGENT'):
        Y = middle(X.astype(float)); Y[:, :3] /= np.linalg.norm(Y[:, :3], axis=1, keepdims=True) + 1e-12; Y[:, 3] = np.sign(X[up[:, 0], 3])
    elif name.startswith('JOINTS'):
        Y = X[up[:, 0]].copy()
    elif name.startswith('WEIGHTS'):
        jn = 'JOINTS' + name[7:]
        J = acc(prim['attributes'][jn])
        same = (np.sort(J[up[:, 0]], 1) == np.sort(J[up[:, 1]], 1)).all(1) & (J[up[:, 0]] == J[up[:, 1]]).all(1)
        Xa, Xb = X[up[:, 0]].astype(float), X[up[:, 1]].astype(float)
        Y = np.where(same[:, None], (Xa + Xb) / 2, Xa)
    else:
        Y = X[up[:, 0]].copy()
    attrs[name] = add(np.concatenate([X, Y.astype(X.dtype)]), ai)
prim['attributes'] = attrs
# on the vowels the new vertices go where the Loop rule puts them on the vowel's shape (smooth), in the closed mouth on the old
# triangles (the closed mouth unchanged): the difference of the two rules on the rest shape is added to each vowel's fix target
#
VOWEL_LOOP = __import__('os').environ.get('VOWEL_LOOP', '1') == '1'
TARGET_LOOP = __import__('os').environ.get('TARGET_LOOP', '1') == '1'
offset = (loop(P) - middle(P)) if (LINEAR and VOWEL_LOOP) else None
CURVE = __import__('os').environ.get('LIP_CURVE') == '1'
if CURVE:
    _, fweld = np.unique(np.concatenate([np.round(P / 2e-6), np.round(NORMAL0 * 2.5)], 1).astype(np.int64), axis=0, return_inverse=True)
    fweld = fweld.ravel()
    frep = np.zeros(fweld.max() + 1, int); frep[fweld] = np.arange(len(P))
    nbs = defaultdict(set)
    for t in fweld[tri]:
        for k in range(3):
            nbs[t[k]].update((t[(k + 1) % 3], t[(k + 2) % 3]))

    def onward(a, b):
        # the neighbour of a that goes most nearly straight on from b through a (a file vertex), or -1
        d0 = P[a] - P[b]; d0 /= np.linalg.norm(d0) + 1e-12
        best, bc = -1, float(__import__('os').environ.get('CURVE_COS', 0.8))
        for w in nbs[fweld[a]]:
            j = frep[w]; d1 = P[j] - P[a]; n1 = np.linalg.norm(d1)
            if n1 < 1e-7 or w == fweld[b]: continue
            c_ = d0 @ d1 / n1
            if c_ > bc: best, bc = j, c_
        return best
    ends = st[:, :2]
    nxt = np.array([(onward(a, b), onward(b, a)) for a, b in ends])
    ok_ = (nxt >= 0).all(1)

    def curve4(X):
        return 9 / 16 * (X[ends[ok_, 0]] + X[ends[ok_, 1]]) - 1 / 16 * (X[nxt[ok_, 0]] + X[nxt[ok_, 1]])
    # the rest shape's new places (the curve is linear, so each target's new move is the curve through the ends' moves)
    ai_ = prim['attributes']['POSITION']
    R_ = acc(ai_).astype(float).copy()
    moved_ = np.linalg.norm(curve4(P) - R_[nv:][ok_], axis=1)
    R_[nv:][ok_] = curve4(P)
    add(R_, ai_)
    offset = None
    print('LIP_SUBDIVIDE new vertices on the curve: %d of %d, moved from the edge middles at most %.2f mm' % (ok_.sum(), len(ok_), moved_.max() * 1000))
mesh_ = g['meshes'][head['mesh']]; names_ = mesh_.get('extras', {}).get('targetNames') or []
hn_ = g['nodes'].index(head); fixw = {}
for v in ('aa', 'ih', 'ou', 'ee', 'oh'):
    if f'fix_{v}' in names_:
        fi = names_.index(f'fix_{v}')
        fixw[fi] = next((b['weight'] for b in g['extensions']['VRMC_vrm']['expressions']['preset'][v]['morphTargetBinds'] if b['node'] == hn_ and b['index'] == fi), 0)
for ti, t in enumerate(prim.get('targets', [])):
    for name, ai in list(t.items()):
        X = acc(ai).astype(float)
        # the moves by the Loop rule where the edge's triangles lie flat, at the edge's middle at a fold (on the lips' rims an
        # edge's opposite vertex is on the other lip, and 1/8 of its move held each new vertex back: the rim of "o" became a saw):
        # with the rest places at the middles, a stretched lip is smoothed by its moves alone and the closed mouth keeps its shape
        Y = loop(X) if LINEAR and name == 'POSITION' and TARGET_LOOP else middle(X)
        if CURVE and name == 'POSITION':
            Y[ok_] = curve4(X)
        if offset is not None and name == 'POSITION' and fixw.get(ti):
            Y = Y + offset / fixw[ti]
        t[name] = add(np.concatenate([X, Y]), ai, target=True)
idx = np.array(out_tris, np.int64).ravel()
ia = g['accessors'][prim['indices']]
if idx.max() >= 65535 and ia['componentType'] == 5123:
    ia['componentType'] = 5125
prim['indices'] = add(idx, prim['indices'])
g['accessors'][prim['indices']].pop('min', None); g['accessors'][prim['indices']].pop('max', None)
print(f'LIP_SUBDIVIDE {region.sum()} triangles in four, {len(out_tris) - len(tri) - 3 * region.sum()} more split at the rim; {len(stencil)} new vertices ({nv} -> {nv + len(stencil)})')

binary = bytearray()
for v, data in zip(g['bufferViews'], views):
    binary += b'\0' * (-len(binary) % 4)
    v['byteOffset'] = len(binary); v['byteLength'] = len(data); binary += data
binary += b'\0' * (-len(binary) % 4)
g['buffers'][0]['byteLength'] = len(binary)
js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
open(dst, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(binary)) + struct.pack('<I', len(js)) + b'JSON' + js
                      + struct.pack('<I', len(binary)) + b'BIN\0' + binary)
