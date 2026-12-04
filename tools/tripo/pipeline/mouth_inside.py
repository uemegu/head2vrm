"""The inside of the mouth in a finished VRM: the teeth and tongue placed, and darkened the deeper they sit.

usage: mouth_inside.py IN.vrm OUT.vrm
  TEETH_DROP   mm the teeth go down (4)
  TONGUE_DROP  mm the tongue goes down (5), TONGUE_BACK mm it goes back (8), TONGUE_SHADE its colour times (0.6)
  LOWER_DROP   mm the lower teeth go down on top of TEETH_DROP (0); TEETH_BACK mm all the teeth go back (0)
  SHADE=0      leave the colours alone

Why:
- Only the lower teeth ever showed and the upper ones never did, the reverse of the photos: the teeth sat high for the lips the
  input face was fitted to. Lowering them all 4 mm brought the upper edge out under the upper lip (mouth_check, t0..t4).
- The inside was the textures' own flat light pink and white: the teeth and tongue are drawn unlit in the input light, and
  nothing darkened the mouth. In the photos the open mouth is dark (39 % of the opening on "a", 61 % on "o"). Here each colour is
  multiplied by a factor that falls with the depth behind the front teeth, as mpfb/mouth_fix.py + mouth_shade.py did on the old
  MPFB route (that pair reads MPFB's own coordinates and keys, so it does not run on these heads).
Every other byte of the VRM stays as it was:
"""
import io, json, os, struct, sys

import numpy as np
from PIL import Image

src, dst = sys.argv[1:3]
TEETH_DROP = float(os.environ.get('TEETH_DROP', 4)) / 1000
TONGUE_DROP = float(os.environ.get('TONGUE_DROP', 5)) / 1000
TONGUE_BACK = float(os.environ.get('TONGUE_BACK', 8)) / 1000
LOWER_DROP = float(os.environ.get('LOWER_DROP', 0)) / 1000
TEETH_BACK = float(os.environ.get('TEETH_BACK', 0)) / 1000   # the upper teeth showed through the closed lips' seam as dark dashes
TONGUE_SHADE = float(os.environ.get('TONGUE_SHADE', 0.6))
HEAD_SOFT = float(os.environ.get('HEAD_SOFT', 4))   # texels the inside's darkening is eased over at its edge
TEETH_SPREAD = int(os.environ.get('TEETH_SPREAD', 9))   # texels the teeth's darkening spreads (odd)
SIDE_FLOOR = float(os.environ.get("SIDE_FLOOR", 0.18))   # the side teeth darkest, past 14 mm from the middle
TEETH_MIN = float(os.environ.get("TEETH_MIN", 0.3))   # the teeth's and gums' darkest
TEETH_WARM = float(os.environ.get("TEETH_WARM", 0.45))   # how much the darkened teeth turn red-brown (0: grey)
SHADE = os.environ.get('SHADE', '1') != '0'

raw = open(src, 'rb').read()
jl = struct.unpack_from('<I', raw, 12)[0]
g = json.loads(raw[20:20 + jl])
binary = raw[20 + jl + 8:]
views = [bytearray(binary[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]) for v in g['bufferViews']]
DT = {5126: '<f4', 5125: '<u4', 5123: '<u2', 5121: 'u1'}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


def acc(i):
    a = g['accessors'][i]; v = g['bufferViews'][a['bufferView']]
    n = NC[a['type']]
    stride = v.get('byteStride')
    assert not stride or stride == np.dtype(DT[a['componentType']]).itemsize * n
    x = np.frombuffer(bytes(views[a['bufferView']]), DT[a['componentType']], a['count'] * n, a.get('byteOffset', 0))
    return x.reshape(a['count'], n) if n > 1 else x


def put(i, x):
    a = g['accessors'][i]
    data = x.astype(DT[a['componentType']]).tobytes()
    o = a.get('byteOffset', 0)
    views[a['bufferView']][o:o + len(data)] = data
    a['min'] = x.min(0).tolist(); a['max'] = x.max(0).tolist()


node = lambda part: next(n for n in g['nodes'] if 'mesh' in n and part in n.get('name', ''))
prims = lambda n: g['meshes'][n['mesh']]['primitives']
teeth, tongue = node('teeth'), node('tongue')
head = next(n for n in g['nodes'] if n.get('name') == 'Human')

# ---- placement (the morph targets are moves, so they ride along) ----
for n, d in ((teeth, (0, -TEETH_DROP, -TEETH_BACK)), (tongue, (0, -TONGUE_DROP, -TONGUE_BACK))):
    for p in prims(n):
        put(p['attributes']['POSITION'], acc(p['attributes']['POSITION']) + np.array(d, np.float32))
# the lower teeth (what the jaw key moves) a little further down, behind the lower lip
if LOWER_DROP:
    tn = g['meshes'][teeth['mesh']].get('extras', {}).get('targetNames', [])
    for p in prims(teeth):
        jaw = np.linalg.norm(acc(p['targets'][tn.index('jawOpen')]['POSITION']), axis=1) > 1e-4
        P = acc(p['attributes']['POSITION']).copy(); P[jaw, 1] -= LOWER_DROP
        put(p['attributes']['POSITION'], P)
print(f'MOUTH_INSIDE teeth down {TEETH_DROP * 1000:.1f} mm (lower ones {(TEETH_DROP + LOWER_DROP) * 1000:.1f}), tongue down {TONGUE_DROP * 1000:.1f} back {TONGUE_BACK * 1000:.1f} mm')

if SHADE:
    def smooth(e0, e1, x):
        t = np.clip((x - e0) / (e1 - e0), 0, 1)
        return t * t * (3 - 2 * t)

    def falloff(depth, start, length, floor):
        return 1 - (1 - floor) * smooth(start, start + length, depth)

    TP = np.concatenate([acc(p['attributes']['POSITION']) for p in prims(teeth)])
    front = TP[:, 2].max()                       # the front teeth's face (the face looks to +Z)
    lo_y, hi_y = TP[:, 1].min(), TP[:, 1].max()

    # the head's own inside of the mouth: near the middle, behind the lips, roofed, floored and walled in front by the head
    hp = prims(head)
    HV = [acc(p['attributes']['POSITION']) for p in hp]
    tris = np.concatenate([HV[k][acc(p['indices']).reshape(-1, 3)] for k, p in enumerate(hp)])

    def hits(origins, d, reach=0.06):
        """Does a ray from each origin along d meet the head within reach (Moller-Trumbore, all triangles)."""
        v0, e1, e2 = tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
        pv = np.cross(d, e2); det = (e1 * pv).sum(1); ok = np.abs(det) > 1e-12
        v0, e1, e2, pv, det = v0[ok], e1[ok], e2[ok], pv[ok], det[ok]
        out = np.zeros(len(origins), bool)
        for i, o in enumerate(origins + d * 0.001):
            tv = o - v0; u = (tv * pv).sum(1) / det
            qv = np.cross(tv, e1); v = (qv @ d) / det; t = (e2 * qv).sum(1) / det
            out[i] = np.any((u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < reach))
        return out

    factors = {}
    for k, p in enumerate(hp):
        P = HV[k]
        near = (np.abs(P[:, 0]) < 0.05) & (P[:, 1] > lo_y - 0.01) & (P[:, 1] < hi_y + 0.02) & (P[:, 2] < front + 0.004) & (P[:, 2] > front - 0.09)
        idx = np.where(near)[0]
        inside = np.zeros(len(P), bool)
        if len(idx):
            # the head on at least 4 of 5 sides (up, down, front, left, right): the mouth's floor and the lips' seam leave gaps,
            # so all three of up, down and front (mouth_fix.py's test) missed half the sure-inside points
            H5 = [hits(P[idx], np.array(d, float)) for d in ((0, 1, 0), (0, -1, 0), (0, 0, 1), (1, 0, 0), (-1, 0, 0))]
            enc = sum(h.astype(int) for h in H5) >= 4
            # and the head in front: the lips' own outer faces by the corners have lip above and below and their
            # curve to the sides, so 4 of 5 held there too; darkened, they showed as black dashes on the closed mouth. A point
            # seen from the front is not inside. INSIDE_FRONT=0: the old rule
            if os.environ.get('INSIDE_FRONT', '1') == '1':
                enc &= H5[2]
            inside[idx[enc]] = True
        f = falloff(front - P[:, 2], 0.0, 0.02, 0.1)
        f[~inside] = 1
        # the inside's edge evened over the surface: an
        # inside/outside choice per vertex made the darkening end along triangle edges, a staircase of ~1 mm against the lips'
        # inner sides at the corners. Near that edge each vertex takes the mean of its neighbours' factors within 2.5 SIGMA
        # (a Gaussian of IN_SIGMA mm), only ever lighter (the outside, seen when the mouth is closed, stays as it was)
        SG = float(os.environ.get('IN_SIGMA', 0.8)) / 1000
        if SG > 0 and inside.any():
            from scipy.spatial import cKDTree
            tr = cKDTree(P); edge = np.where(inside)[0]
            for i in edge:
                nb = tr.query_ball_point(P[i], 2.5 * SG)
                w = np.exp(-0.5 * (np.linalg.norm(P[nb] - P[i], axis=1) / SG) ** 2)
                f[i] = max(f[i], float((w * f[nb]).sum() / w.sum()))
        factors[('head', k)] = f
        print(f'MOUTH_INSIDE head part {k}: {inside.sum()} of {near.sum()} near points are inside the mouth')
    # the side teeth darker too: past the canines the cheeks shade them, and the tongue darker overall (it filled the open "o" bright pink)
    side = lambda X: falloff(np.abs(X[:, 0]), 0.008, 0.006, SIDE_FLOOR)   # the front teeth (within 8 mm of the middle) stay light
    for k, p in enumerate(prims(teeth)):
        TPk = acc(p['attributes']['POSITION'])
        factors[('teeth', k)] = falloff(front - TPk[:, 2], 0.002, 0.03, 0.3) * side(TPk)
    GP = np.concatenate([acc(p['attributes']['POSITION']) for p in prims(tongue)])
    for k, p in enumerate(prims(tongue)):
        factors[('tongue', k)] = TONGUE_SHADE * falloff(GP[:, 2].max() - acc(p['attributes']['POSITION'])[:, 2], 0.0, 0.02, 0.25)

    # ---- into the textures: each triangle's UV area times its corners' factors, interpolated ----
    images = {}; head_img = None
    for (part, k), f in factors.items():
        p = prims({'head': head, 'teeth': teeth, 'tongue': tongue}[part])[k]
        tri = acc(p['indices']).reshape(-1, 3)
        keep = f[tri].min(1) < 0.999
        if not keep.any():
            continue
        tex = g['materials'][p['material']]['pbrMetallicRoughness']['baseColorTexture']['index']
        img_i = g['textures'][tex]['source']
        if part == 'head':
            head_img = img_i
        if img_i not in images:
            im = Image.open(io.BytesIO(bytes(views[g['images'][img_i]['bufferView']])))
            images[img_i] = [im.mode, np.asarray(im.convert('RGBA')).astype(np.float32), np.ones(im.size[::-1], np.float32)]
        _, a, fac = images[img_i]
        h, w = fac.shape
        uv = acc(p['attributes']['TEXCOORD_0'])
        for t in tri[keep]:
            px = uv[t] * [w, h]
            x0, y0 = np.maximum(np.floor(px.min(0)).astype(int) - 1, 0)
            x1, y1 = np.minimum(np.ceil(px.max(0)).astype(int) + 1, [w - 1, h - 1])
            if x1 < x0 or y1 < y0:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            (ax, ay), (bx, by), (cx, cy) = px
            den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(den) < 1e-12:
                continue
            l1 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / den
            l2 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / den
            l3 = 1 - l1 - l2
            m = (l1 >= -0.02) & (l2 >= -0.02) & (l3 >= -0.02)   # a little over the edge, so no light seams
            val = l1 * f[t[0]] + l2 * f[t[1]] + l3 * f[t[2]]
            sub = fac[y0:y1 + 1, x0:x1 + 1]
            sub[m] = np.minimum(sub[m], val[m])
        print(f'MOUTH_INSIDE {part} {k}: {int(keep.sum())} triangles darkened in image {img_i} ({g["images"][img_i].get("name")})')
    from scipy.ndimage import grey_erosion
    for img_i, (mode, a, fac) in images.items():
        # the darkening spread a few texels past each triangle: drawn small, a texture is read from its shrunk copies (mipmaps),
        # where the light texels next to a dark tooth bled in (the side teeth showed grey, 65/255, though their texels were 7)
        if g['images'][img_i].get('name') == 'teeth':
            fac = grey_erosion(fac, size=(TEETH_SPREAD, TEETH_SPREAD))
            # no darker than TEETH_MIN: depth (0.3) times the side's floor (0.18) took the side teeth and gums by the corners to 5 % of
            # their colour, pure black (11, 6, 6) against the mouth's inside (60, 39, 39) round them; in the reference photos the
            # corners are dark red-brown, not black. At 0.3 the gums sit near the inside's colour
            fac = np.maximum(fac, TEETH_MIN)
        elif img_i == head_img:
            # the inside's darkening ended along triangle edges, a zigzag of dark against the lips' inner sides at the open
            # mouth's corners: eased over a few texels
            from scipy.ndimage import gaussian_filter
            fac = np.minimum(fac, gaussian_filter(fac, HEAD_SOFT))
        a[..., :3] *= fac[..., None]
        if g['images'][img_i].get('name') == 'teeth' and TEETH_WARM > 0:
            # darkened teeth warmed toward the mouth's inside
            dk = (1 - fac)[..., None]
            a[..., 1:3] *= 1 - TEETH_WARM * dk * np.array([1.0, 1.2])
        if g['images'][img_i].get('name') == 'teeth' and os.environ.get('TEETH_PAD', '1') == '1':
            # the black between the teeth's UV islands bled into their edges when drawn small (mipmaps): a black rim round the side
            # teeth by the open mouth's corners. The texels outside every island take the nearest island texel
            from PIL import ImageDraw
            from scipy.ndimage import distance_transform_edt
            cov = Image.new('L', (a.shape[1], a.shape[0]), 0); dr = ImageDraw.Draw(cov)
            for p_ in prims(teeth):
                uv_ = acc(p_['attributes']['TEXCOORD_0']) * [a.shape[1], a.shape[0]]
                for t_ in acc(p_['indices']).reshape(-1, 3):
                    dr.polygon([tuple(q) for q in uv_[t_]], fill=255)
            inside_ = np.asarray(cov) > 0
            _, (iy_, ix_) = distance_transform_edt(~inside_, return_indices=True)
            a[~inside_] = a[iy_[~inside_], ix_[~inside_]]
            print(f'MOUTH_INSIDE teeth padded: {int((~inside_).sum())} texels outside the islands')
        im = Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8), 'RGBA')
        if mode != 'RGBA':
            im = im.convert(mode if mode in ('RGB', 'L') else 'RGB')
        buf = io.BytesIO(); im.save(buf, 'PNG')
        views[g['images'][img_i]['bufferView']] = bytearray(buf.getvalue())

# ---- the GLB again, every buffer view in its old order, 4-byte aligned ----
out_bin = bytearray()
for v, data in zip(g['bufferViews'], views):
    out_bin += b'\0' * (-len(out_bin) % 4)
    v['byteOffset'] = len(out_bin); v['byteLength'] = len(data)
    out_bin += data
out_bin += b'\0' * (-len(out_bin) % 4)
g['buffers'][0]['byteLength'] = len(out_bin)
js = json.dumps(g, separators=(',', ':')).encode()
js += b' ' * (-len(js) % 4)
out = struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(out_bin)) + struct.pack('<I', len(js)) + b'JSON' + js + struct.pack('<I', len(out_bin)) + b'BIN\0' + out_bin
open(dst, 'wb').write(out)
print('MOUTH_INSIDE wrote', dst)
