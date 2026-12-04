"""The closed mouth kept as it was: the head texture's texels the closed mouth shows are put back from the VRM before the mouth stage.

usage: keep_closed.py BEFORE.vrm IN.vrm OUT.vrm [PERSON_OUT_DIR]   (with KEEP_SEAM)      (run last in the mouth stage; BEFORE = the VRM as it came into the stage)
  KEEP_GROW (2): texels the kept area grows by (so the texture's shrunk copies don't mix in the repainted colours at its edge)

Why: the repaints for the open mouth (the lips' inner sides, the bands
by the seam, the corners) reached texels the closed mouth shows, so the closed mouth lost its line between the lips and its
corners. Here the mouth of BEFORE (its rest shape) is drawn by z-buffer from the front, turned 30 and 45 degrees each way and
tipped 15 degrees up and down, at 0.05 mm pixels; every pixel's texel (by its triangle's UVs) is marked shown, and those texels
are the BEFORE texture's again. What only the open mouth shows keeps the repaint.
"""
import io, json, os, struct, sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

before, src, dst = sys.argv[1:4]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from mouth_y import mouth_y
YM = mouth_y(sys.argv[4] if len(sys.argv) > 4 else None)   # the mouth's height (mouth_y.py)
GROW = int(os.environ.get('KEEP_GROW', 2))
COS_MIN = float(os.environ.get('KEEP_COS', 0.5))   # a triangle seen more edge-on than this (cosine to the view) is not kept: the closed mouth shows its texels squeezed to a hairline


def load(path):
    raw = open(path, 'rb').read(); jl = struct.unpack_from('<I', raw, 12)[0]
    g = json.loads(raw[20:20 + jl]); b = raw[20 + jl + 8:]
    views = [bytearray(b[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]) for v in g['bufferViews']]
    return g, views


DT = {5126: '<f4', 5125: '<u4', 5123: '<u2'}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3}


def acc(g, views, i):
    a = g['accessors'][i]; n = NC[a['type']]
    x = np.frombuffer(bytes(views[a['bufferView']]), DT[a['componentType']], a['count'] * n, a.get('byteOffset', 0))
    return x.reshape(-1, n) if n > 1 else x


def head_image(g, views):
    head = next(n for n in g['nodes'] if n.get('name') == 'Human'); p = g['meshes'][head['mesh']]['primitives'][0]
    img_i = g['textures'][g['materials'][p['material']]['pbrMetallicRoughness']['baseColorTexture']['index']]['source']
    return p, img_i, Image.open(io.BytesIO(bytes(views[g['images'][img_i]['bufferView']])))


g0, v0 = load(before)
p0, i0, im0 = head_image(g0, v0)
P = acc(g0, v0, p0['attributes']['POSITION']).astype(float); UV = acc(g0, v0, p0['attributes']['TEXCOORD_0']).astype(float)
T = acc(g0, v0, p0['indices']).reshape(-1, 3).astype(int)
W, H = im0.size
# the mouth's neighbourhood (the lips, their corners and the skin round them)
zf = P[(np.abs(P[:, 0]) < 0.01) & (np.abs(P[:, 1] - YM) < 0.01), 2].max()
near = (np.abs(P[:, 0]) < 0.045) & (np.abs(P[:, 1] - YM) < 0.03) & (P[:, 2] > zf - 0.05)
Tn = T[near[T].all(1)]
c = P[near].mean(0)
shown = np.zeros((H, W), bool)
px = 0.00005
for yaw in (0.0, -0.52, 0.52, -0.785, 0.785):
    for pitch in (0.0, -0.26, 0.26):
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        Q = P - c
        X = Q[:, 0] * cy + Q[:, 2] * sy; Z1 = -Q[:, 0] * sy + Q[:, 2] * cy
        Y = Q[:, 1] * cp - Z1 * sp; Z = Q[:, 1] * sp + Z1 * cp
        R3 = np.stack([X, Y, Z], 1); nrm = np.cross(R3[Tn[:, 1]] - R3[Tn[:, 0]], R3[Tn[:, 2]] - R3[Tn[:, 0]])
        facing = np.abs(nrm[:, 2]) / (np.linalg.norm(nrm, axis=1) + 1e-18)
        x0, y0 = X[Tn].min(), Y[Tn].min()
        w_, h_ = int((X[Tn].max() - x0) / px) + 2, int((Y[Tn].max() - y0) / px) + 2
        zbuf = np.full((h_, w_), -np.inf); own = np.full((h_, w_), -1); bu = np.zeros((h_, w_, 2))
        for k, t in enumerate(Tn):
            xs, ys, zs = (X[t] - x0) / px, (Y[t] - y0) / px, Z[t]
            lx, hx = int(np.floor(xs.min())), int(np.ceil(xs.max())); ly, hy = int(np.floor(ys.min())), int(np.ceil(ys.max()))
            gx, gy = np.meshgrid(np.arange(lx, hx + 1) + .5, np.arange(ly, hy + 1) + .5)
            den = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
            if abs(den) < 1e-12: continue
            l1 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / den
            l2 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / den; l3 = 1 - l1 - l2
            m = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
            if not m.any(): continue
            z = (l1 * zs[0] + l2 * zs[1] + l3 * zs[2])[m]
            iy, ix = (gy[m] - .5).astype(int), (gx[m] - .5).astype(int)
            ok = (iy >= 0) & (ix >= 0) & (iy < h_) & (ix < w_)
            iy, ix, z, a1, a2 = iy[ok], ix[ok], z[ok], l1[m][ok], l2[m][ok]
            better = z > zbuf[iy, ix]
            iy, ix = iy[better], ix[better]
            zbuf[iy, ix] = z[better]; own[iy, ix] = k; bu[iy, ix, 0] = a1[better]; bu[iy, ix, 1] = a2[better]
        sel = own >= 0
        sel[sel] = facing[own[sel]] >= COS_MIN
        t = Tn[own[sel]]; l1, l2 = bu[sel, 0], bu[sel, 1]
        uv = l1[:, None] * UV[t[:, 0]] + l2[:, None] * UV[t[:, 1]] + (1 - l1 - l2)[:, None] * UV[t[:, 2]]
        tx = np.clip((uv[:, 0] * W).astype(int), 0, W - 1); ty = np.clip((uv[:, 1] * H).astype(int), 0, H - 1)
        shown[ty, tx] = True
if GROW:
    shown = binary_dilation(shown, iterations=GROW)

# the dark band by the seam (lip_inner_paint.py eases it into the lip's colour) is kept only within KEEP_SEAM texels of the
# seam rows: closed, its texels further out are squeezed into the line between the lips' few pixels, but open, they faced
# forward as a dark band across the upper lip
SEAM = float(os.environ.get('KEEP_SEAM', -1))
ONLY = float(os.environ.get('KEEP_ONLY_SEAM', -1))   # >= 0: keep only the line between the lips, ONLY texels either side of the rows
if (SEAM >= 0 or ONLY >= 0) and len(sys.argv) > 4:
    from scipy.spatial import cKDTree
    O = sys.argv[4]
    co = np.load(f'{O}/uvmesh.npz')['co']; sc = np.load(f'{O}/mouthfit/seam_curve.npz')
    B2G = lambda c: np.stack([c[:, 0], c[:, 2], -c[:, 1]], 1)
    vt = cKDTree(P); rows = []
    for name in ('rowU', 'rowL'):
        q = B2G(co[sc[name]]); q = q[np.argsort(q[:, 0])]
        uv = []
        for x in q:
            opts = UV[vt.query_ball_point(x, 3e-4)] * [W, H]
            if len(opts): uv.append(opts)
        rows.append(uv)
    allL = np.vstack(rows[1]); U_ = np.array([o[np.argmin(cKDTree(allL).query(o)[0])] for o in rows[0]])
    L_ = np.array([o[np.argmin(cKDTree(U_).query(o)[0])] for o in rows[1]])
    dense = lambda R: np.concatenate([np.linspace(a_, b_, 20, endpoint=False) for a_, b_ in zip(R[:-1], R[1:])] + [R[-1:]])
    ys, xs = np.where(shown)
    pts = np.stack([xs + .5, ys + .5], 1)
    d = np.minimum(cKDTree(dense(U_)).query(pts)[0], cKDTree(dense(L_)).query(pts)[0])
    if ONLY >= 0:
        # the closed mouth's line between the lips, drawn in the texture (this viewer's input light is flat: no shading makes it),
        # kept only as a hairline along the seam rows: opened, it lies at the very edge of each lip, not across it as a band;
        # everything else (the band by the seam, the corners' creases) keeps the repaint. Past the corners nothing is kept.
        ends = []
        for R_ in (U_, L_):
            ends.append((R_[0], R_[-1]))
        cA = (U_[0] + L_[0]) / 2; cB = (U_[-1] + L_[-1]) / 2
        inA = (U_[1] + L_[1]) / 2; inB = (U_[-2] + L_[-2]) / 2
        past = np.zeros(len(pts), bool)
        for c_, i_ in ((cA, inA), (cB, inB)):
            dv = (c_ - i_) / (np.linalg.norm(c_ - i_) + 1e-9)
            past |= ((pts - c_) @ dv) > 0
        if os.environ.get('KEEP_ROWS', 'U') == 'U':   # the upper row only: the lower one's line lay on the open lower lip as an outline
            d = cKDTree(dense(U_)).query(pts)[0]
        cu_ = np.minimum(np.linalg.norm(pts - cA, axis=1), np.linalg.norm(pts - cB, axis=1))
        keep = (d <= ONLY) & ~past & (cu_ > float(os.environ.get('KEEP_CORNER', 12)))   # not at the corners (it ran out as tails)
        drop = ~keep
        shown[ys[drop], xs[drop]] = False
        print(f'KEEP_CLOSED only the line between the lips kept ({ONLY:.0f} texels each side): {int(keep.sum())} texels')
    else:
        band = (d > SEAM) & (d < float(os.environ.get('KEEP_BAND', 26)))
        shown[ys[band], xs[band]] = False
        print(f'KEEP_CLOSED the band by the seam past {SEAM:.0f} texels left repainted: {int(band.sum())} texels')

g, views = load(src)
p, img_i, im = head_image(g, views)
assert im.size == im0.size
a = np.asarray(im.convert('RGBA')).copy(); b0 = np.asarray(im0.convert('RGBA'))
changed = (np.abs(a.astype(int) - b0.astype(int)).sum(2) > 0)
if ONLY >= 0:   # the line only: a texel goes back where it was darker (where it was lighter it showed as a light patch on the open lower lip)
    darker = b0[..., :3].astype(int).sum(2) < a[..., :3].astype(int).sum(2)
    shown &= darker
a[shown] = b0[shown]
out = Image.fromarray(a, 'RGBA')
if im.mode != 'RGBA':
    out = out.convert(im.mode if im.mode in ('RGB', 'L') else 'RGB')
buf = io.BytesIO(); out.save(buf, 'PNG')
views[g['images'][img_i]['bufferView']] = bytearray(buf.getvalue())
print(f'KEEP_CLOSED texels the closed mouth shows: {int(shown.sum())}; of the repainted {int(changed.sum())}, put back {int((changed & shown).sum())}')

out_bin = bytearray()
for v, dta in zip(g['bufferViews'], views):
    out_bin += b'\0' * (-len(out_bin) % 4)
    v['byteOffset'] = len(out_bin); v['byteLength'] = len(dta); out_bin += dta
out_bin += b'\0' * (-len(out_bin) % 4)
g['buffers'][0]['byteLength'] = len(out_bin)
js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
open(dst, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(out_bin)) + struct.pack('<I', len(js)) + b'JSON' + js
                      + struct.pack('<I', len(out_bin)) + b'BIN\0' + out_bin)
