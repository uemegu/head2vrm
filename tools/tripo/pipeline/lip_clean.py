"""The lips' texture cleaned: a smooth outline, an even colour with its fine lines, no speckles, no pink smear on the skin.

usage: lip_clean.py IN.vrm OUT.vrm PERSON_OUT_DIR      (after lip_inner_paint.py)
  PERSON_OUT_DIR: the person's run folder (out/): mouthfit/lip_mask.npy (the lips in the texture), mouthfit/seam_curve.npz, uvmesh.npz
  CLEAN_EDGE (4): texels the lip mask is smoothed over (its outline); CLEAN_FEATHER (1.2): texels the lip-skin edge is eased over
  CLEAN_LO (5): texels the colour is evened over; CLEAN_DETAIL (0.5), CLEAN_CLIP (6): how much of the fine lines is kept, and
  their largest step (the speckles are larger)

Why: the lips' texture (the input's bake) had white speckles along the lower
lip, a pink smear past the lips' edge onto the skin and an edge that waved; stretched on the vowels, the wave showed as a ragged
outline. Here the lips' area is the lip mask smoothed (a round outline), its colour the old colour evened (a Gaussian over the
lips only) plus the fine lines clipped, the skin just outside the old colour of the skin a little further out, the two eased
together over a texel or so. The strip between the seam rows (the inner sides, lip_inner_paint.py) is left as it is.
"""
import io, json, os, struct, sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

src, dst, O = sys.argv[1:4]
EDGE = float(os.environ.get('CLEAN_EDGE', 7)); FEA = float(os.environ.get('CLEAN_FEATHER', 1.2))
LO = float(os.environ.get('CLEAN_LO', 5)); DET = float(os.environ.get('CLEAN_DETAIL', 0.5)); CLIP = float(os.environ.get('CLEAN_CLIP', 6))
raw = open(src, 'rb').read(); jl = struct.unpack_from('<I', raw, 12)[0]
g = json.loads(raw[20:20 + jl]); binary = raw[20 + jl + 8:]
views = [bytearray(binary[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]) for v in g['bufferViews']]
DT = {5126: '<f4', 5125: '<u4', 5123: '<u2'}; NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3}


def acc(i):
    a = g['accessors'][i]; n = NC[a['type']]
    x = np.frombuffer(bytes(views[a['bufferView']]), DT[a['componentType']], a['count'] * n, a.get('byteOffset', 0))
    return x.reshape(-1, n) if n > 1 else x


head = next(n for n in g['nodes'] if n.get('name') == 'Human'); prim = g['meshes'][head['mesh']]['primitives'][0]
P = acc(prim['attributes']['POSITION']).astype(float); UV = acc(prim['attributes']['TEXCOORD_0']).astype(float)
img_i = g['textures'][g['materials'][prim['material']]['pbrMetallicRoughness']['baseColorTexture']['index']]['source']
im = Image.open(io.BytesIO(bytes(views[g['images'][img_i]['bufferView']]))); mode = im.mode
a = np.asarray(im.convert('RGBA')).astype(np.float32); H, W = a.shape[:2]; rgb = a[..., :3]

# the seam rows' texels on the lips' own island (the copy nearest the other row's copies)
co = np.load(f'{O}/uvmesh.npz')['co']; s = np.load(f'{O}/mouthfit/seam_curve.npz')
B2G = lambda c: np.stack([c[:, 0], c[:, 2], -c[:, 1]], 1)
tr = cKDTree(P)
rows = []
for name in ('rowU', 'rowL'):
    q = B2G(co[s[name]]); q = q[np.argsort(q[:, 0])]
    rows.append([UV[tr.query_ball_point(x, 2e-5)] * [W, H] for x in q])
rows = [[c for c in r if len(c)] for r in rows]
allL = np.vstack(rows[1]); U = np.array([c[np.argmin(cKDTree(allL).query(c)[0])] for c in rows[0]])
L = np.array([c[np.argmin(cKDTree(U).query(c)[0])] for c in rows[1]])
# the lips' island round the rows (the lip mask has texels elsewhere too)
yy, xx = np.mgrid[0:H, 0:W]
box = np.zeros((H, W), bool)
x0, y0 = np.floor(np.vstack([U, L]).min(0) - 120).astype(int); x1, y1 = np.ceil(np.vstack([U, L]).max(0) + 120).astype(int)
box[max(y0, 0):y1, max(x0, 0):x1] = True
strip = Image.new('L', (W, H), 0); ImageDraw.Draw(strip).polygon([tuple(p) for p in np.vstack([U, L[::-1]])], fill=255)
strip = cv2.dilate(np.asarray(strip), np.ones((5, 5), np.uint8)) > 0   # the inner sides: left as lip_inner_paint.py made them

# the lips' area from the texture itself: how red each texel is between the skin's and the lips' own redness (Lab a*), evened
# over EDGE texels (a round outline), eased from 0.35 to 0.65 (no texel stairs); the old lip mask from the portrait fit did not
# match the lips' colour (the upper lip came out over the skin)
lab = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
A_ = lab[..., 1]
rowband = np.zeros((H, W), bool)
dd = np.minimum(cKDTree(U).query(np.stack([xx.ravel() + .5, yy.ravel() + .5], 1)[box.ravel()])[0], cKDTree(L).query(np.stack([xx.ravel() + .5, yy.ravel() + .5], 1)[box.ravel()])[0])
dfull = np.full(H * W, np.inf); dfull[box.ravel()] = dd; dfull = dfull.reshape(H, W)
lip_a = np.median(A_[(dfull > 10) & (dfull < 30) & ~strip])          # the lips (near the rows, past the band)
skin_a = np.median(A_[(dfull > 70) & (dfull < 110)])                  # the skin round them
redness = np.clip((A_ - skin_a) / (lip_a - skin_a + 1e-6), 0, 1.2) * (dfull < 90)
rb = cv2.GaussianBlur(redness.astype(np.float32), (0, 0), EDGE)
rb = np.maximum(rb, strip.astype(np.float32))
x_ = np.clip((rb - 0.35) / 0.3, 0, 1); alpha = (x_ * x_ * (3 - 2 * x_))[..., None]
m = rb > 0.5
sd = np.where(rb > 0.5, 1.0, -1.0) * 0                                # (kept for the zones below)
print(f'LIP_CLEAN lip a* {lip_a:.1f}, skin a* {skin_a:.1f}')


def even(region, sigma):
    """the colour evened over a region only (a normalised Gaussian)"""
    w_ = region.astype(np.float32)
    num = cv2.GaussianBlur(rgb * w_[..., None], (0, 0), sigma); den = cv2.GaussianBlur(w_, (0, 0), sigma)[..., None]
    return np.where(den > 0.05, num / np.maximum(den, 1e-6), rgb)   # too far from the region to average: as it was (a black speck)


lum = rgb.mean(2); fine = np.clip(lum - cv2.GaussianBlur(lum, (0, 0), 1.5), -CLIP, CLIP)[..., None]
lip_col = even((rb > 0.8) & box & ~strip, LO) + DET * fine            # the lips' colour from well inside
skin_col = even((rb < 0.08) & (dfull < 110) & box, 6) + DET * fine    # the skin's from just outside (past the pink smear)
skin_l = np.median(lab[..., 0][(dfull > 70) & (dfull < 110)])
zone = (rb > 0.02) & box & ~strip & (dfull < 60) & (lab[..., 0] > skin_l - 30)   # near the lips, and not the nostrils' dark
if os.environ.get('CLEAN_SIDE') == 'lower':
    # the lower lip only: the texels nearer the lower row than the upper
    pts = np.stack([xx.ravel() + .5, yy.ravel() + .5], 1)
    dU_ = np.full(H * W, np.inf); dL_ = np.full(H * W, np.inf)
    dU_[box.ravel()] = cKDTree(U).query(pts[box.ravel()])[0]; dL_[box.ravel()] = cKDTree(L).query(pts[box.ravel()])[0]
    zone &= (dL_ < dU_).reshape(H, W)
new = rgb.copy()
blend = alpha * lip_col + (1 - alpha) * skin_col
# outside the lips, fading back to the texture as the redness goes to nothing (no seam where the zone ends)
keep_old = np.clip((0.12 - rb) / 0.1, 0, 1)[..., None] * (rb < 0.12)[..., None]
blend = keep_old * rgb + (1 - keep_old) * blend
new[zone] = blend[zone]
a[..., :3] = new
oim = Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8), 'RGBA')
if mode != 'RGBA': oim = oim.convert(mode if mode in ('RGB', 'L') else 'RGB')
buf = io.BytesIO(); oim.save(buf, 'PNG'); views[g['images'][img_i]['bufferView']] = bytearray(buf.getvalue())
print(f'LIP_CLEAN lips {int((m & box).sum())} texels (outline evened over {EDGE:.0f})')

out_bin = bytearray()
for v, dta in zip(g['bufferViews'], views):
    out_bin += b'\0' * (-len(out_bin) % 4)
    v['byteOffset'] = len(out_bin); v['byteLength'] = len(dta); out_bin += dta
out_bin += b'\0' * (-len(out_bin) % 4)
g['buffers'][0]['byteLength'] = len(out_bin)
js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
open(dst, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(out_bin)) + struct.pack('<I', len(js)) + b'JSON' + js
                      + struct.pack('<I', len(out_bin)) + b'BIN\0' + out_bin)
