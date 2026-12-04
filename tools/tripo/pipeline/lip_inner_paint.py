"""The lips' inner sides painted as lip, in a finished VRM's head texture.

usage: lip_inner_paint.py IN.vrm OUT.vrm PERSON_OUT_DIR
  PERSON_OUT_DIR: the person's run folder (out/): mouthfit/seam_curve.npz (the seam rows), uvmesh.npz (the base mesh's places)
  DARK (0.25): how much darker the middle of the inner side is than the lips

Why: in the head texture the strip between the
upper and the lower seam rows (the lips' inner sides, hidden while the mouth is closed) held dark red-brown streaks and a pale
line down its middle; opened, they showed as a second lip edge and a band. Here that strip is filled anew: from the upper seam
row the upper lip's colour, from the lower one the lower lip's (each the median of the lip just outside its row), blended across,
a little darker in the middle where the inner side turns into the mouth. The closed mouth does not show this strip.
"""
import io, json, os, struct, sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.spatial import cKDTree

src, dst, O = sys.argv[1:4]
DARK = float(os.environ.get('DARK', 0.0))   # 0.15 showed as a dark band on the open lips
BAND_U = float(os.environ.get('BAND_U', 22)); BAND_L = float(os.environ.get('BAND_L', 12))   # texels at 4096
UPPER_SHADE = [0.96, 0.94, 0.94]
CORNER_SHADE, CORNER_SHADOW_R = float(os.environ.get('CORNER_SHADE', 0.06)), float(os.environ.get('CORNER_SHADOW_R', 7))
CORNER_FADE = float(os.environ.get('CORNER_FADE', 10))   # texels before each corner the lip colour fades into the skin
POCKET = float(os.environ.get('POCKET', 4)) / 1000   # mm round each corner where the mouth's lining is painted as lip
POCKET_SHADE = float(os.environ.get('POCKET_SHADE', 0.75))
CORNER_R = float(os.environ.get('CORNER_R', 45))
CORNER_CONE = float(os.environ.get('CORNER_CONE', 80))   # degrees either side of the corner's way out   # texels past each corner cleaned of lip colour and crease
raw = open(src, 'rb').read()
jl = struct.unpack_from('<I', raw, 12)[0]
g = json.loads(raw[20:20 + jl]); binary = raw[20 + jl + 8:]
views = [bytearray(binary[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]) for v in g['bufferViews']]
DT = {5126: '<f4', 5125: '<u4', 5123: '<u2'}


def acc(i, n):
    a = g['accessors'][i]
    x = np.frombuffer(bytes(views[a['bufferView']]), DT[a['componentType']], a['count'] * n, a.get('byteOffset', 0))
    return x.reshape(-1, n) if n > 1 else x


head = next(n for n in g['nodes'] if n.get('name') == 'Human')
p = g['meshes'][head['mesh']]['primitives'][0]
P = acc(p['attributes']['POSITION'], 3); UV = acc(p['attributes']['TEXCOORD_0'], 2)
img_i = g['textures'][g['materials'][p['material']]['pbrMetallicRoughness']['baseColorTexture']['index']]['source']
im = Image.open(io.BytesIO(bytes(views[g['images'][img_i]['bufferView']])))
mode = im.mode; a = np.asarray(im.convert('RGB')).astype(np.float32); H, W = a.shape[:2]

co = np.load(f'{O}/uvmesh.npz')['co']; s = np.load(f'{O}/mouthfit/seam_curve.npz')
B2G = lambda c: np.stack([c[:, 0], c[:, 2], -c[:, 1]], 1)
tree = cKDTree(P)


def row_uv(name):
    """The row's places in UV (texels), ordered along the mouth; of a place's copies, the one on the lips' own UV island."""
    q = B2G(co[s[name]]); q = q[np.argsort(q[:, 0])]
    out = []
    for x in q:
        fi = tree.query_ball_point(x, 1e-6)
        uv = UV[fi] * [W, H]
        out.append(uv)
    return out


U, L = row_uv('rowU'), row_uv('rowL')
# the island: the copy nearest the other row's copies (the two rows sit side by side on the lips' island)
allL = np.vstack(L)
pick = lambda opts, ref: opts[np.argmin(cKDTree(ref).query(opts)[0])]
U = np.array([pick(o, allL) for o in U]); L = np.array([pick(o, U) for o in L])
# the island: the copy nearest the other row's copies (the two rows sit side by side on the lips' island)
# ---- which triangles the closed mouth never shows: a z-buffer of the mouth's triangles, seen straight on and turned 45 degrees ----
tri = acc(p['indices'], 1).reshape(-1, 3)
seamU, seamL = B2G(co[s['rowU']]), B2G(co[s['rowL']])
# the mouth's height from this person's seam
YM = float(np.median(np.vstack([seamU, seamL])[:, 1]))
zf = P[(np.abs(P[:, 0]) < 0.01) & (np.abs(P[:, 1] - YM) < 0.01), 2].max()
near = (np.abs(P[:, 0]) < 0.04) & (np.abs(P[:, 1] - YM) < 0.03) & (P[:, 2] > zf - 0.05)
T = tri[near[tri].all(1)]
seen = np.zeros(len(T), bool)
for ang in (0.0, -0.785, 0.785):
    c, sn = np.cos(ang), np.sin(ang)
    X = P[:, 0] * c + P[:, 2] * sn; Z = -P[:, 0] * sn + P[:, 2] * c; Y = P[:, 1]
    px = 1 / 0.0001                                                  # 0.1 mm pixels
    x0, y0 = X[T].min(), Y[T].min()
    w_, h_ = int((X[T].max() - x0) * px) + 2, int((Y[T].max() - y0) * px) + 2
    zbuf = np.full((h_, w_), -np.inf); own = np.full((h_, w_), -1)
    for k, t in enumerate(T):
        xs_, ys_, zs_ = (X[t] - x0) * px, (Y[t] - y0) * px, Z[t]
        lo_x, hi_x = int(np.floor(xs_.min())), int(np.ceil(xs_.max())); lo_y, hi_y = int(np.floor(ys_.min())), int(np.ceil(ys_.max()))
        gx, gy = np.meshgrid(np.arange(lo_x, hi_x + 1), np.arange(lo_y, hi_y + 1))
        (ax, bx, cx), (ay, by, cy) = xs_, ys_
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12: continue
        l1 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / den; l2 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / den; l3 = 1 - l1 - l2
        m = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
        if not m.any(): continue
        z = l1 * zs_[0] + l2 * zs_[1] + l3 * zs_[2]
        gy_, gx_, z = gy[m], gx[m], z[m]
        better = z > zbuf[gy_, gx_]
        zbuf[gy_[better], gx_[better]] = z[better]; own[gy_[better], gx_[better]] = k
    seen[np.unique(own[own >= 0])] = True
cent = P[T].mean(1)
d_seam = np.minimum(cKDTree(seamU).query(cent)[0], cKDTree(seamL).query(cent)[0])
hidden = T[(~seen) & (d_seam < 0.004)]
# its UV on the lips' island (the copies near the rows' copies)
mask = Image.new('L', (W, H), 0); dr = ImageDraw.Draw(mask)
allrows = np.vstack([U, L])
rowtree = cKDTree(allrows)
for t in hidden:
    uv = UV[t] * [W, H]
    if rowtree.query(uv.mean(0))[0] < 60:                          # on the lips' island next to the rows (not a copy elsewhere, not past the corners)
        dr.polygon([tuple(q) for q in uv], fill=255)
for t in [tuple(x) for x in [np.vstack([U, L[::-1]])]]:
    pass
dr.polygon([tuple(x) for x in np.vstack([U, L[::-1]])], fill=255)    # and the strip between the rows
inside = np.asarray(mask) > 0
ys, xs = np.where(inside)
pix = np.stack([xs + 0.5, ys + 0.5], 1)
print(f'LIP_INNER hidden triangles near the seam: {len(hidden)} of {len(T)}')


def dense(R):
    return np.concatenate([np.linspace(a, b, 20, endpoint=False) for a, b in zip(R[:-1], R[1:])] + [R[-1:]])


dU, iU = cKDTree(dense(U)).query(pix); dL, iL = cKDTree(dense(L)).query(pix)
# which lip a texel belongs to: nearer the upper row than the lower -> the upper lip's inner side
def lip_colour(R, other):
    """The lip's colour just outside the hidden part, at the visible lip next to the row."""
    pts = dense(R); c = []
    centre = dense(other).mean(0)
    for x in pts[::4]:
        d = x - centre; d /= np.linalg.norm(d) + 1e-9
        for t in range(4, 60, 2):
            px_ = np.round(x + d * t).astype(int)
            if 0 <= px_[0] < W and 0 <= px_[1] < H and not inside[px_[1], px_[0]]:
                c.append(a[px_[1], px_[0]]); break
    return np.median(np.array(c), 0)


# the lips' own colour, from the middle of each lip (away from the seam and from the outer edge): the texels next to the rows
# are the dark band that showed as a red line once the lips stretched
Mlip = np.load(f'{O}/mouthfit/lip_mask.npy') > 0.5
if Mlip.shape != (H, W):
    Mlip = np.asarray(Image.fromarray(Mlip.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
ly, lx = np.where(Mlip & ~inside)
lp = np.stack([lx + 0.5, ly + 0.5], 1)
lU, _ = cKDTree(dense(U)).query(lp); lL, _ = cKDTree(dense(L)).query(lp)
upper_side = lU < lL
near_rows = np.minimum(lU, lL) < 80          # the lips' island only (the mask has texels elsewhere too)
ly, lx, lU, lL, upper_side = ly[near_rows], lx[near_rows], lU[near_rows], lL[near_rows], upper_side[near_rows]
body = lambda sel: np.median(a[ly[sel], lx[sel]], 0)
# the upper lip is only ~20 texels wide on this layout and all of it runs from the dark band to the skin, so it has no middle of
# its own: it takes the lower lip's middle, a shade darker (as the reference photos' upper lip is)
cL = body(~upper_side & (lL > BAND_L + 2) & (lL < BAND_L + 30))
cU = cL * np.array(UPPER_SHADE)
t = dU / (dU + dL + 1e-9)
col = (1 - t)[:, None] * cU + t[:, None] * cL
col *= (1 - DARK * np.sin(np.pi * t))[:, None]
new = a.copy(); new[ys, xs] = col
# the band next to each row, eased into the lip's colour (full at the row, none at BAND texels out); the fine lines of the
# lip are kept as the texel's lightness around its neighbourhood
from scipy.ndimage import gaussian_filter
lum = a.mean(2); detail = lum - gaussian_filter(lum, 2.5)
for sel, d, c, band in ((upper_side, lU, cU, BAND_U), (~upper_side, lL, cL, BAND_L)):
    m = sel & (d < band)
    w = (1 - d[m] / band) ** 0.7
    yy, xx = ly[m], lx[m]
    target = c[None, :] + 0.6 * detail[yy, xx][:, None]
    new[yy, xx] = (1 - w[:, None]) * a[yy, xx] + w[:, None] * target
# the upper lip darker toward the seam: in the portrait and in the input's render the upper
# lip's lightness falls by 15-20 L* from its top edge to the seam (it turns down and in); baked onto the base mesh it stayed
# nearly flat. Its texels are darkened by up to SEAM_SHADE at the row, easing out over SEAM_W texels (0 = off).
SEAM_SHADE, SEAM_W = float(os.environ.get('SEAM_SHADE', 0)), float(os.environ.get('SEAM_W', 14))
if SEAM_SHADE > 0:
    m = upper_side & (lU < SEAM_W)
    f = 1 - SEAM_SHADE * (1 - lU[m] / SEAM_W) ** 1.5
    new[ly[m], lx[m]] *= f[:, None]
    # and the inner side carries it on from the upper row (undarkened, the open mouth showed the
    # strip's lighter edge as a ragged line along the upper lip's rim, and eased out by the middle, a dark band across the open
    # upper lip on "oh"): darkest at the upper row, easing toward the lower one
    ti = dU / (dU + dL + 1e-9); k = ti < 1
    new[ys[k], xs[k]] *= (1 - SEAM_SHADE * (1 - ti[k]) ** float(os.environ.get('SEAM_IN', 0.7)))[:, None]
    print(f'LIP_INNER upper lip darkened toward the seam: {int(m.sum())} texels, x{1 - SEAM_SHADE:.2f} at the row; {int(k.sum())} inside')
print(f'LIP_INNER lip colours from the lips\' middles: upper {cU.round()}, lower {cL.round()}; bands {BAND_U:.0f} / {BAND_L:.0f} texels')
# feather the strip's edge over 3 texels so the rows don't show a seam
soft = np.asarray(mask.filter(ImageFilter.GaussianBlur(1.5))).astype(np.float32)[..., None] / 255
banded = new.copy(); banded[inside] = a[inside]          # the bands next to the rows (outside the strip), already eased in
blend = np.where(inside[..., None], new, banded)
blend = soft * blend + (1 - soft) * banded
# ---- past the corners: no lip, no line ----
# The painted lips ran on past each corner of the mouth as a thin red tail with a dark crease beside it, up and out (the closed
# mouth's "Whisper" ends; opened, they stayed on the skin). Past the corner (where the seam rows meet), the texels that are
# lip, redder or darker than the skin round them are painted the skin's colour (from a ring further out), its fine lightness kept,
# the edge feathered; the corner itself keeps 2 texels.
import cv2
blend = np.clip(blend, 0, 255)
lab = cv2.cvtColor(blend.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
hole = np.zeros((H, W), np.uint8); skin_rgb = {}
gy, gx = np.mgrid[0:H, 0:W]
for end in (0, -1):
    c = (U[end] + L[end]) / 2
    inner = np.vstack([U[end + 1:end + 5] if end == 0 else U[-5:-1], L[end + 1:end + 5] if end == 0 else L[-5:-1]]).mean(0)
    d = c - inner; d /= np.linalg.norm(d) + 1e-9
    rel = np.stack([gx + 0.5 - c[0], gy + 0.5 - c[1]], -1)
    t = rel @ d; r = np.linalg.norm(rel, axis=-1)
    zone = (t > 0) & (r < CORNER_R) & (t > r * np.cos(np.radians(CORNER_CONE)))   # past the corner, in a cone round its way out
    ring = (r > CORNER_R) & (r < CORNER_R + 15) & (t > 0) & ~Mlip
    skin = np.median(lab[ring], 0)
    skin_rgb[end] = np.median(blend[ring], 0)
    bad = zone & ((lab[..., 0] < skin[0] - 6) | ((lab[..., 1] > skin[1] + 4) & ~Mlip))   # the crease, and lip colour off the lips (the lips' own ends stay)
    hole |= bad.astype(np.uint8) * (1 if end == 0 else 2)
    print(f'LIP_INNER corner {"right" if end == 0 else "left"}: {bad.sum()} texels past it painted as the skin round it')
# the skin's own colour (inpainting from the edge pulled the lips' pink in), its fine lightness kept, the edge feathered
lum = blend.mean(2); fine = np.clip(lum - cv2.GaussianBlur(lum, (0, 0), 2.0), -6, 6)   # the old crease's edges must not come back as specks
for end, code in ((0, 1), (-1, 2)):
    m = cv2.dilate((hole == code).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32)
    w = cv2.GaussianBlur(m, (0, 0), 3.0)[..., None]   # a wider feather: a narrow one left grey rings round the corner
    target = skin_rgb[end][None, None, :] + 0.6 * fine[..., None]
    blend = (1 - w) * blend + w * target
# the last ~2 mm of lip before each corner fades into the skin: the painted lips ran at full colour to a thin point (a beak);
# in the photos the lip colour thins out before the corner and only a small shadow is left there
for end in (0, -1):
    c = (U[end] + L[end]) / 2
    inner = np.vstack([U[end + 1:end + 5] if end == 0 else U[-5:-1], L[end + 1:end + 5] if end == 0 else L[-5:-1]]).mean(0)
    d = c - inner; d /= np.linalg.norm(d) + 1e-9
    rel = np.stack([gx + 0.5 - c[0], gy + 0.5 - c[1]], -1)
    t = rel @ d; r = np.linalg.norm(rel, axis=-1)
    zone = (t > -CORNER_FADE) & (r < CORNER_FADE * 1.6)   # not limited to the painted mask: its edge is ragged at the tip
    w = np.clip((t + CORNER_FADE) / CORNER_FADE, 0, 1) * np.clip(1.6 - r / CORNER_FADE, 0, 1)
    w = cv2.GaussianBlur((w * w * (3 - 2 * w)).astype(np.float32), (0, 0), 1.5)[..., None]
    target = skin_rgb[end][None, None, :] + 0.6 * fine[..., None]
    blend = np.where(zone[..., None], (1 - w) * blend + w * target, blend)
# ---- the mouth's lining at the corners: the open mouth's corners showed a dark crimson point, sticking out on "o".
# It was not the lips: the lining of the mouth (its own UV island, red and black) comes up to each corner, and there its texels
# are dark crimson patches. The lining's triangles within POCKET mm of a corner (in the rest shape) are painted the lips' inner
# colour a shade darker, fading out with the distance, the texture's fine lightness kept.
cU3 = np.array([seamU[np.argmin(seamU[:, 0])], seamU[np.argmax(seamU[:, 0])]]); cL3 = np.array([seamL[np.argmin(seamL[:, 0])], seamL[np.argmax(seamL[:, 0])]])
corners3 = (cU3 + cL3) / 2
Tall = tri; cen = P[Tall].mean(1); uvc = UV[Tall].mean(1) * [W, H]
dc = np.min(np.linalg.norm(cen[:, None, :] - corners3[None], axis=2), 1)
lining = (dc < POCKET) & (rowtree.query(uvc)[0] > 60)          # off the lips' island: the lining's copy
wmap = Image.new('F', (W, H), 0.0); dw = ImageDraw.Draw(wmap)
for k in np.where(lining)[0][np.argsort(-dc[lining])]:            # nearer ones last, so they win
    dw.polygon([tuple(q) for q in UV[Tall[k]] * [W, H]], fill=float(np.clip(1.4 - dc[k] / POCKET * 1.4, 0, 1)))
wl = cv2.GaussianBlur(np.asarray(wmap, np.float32), (0, 0), 2.0)[..., None]
pocket = cU * POCKET_SHADE
blend = (1 - wl) * blend + wl * (pocket[None, None, :] + 0.6 * fine[..., None])
print(f'LIP_INNER mouth lining at the corners: {int(lining.sum())} triangles painted lip colour x{POCKET_SHADE}')
# the corner itself: a small soft shadow where the lips meet (the photos' corners have one; with the tails gone it had none)
for end in (0, -1):
    c = (U[end] + L[end]) / 2
    r2 = (gx + 0.5 - c[0]) ** 2 + (gy + 0.5 - c[1]) ** 2
    blend *= (1 - CORNER_SHADE * np.exp(-r2 / (2 * CORNER_SHADOW_R ** 2)))[..., None]
if os.environ.get('DEBUG_NPZ'):
    np.savez(os.environ['DEBUG_NPZ'], U=U, L=L, inside=inside, hole=hole, Mlip=Mlip, W=W, H=H)
out_im = Image.fromarray(np.clip(blend + 0.5, 0, 255).astype(np.uint8), 'RGB')
if mode == 'RGBA':
    out_im.putalpha(im.getchannel('A'))
buf = io.BytesIO(); out_im.save(buf, 'PNG')
views[g['images'][img_i]['bufferView']] = bytearray(buf.getvalue())
print(f'LIP_INNER painted {inside.sum()} texels inside')

out_bin = bytearray()
for v, data in zip(g['bufferViews'], views):
    out_bin += b'\0' * (-len(out_bin) % 4)
    v['byteOffset'] = len(out_bin); v['byteLength'] = len(data); out_bin += data
out_bin += b'\0' * (-len(out_bin) % 4)
g['buffers'][0]['byteLength'] = len(out_bin)
js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
open(dst, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(out_bin)) + struct.pack('<I', len(js)) + b'JSON' + js
                      + struct.pack('<I', len(out_bin)) + b'BIN\0' + out_bin)
