"""The skin-coloured scraps in an input hair texture (bits of face/ears baked into the hair part) -> hair.
python hair_skin_out.py IN.glb OUT.glb [CHECK.jpg]
Skin: warm (R-B > 28, R > 60) or shaded skin ((R-B) > 0.28 R, R > 32); grown 3 px. Filled with hair from the nearest unmasked pixel along
a few offsets (keeps the strand texture), then darkened toward the hair's median so no bright copy stands out."""
import io, sys
import numpy as np
from PIL import Image
from scipy import ndimage
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__file__), '..', 'look'))
import glb_tex
src, dst = sys.argv[1:3]
j, b = glb_tex.load(src)
name = j['images'][0]['name']
im = np.asarray(Image.open(io.BytesIO(glb_tex.image(j, b, name))).convert('RGB')).astype(np.float32)
R, G, B = im[..., 0], im[..., 1], im[..., 2]
# skin = warm AND smooth (no strands: the local spread of brightness over 9 px under SMOOTH) AND in pieces, not threads (an opening of
# OPEN px). the input's "Remove Lighting" hair is brown with warm highlights, and the warm test alone took 44% of the
# texture (every highlight) and painted the strands flat
import os
def _lab(c):   # sRGB 0..255 -> Lab (D65)
    c = np.asarray(c, np.float64) / 255
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = c @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]]) / [0.9505, 1.0, 1.089]
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


# SKIN_RGB and HAIR_RGB ("r,g,b": the face's skin and the hair, measured on the parts): skin is a texel nearer the skin's colour
# than the hair's and within SKIN_DE of it. The warm test alone took a brown hair's own texels (R - B 45) for skin
def _by_colour(rgb):
    s, h = (os.environ.get(k) for k in ('SKIN_RGB', 'HAIR_RGB'))
    if not (s and h):
        return None
    lab = _lab(rgb); ds = np.linalg.norm(lab - _lab([float(x) for x in s.split(',')]), axis=-1)
    dh = np.linalg.norm(lab - _lab([float(x) for x in h.split(',')]), axis=-1)
    return (ds < dh) & (ds < float(os.environ.get('SKIN_DE', 25)))


L = im.mean(2); mu = ndimage.uniform_filter(L, 9); sd = np.sqrt(np.maximum(ndimage.uniform_filter(L * L, 9) - mu * mu, 0))
skin = ((R - B > 28) & (R > 60)) & (sd < float(os.environ.get('SMOOTH', 9)))
bc = _by_colour(im)
if bc is not None:
    skin = bc & (sd < float(os.environ.get('SMOOTH', 9)))
skin = ndimage.binary_opening(skin, iterations=int(os.environ.get('OPEN', 2)))
# SKIN_AREA (in 1e-4 of the texture): only skin patches at least this large are painted over (as hair_cut.py's CUT_AREA). A bob's
# lit bangs passed the colour test in small patches, and filling them from other charts left the strips mottled. 0: every patch
SKIN_AREA = float(os.environ.get('SKIN_AREA', 0)) * 1e-4
if SKIN_AREA > 0:
    lab_, _ = ndimage.label(skin); size = np.bincount(lab_.ravel()); size[0] = 0
    big = size >= SKIN_AREA * skin.size
    print('HAIR_SKIN_OUT patches', int((size > 0).sum()), 'under SKIN_AREA left', int(((size > 0) & ~big).sum()))
    skin = big[lab_]
mask = ndimage.binary_dilation(skin, iterations=3)
if os.environ.get('KEEP_SKIN') == '1':   # the skin left as the input model painted it, only the charts' rims filled (below)
    skin = np.zeros_like(skin); mask = np.zeros_like(mask)
hair = ~mask & (im.max(2) > 8)          # not the black padding between islands
print('HAIR_SKIN_OUT skin px', int(skin.sum()), 'masked', int(mask.sum()), f'{mask.mean()*100:.1f}%')
out = im.copy()
todo = mask.copy()
H, W = mask.shape
for r in (24, 48, 96, 160, 256, 400):
    for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        dy, dx = int(round(r * np.sin(ang))), int(round(r * np.cos(ang)))
        ys, xs = np.nonzero(todo)
        y2, x2 = np.clip(ys + dy, 0, H - 1), np.clip(xs + dx, 0, W - 1)
        ok = hair[y2, x2]
        out[ys[ok], xs[ok]] = im[y2[ok], x2[ok]]
        todo[ys[ok], xs[ok]] = False
    if not todo.any(): break
med = np.median(im[hair], axis=0)
out[todo] = med
print('HAIR_SKIN_OUT left to median', int(todo.sum()), 'hair median', med.round(1))
# soften the patch edges
soft = ndimage.gaussian_filter(mask.astype(np.float32), 1.5)[..., None]
res = im * (1 - soft) + out * soft
res = np.where(mask[..., None], out, res)
# the charts' rims: the input's hair atlas bleeds skin and black into the last few texels of each chart, and the seams
# of the hair shell showed them as thin brown lines across the back of the head. RIM texels in from each chart's edge take the
# colour of the nearest texel inside, and the space between charts takes it too (bilinear reads and mipmaps stay hair)
RIM = int(os.environ.get('RIM', 3))
if RIM > 0:
    inside = ndimage.binary_erosion(im.max(2) > 8, iterations=RIM)
    dist, idx = ndimage.distance_transform_edt(~inside, return_indices=True)
    # a chart thinner than the rims (a bang's strip a few texels wide) has no inside of its own: its texels stay, else the
    # nearest inside is another chart's and the strip came out mottled
    chart = im.max(2) > 8
    fill = ~inside & (~chart | (dist <= RIM + 1.5))
    res = np.where(fill[..., None], res[idx[0], idx[1]], res)
    print('HAIR_SKIN_OUT chart rims of %d px and the gaps filled from inside' % RIM)
buf = io.BytesIO(); Image.fromarray(res.clip(0, 255).astype(np.uint8)).save(buf, 'PNG')
glb_tex.save(dst, j, b, {name: buf.getvalue()})
if len(sys.argv) > 3:
    a = Image.fromarray(im.astype(np.uint8)).resize((1024, 1024)); c = Image.fromarray(res.clip(0, 255).astype(np.uint8)).resize((1024, 1024))
    m = Image.fromarray((mask * 255).astype(np.uint8)).resize((1024, 1024)).convert('RGB')
    S = Image.new('RGB', (3072, 1024)); S.paste(a, (0, 0)); S.paste(m, (1024, 0)); S.paste(c, (2048, 0)); S.save(sys.argv[3], quality=88)
