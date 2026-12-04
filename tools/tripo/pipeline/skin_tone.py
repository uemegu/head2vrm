"""The skin's colour curve on a finished VRM (SKIN_TONE in face.env, fitted by ../skin_tone_fit.py against the portrait):
per channel, in linear light, out = a * in^g, on the skin of the images of the body, the caruncles and the hair part (whose
rim carries the skin of the hairline). Dark texels (hair, the roots' paint, lashes) are left as they are, and so is anything
not warm (whites). Why: the input's colours came out red-orange against the portrait (the cheek 229,140,108
for 210,158,126), glaring beside another man in the same light.
python skin_tone.py IN.vrm OUT.vrm "aR,gR aG,gG aB,gB" [LIP_MASK.npy "aR,gR aG,gG aB,gB"]
(the lips, by their texel mask (mouthfit/lip_mask.npy, the body image's UVs), their own curve: with the skin's they went a pale pink) """
import io, sys, os
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'look'))
import glb_tex

src, dst, spec = sys.argv[1:4]
parse = lambda t: [tuple(float(v) for v in c.split(',')) for c in t.split()]
coef = parse(spec)
assert len(coef) == 3
lips = None
if len(sys.argv) > 5 and sys.argv[5]:
    from scipy import ndimage
    lips = (ndimage.gaussian_filter(np.load(sys.argv[4]).astype(np.float32), 3), parse(sys.argv[5]))
j, b = glb_tex.load(src)
names = []
for m in j['materials']:
    if m.get('name', '') in ('Human.body', 'caruncle_0', 'caruncle_1', 'tripo_hair'):
        t = m.get('pbrMetallicRoughness', {}).get('baseColorTexture')
        if t is not None:
            n = j['images'][j['textures'][t['index']]['source']]['name']
            if n not in names: names.append(n)
lin = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
srgb = lambda c: np.where(c <= 0.0031308, c * 12.92, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)
smooth = lambda e0, e1, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - e0) / (e1 - e0), 0, 1))
out = {}
for n in names:
    im = Image.open(io.BytesIO(glb_tex.image(j, b, n)))
    mode = 'RGBA' if im.mode in ('RGBA', 'LA', 'P') else 'RGB'
    a = np.asarray(im.convert(mode), np.float32) / 255
    rgb = a[..., :3]
    l = lin(rgb)
    lum = l @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    warm = (rgb[..., 0] - rgb[..., 2]) / np.maximum(rgb[..., 0], 1e-3)
    w = (smooth(0.012, 0.07, lum) * smooth(0.04, 0.18, warm))[..., None].astype(np.float32)
    new = np.stack([np.clip(coef[k][0] * l[..., k] ** coef[k][1], 0, 1) for k in range(3)], -1)
    toned = l + (new - l) * w
    if lips and 'skin' in n and lips[0].shape == lum.shape:
        mine = l + (np.stack([np.clip(lips[1][k][0] * l[..., k] ** lips[1][k][1], 0, 1) for k in range(3)], -1) - l) * w
        toned = toned + (mine - toned) * np.clip(lips[0], 0, 1)[..., None]
        print('SKIN_TONE the lips their own: %d texels' % int((lips[0] > 0.5).sum()))
    res = a.copy(); res[..., :3] = srgb(toned)
    buf = io.BytesIO(); Image.fromarray((res * 255 + 0.5).clip(0, 255).astype(np.uint8), mode).save(buf, 'PNG')
    out[n] = buf.getvalue()
    print('SKIN_TONE %s: %.0f%% of the texels recoloured' % (n, 100 * float((w > 0.5).mean())))
glb_tex.save(dst, j, b, out)
