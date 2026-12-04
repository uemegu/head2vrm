"""A highlight baked into the input's skin painted out of a finished VRM (SHINE_CLEAN in face.env: "x,y,rx,ry,dx,dy ..." in the
texels of the body's skin image, rows from the top; an ellipse x,y,rx,ry over the shine, and the offset dx,dy to a clean patch
of skin next to it). Inside the ellipse the broad colour is filled in from the skin around it, and the pores' fine detail is
taken from the clean patch; the edge is feathered. Nothing outside the ellipse's feather changes.
Why: input had painted a pale shine with ripples on the middle of the chin, not in the portrait; under
the duet's light from below it read as a grey-white patch.
python shine_clean.py IN.vrm OUT.vrm "x,y,rx,ry,dx,dy ..." """
import io
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'look'))
import glb_tex

src, dst, spec = sys.argv[1:4]
j, b = glb_tex.load(src)
mat = next(m for m in j['materials'] if m.get('name') == 'Human.body')
name = j['images'][j['textures'][mat['pbrMetallicRoughness']['baseColorTexture']['index']]['source']]['name']
im = Image.open(io.BytesIO(glb_tex.image(j, b, name))).convert('RGB')
a = np.asarray(im, np.float32).copy()
for item in spec.split():
    x, y, rx, ry, dx, dy = (int(v) for v in item.split(','))
    m = 2 * max(rx, ry)
    assert m <= min(x, y, x + dx, y + dy) and max(x, y, x + dx, y + dy) + m <= len(a), 'the window leaves the image'
    win = (slice(y - m, y + m), slice(x - m, x + m))
    tile = a[win].copy()
    yy, xx = np.mgrid[-m:m, -m:m].astype(np.float32)
    r = np.hypot(xx / rx, yy / ry)
    # the broad colour: a smooth quadratic surface fitted to the skin in the ring round the ellipse (it carries the chin's own
    # shading across: darker toward the lip, lighter toward the tip; a fill from the ring's edge alone left a darker oval)
    base = ndimage.gaussian_filter(tile, (3, 3, 0))
    u, v = xx / rx, yy / ry
    terms = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], -1)
    ring = (r >= 1.15) & (r < 1.75)
    keep = np.ones(int(ring.sum()), bool)
    A_, B_ = terms[ring], base[ring]
    for _ in range(4):   # the ring's outliers (the lip's shadow, a crease) weigh nothing
        coef = np.linalg.lstsq(A_[keep], B_[keep], rcond=None)[0]
        err = np.linalg.norm(A_ @ coef - B_, axis=1)
        keep = err < 2.0 * np.median(err)
    fill = terms @ coef
    # toward the ellipse's edge the fill meets the skin's own broad colour, so that no step is left
    t_ = np.clip((r - 0.7) / 0.48, 0, 1)[..., None]
    fill = fill + (base - fill) * (t_ * t_ * (3 - 2 * t_)) * (r < 1.3)[..., None]
    clean = a[y + dy - m:y + dy + m, x + dx - m:x + dx + m]
    detail = clean - ndimage.gaussian_filter(clean, (3, 3, 0))
    new = fill + detail
    w = np.clip((1.30 - r) / 0.36, 0, 1)
    w = (w * w * (3 - 2 * w))[..., None]
    before = tile[r < 0.5].mean(0)
    a[win] = tile * (1 - w) + new * w
    print('SHINE_CLEAN at %d,%d (%d x %d): the middle %s -> %s, the ring %s' % (x, y, 2 * rx, 2 * ry, before.round().astype(int).tolist(),
          a[win][r < 0.5].mean(0).round().astype(int).tolist(), tile[(r >= 1.2) & (r < 1.5)].mean(0).round().astype(int).tolist()))
buf = io.BytesIO()
Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8), 'RGB').save(buf, 'PNG')
glb_tex.save(dst, j, b, {name: buf.getvalue()})
