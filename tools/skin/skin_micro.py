"""Skin micro-structure made by rule, baked into a VRM's own skin maps (no viewer-side shader, so any app shows it).

  uv run --no-project --with numpy --with pillow --with scipy python skin_micro.py in.vrm out.vrm [--seed 1] [--debug dir]

What it makes, for the head's texels of the body material (material 0, `Human.body`):
  height [mm]  primary furrows (the polygon net of skin), pores as pits, fine grain. Evaluated in 3D at each texel's
               position on the face, so the pattern has one scale everywhere and no seams (UV stretch does not matter).
  normal map   from the height, in tangent space (added to the material: it had none)
  roughness    the existing map, rougher in the pits, with fine variation
  base colour  the existing map, darker and a touch redder in the pits (what a photo shows of them), plus a faint
               blotchiness of blood and pigment at 2-12 mm
Regions (nose, cheeks, forehead, lids, lips, brows) come from the eyeballs' positions and the map's own colours.

The way of building it (pores as a point set, furrows as the net between them, per-region density) follows the
procedural micro-detail used in film work (Weta's patents US 11055911 / 11461968) and the measured look of
Graham et al. 2013; the numbers here are chosen for a 4096 map at about 0.15-0.25 mm per texel, where a real pore
(0.05-0.2 mm) cannot be drawn: features are widened to 2-3 texels and kept shallow.
"""
import io, sys, argparse, time
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import glb

Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser()
ap.add_argument('src'); ap.add_argument('dst')
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--debug', default='')
ap.add_argument('--relief', type=float, default=1.0, help='depth of furrows and pores (1 = default)')
ap.add_argument('--cavity', type=float, default=1.0, help='how much the pits darken the colour')
ap.add_argument('--mottle', type=float, default=1.0, help='blood / pigment blotchiness')
ap.add_argument('--blood', type=float, default=1.0, help='the blood part of the blotchiness')
ap.add_argument('--pigm', type=float, default=1.0, help='the pigment part of the blotchiness')
ap.add_argument('--rough', type=float, default=1.0, help='roughness variation')
ap.add_argument('--dots', type=float, default=0.0, help='pores as small dark dots in the colour (what a photo at 0.2-0.3 mm per pixel shows of them)')
ap.add_argument('--lines', type=float, default=0.0, help='the furrow net as thin darker lines in the colour')
ap.add_argument('--bumps', type=float, default=0.0, help='small pale specks in the colour')
ap.add_argument('--grain', type=float, default=0.0, help='fine brightness grain in the colour (about 0.3 mm)')
ap.add_argument('--dot_keep', type=float, default=1.0); ap.add_argument('--dot_rad', type=float, default=1.0)
ap.add_argument('--line_w', type=float, default=0.10); ap.add_argument('--bump_keep', type=float, default=0.6); ap.add_argument('--bump_rad', type=float, default=1.0)
ap.add_argument('--fit', default='', help='ref/fit-cheekL.json,fit-cheekR.json,fit-forehead.json: the fine colour settings per place, blended over the face')
ap.add_argument('--rims', type=float, default=0.0, help='a paler rim along the lines')
ap.add_argument('--face', type=int, default=0, help='give the face its own maps of this size (a second material), e.g. 4096')
A = ap.parse_args()
t0 = time.time()
log = lambda *a: print(f'[{time.time() - t0:5.1f}s]', *a, flush=True)

j, bin_ = glb.load(A.src)
mat = next(k for k, m in enumerate(j['materials']) if m['name'] == 'Human.body')
M = j['materials'][mat]; pbr = M['pbrMetallicRoughness']
img_of = lambda tex: j['textures'][tex['index']]['source']
base_i = img_of(pbr['baseColorTexture']); rough_i = img_of(pbr['metallicRoughnessTexture'])
base = np.asarray(Image.open(io.BytesIO(glb.image_bytes(j, bin_, base_i))).convert('RGB'), np.float32) / 255
rough_im = Image.open(io.BytesIO(glb.image_bytes(j, bin_, rough_i))).convert('RGB')
H, W = base.shape[:2]
prim = next(p for me in j['meshes'] for p in me['primitives'] if p['material'] == mat)
P = glb.accessor(j, bin_, prim['attributes']['POSITION']).astype(np.float64)
UV = glb.accessor(j, bin_, prim['attributes']['TEXCOORD_0']).astype(np.float64)
F = glb.accessor(j, bin_, prim['indices']).reshape(-1, 3).astype(np.int64)

# --- the face's frame: origin between the eyeballs, unit = the distance between them ---------------------------------
eye = next(p for me in j['meshes'] if 'high-poly' in me['name'] for p in me['primitives'])
E = glb.accessor(j, bin_, eye['attributes']['POSITION']).astype(np.float64)
eL, eR = E[E[:, 0] > E[:, 0].mean()].mean(0), E[E[:, 0] <= E[:, 0].mean()].mean(0)
ipd = np.linalg.norm(eL - eR); mid = (eL + eR) / 2
head = P[:, 1] > mid[1] - 2.9 * ipd                       # head and the top of the neck
zs = np.sign(mid[2] - P[head][:, 2].mean())               # which way the face looks
log(f'ipd {ipd * 1000:.1f} mm, face looks {"+" if zs > 0 else "-"}z, map {W}x{H}')

from cells import *
S = A.seed * 101


def make(UV, F, base, rough_im, fine):
    """The three maps for the triangles F laid out by UV on `base`. fine: the texel is small enough for features at their real size."""
    H, W = base.shape[:2]
    # --- rasterise the head's triangles into the map: position per texel, and the size of a texel on the surface ---------
    pos = np.zeros((H, W, 3), np.float32); cover = np.zeros((H, W), bool)
    su = np.zeros((H, W), np.float32); sv = np.zeros((H, W), np.float32)   # mm on the surface per texel step in x / y
    px = UV * [W, H] - 0.5                                    # glTF: v = 0 is the image's top row
    for f in F:
        a, b, c = px[f]; A3, B3, C3 = P[f]
        x0, x1 = int(np.floor(min(a[0], b[0], c[0]))) - 1, int(np.ceil(max(a[0], b[0], c[0]))) + 1
        y0, y1 = int(np.floor(min(a[1], b[1], c[1]))) - 1, int(np.ceil(max(a[1], b[1], c[1]))) + 1
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
        if x1 < x0 or y1 < y0: continue
        det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(det) < 1e-9: continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        w1 = ((X - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (Y - a[1])) / det
        w2 = ((b[0] - a[0]) * (Y - a[1]) - (X - a[0]) * (b[1] - a[1])) / det
        w0 = 1 - w1 - w2
        e = 0.6 / max(np.sqrt(abs(det)), 1.0)                 # a little past the edges, so neighbours' texels overlap
        ins = (w0 >= -e) & (w1 >= -e) & (w2 >= -e)
        if not ins.any(): continue
        q = w0[ins, None] * A3 + w1[ins, None] * B3 + w2[ins, None] * C3
        ys, xs = Y[ins], X[ins]
        pos[ys, xs] = q; cover[ys, xs] = True
        # dP/dx, dP/dy of the map (constant on a triangle)
        dpx = ((B3 - A3) * (c[1] - a[1]) - (C3 - A3) * (b[1] - a[1])) / det
        dpy = ((C3 - A3) * (b[0] - a[0]) - (B3 - A3) * (c[0] - a[0])) / det
        su[ys, xs] = np.linalg.norm(dpx) * 1000; sv[ys, xs] = np.linalg.norm(dpy) * 1000
    ys, xs = np.nonzero(cover)
    N = len(ys)
    log(f'{N / 1e6:.2f} M texels on the head; a texel is {np.median(su[cover]):.3f} mm (median)')

    p = pos[ys, xs].astype(np.float32) * 1000                 # mm
    rel = (pos[ys, xs] - mid.astype(np.float32)) / ipd
    u, v, w = rel[:, 0], rel[:, 1], rel[:, 2] * zs
    au = np.abs(u)
    def sm(a, b, x):                                          # smoothstep, either direction
        t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
    front = sm(-0.9, -0.3, w)                                 # not the back of the head
    nose = sm(0.42, 0.20, au) * sm(-1.02, -0.82, v) * sm(0.30, 0.05, v) * front
    cheek = sm(0.24, 0.46, au) * sm(1.30, 0.95, au) * sm(-1.30, -1.0, v) * sm(-0.12, -0.36, v) * front
    forehead = sm(0.32, 0.52, v) * sm(1.25, 1.0, v) * front
    lid = sm(0.50, 0.30, np.hypot(au - 0.5, v * 1.25)) * front
    chin = sm(-1.25, -1.5, v) * sm(0.75, 0.45, au) * front
    rgb = base[ys, xs]
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    # the skin's own tone near each texel (blurred, large): brows, lashes, hairline, nostrils are darker than it; lips redder
    tu, tv = np.median(su[cover]), np.median(sv[cover])       # a texel's size along the map's x / y [mm]
    low = lambda im, s: ndi.zoom(ndi.gaussian_filter(ndi.zoom(im, 1 / 8, order=1), (s * 0.19 / tv / 8, s * 0.19 / tu / 8)), 8, order=1)[:H, :W]   # s: in texels of the 4096 body map (0.19 mm)
    lum_im = base @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    cov_f = low(cover.astype(np.float32), 40) + 1e-4
    lum_lo = (low(lum_im * cover, 40) / cov_f)[ys, xs]
    dark = sm(0.86, 0.66, lum / np.maximum(lum_lo, 1e-3))     # 1 on brows, lashes, hair, nostrils
    red = (rgb[:, 0] - rgb[:, 1]) / np.maximum(rgb[:, 0], 1e-3)
    red_lo = (low(((base[..., 0] - base[..., 1]) / np.maximum(base[..., 0], 1e-3)) * cover, 40) / cov_f)[ys, xs]
    lips = sm(0.03, 0.09, red - red_lo) * sm(0.60, 0.40, au) * sm(-1.62, -1.45, v) * sm(-0.82, -0.98, v) * front
    skin = (1 - dark) * (1 - lips)
    log('regions done')

    # --- height [mm] -----------------------------------------------------------------------------------------------------
    # furrows: the net between cells about 0.8 mm across; on the forehead the cells are longer across the face
    f1, f2, _, _ = worley(p / (NET if fine else 0.72), S + 1)
    net = np.exp(-((f2 - f1) / 0.16) ** 2)
    pf = p.copy(); pf[:, 1] *= 1.9
    g1, g2, _, _ = worley(pf / (NET_FH if fine else 1.0), S + 2)
    net_fh = np.exp(-((g2 - g1) / 0.15) ** 2)
    h1, h2, _, _ = worley(p / (NET_LID if fine else 0.55), S + 3)                    # the lids' finer net
    net_lid = np.exp(-((h2 - h1) / 0.2) ** 2)
    furrow = (net * (1 - forehead) + net_fh * forehead) * (1 - lid) + net_lid * lid
    brk = net_break(p, S + 41) if fine else 1.0             # the face map: the net comes and goes, so no closed, even cells
    furrow = furrow * brk
    furrow_depth = (0.030 + 0.010 * cheek + 0.006 * forehead - 0.012 * lid) * skin * (0.6 if fine else 1)   # smaller cells are shallower
    log('furrows done')
    # pores: one site per cell of 1.25 mm (0.95 on the nose), not every cell has one; wider and deeper on the nose and the cheeks beside it
    RAW = {}
    def pores(cell, salt, keep):
        d, _, r1, r2 = worley(p / cell, salt)
        RAW[salt] = (d, r1, r2)
        rad = (0.13 + 0.09 * r2) * (0.6 if fine else 1)                               # in cells
        return np.where(r1 < keep, np.exp(-(d / rad) ** 2) * (0.6 + 0.4 * r2), 0)
    pore = pores(1.25, S + 5, 0.75) * (1 - nose) + pores(0.95, S + 6, 0.9) * nose
    near_nose = sm(0.95, 0.35, au) * sm(-1.15, -0.9, v) * sm(-0.1, -0.35, v)
    pore_depth = (0.022 + 0.055 * nose + 0.040 * cheek * near_nose + 0.016 * cheek + 0.020 * forehead + 0.014 * chin) * skin * (1 - lid) * front
    grain = fbm(p / 0.5, S + 9, 3)
    height = -(furrow * furrow_depth + pore * pore_depth) * A.relief + 0.010 * grain * skin * A.relief
    log('pores done')

    hm = np.zeros((H, W), np.float32); hm[ys, xs] = height
    # --- normal map ------------------------------------------------------------------------------------------------------
    # slopes along the map's x and y, in mm of height per mm of surface; differences only between covered texels
    def diff(axis):
        a = np.roll(hm, -1, axis); b = np.roll(hm, 1, axis)
        ca = np.roll(cover, -1, axis); cb = np.roll(cover, 1, axis)
        d = np.where(ca & cb, (a - b) / 2, np.where(ca, a - hm, np.where(cb, hm - b, 0)))
        return np.where(cover, d, 0)
    sx = diff(1) / np.maximum(su, 1e-3); sy = diff(0) / np.maximum(sv, 1e-3)
    # an island's edge: the texel sizes there belong to one triangle, the height step may cross to another island's texel
    sx = np.clip(sx, -1.2, 1.2); sy = np.clip(sy, -1.2, 1.2)
    # glTF: +X = right in the image, +Y = up in the image (the image's y runs down, hence the sign)
    k = 1.0 if fine else 0.75
    nx, ny, nz = -sx * k, sy * k, np.ones_like(sx)   # a little under the true slope: at this texel size the features are wider than real ones
    ln = np.sqrt(nx * nx + ny * ny + 1)
    nmap = np.stack([nx / ln, ny / ln, nz / ln], -1) * 0.5 + 0.5
    log(f'normal map: slope rms {np.sqrt((sx[cover] ** 2 + sy[cover] ** 2).mean()):.3f}')

    # --- roughness -------------------------------------------------------------------------------------------------------
    rough = np.asarray(rough_im.resize((W, H), Image.BICUBIC), np.float32) / 255
    pit = np.zeros((H, W), np.float32); pit[ys, xs] = np.clip((0.5 * furrow * furrow_depth + pore * pore_depth) / 0.06, 0, 1)
    pit_soft = ndi.gaussian_filter(pit, (max(0.13 / tv, 0.5), max(0.13 / tu, 0.5)) if fine else 0.7)
    var = np.zeros((H, W), np.float32); var[ys, xs] = fbm(p / 2.2, S + 11, 3) * skin
    rough[..., 1] = np.clip(rough[..., 1] + A.rough * (0.20 * (pit_soft - pit_soft[cover].mean()) * cover + 0.16 * var), 0.04, 1)   # around the map's own level: the face's overall gloss stays

    # --- base colour -----------------------------------------------------------------------------------------------------
    out = base.copy()
    # the settings of the fine colour: one set, or one per place (left cheek, right cheek, forehead as the photo shows them) blended
    KEYS = ('dots', 'dot_keep', 'dot_rad', 'lines', 'line_w', 'bumps', 'bump_keep', 'bump_rad', 'grain', 'cavity', 'blood', 'pigm', 'rims')
    Fp = {k: getattr(A, k) for k in KEYS}
    if A.fit and fine:
        import json
        L_, R_, H_ = [json.load(open(f)) for f in A.fit.split(',')]
        left = sm(0.12, -0.12, u)                             # the picture's left = -x
        Fp = {k: forehead * H_.get(k, 0) + (1 - forehead) * (left * L_.get(k, 0) + (1 - left) * R_.get(k, 0)) for k in KEYS}
    def img(x):
        if np.ndim(x) == 0: return x
        a = np.zeros((H, W), np.float32); a[ys, xs] = x; return a
    cav = pit_soft * img(Fp['cavity'])
    # a pit is seen darker, and what light comes back out of it has passed more skin: redder
    out *= 1 - cav[..., None] * np.array([0.07, 0.11, 0.12], np.float32)
    # blood and pigment, in patches from 2 to 12 mm: more blood = less green and blue; more pigment = darker, yellower
    blood = (0.3 * fbm(p / 9.0, S + 21, 4) + 0.5 * fbm(p / 2.5, S + 22, 3)) * skin * front
    pigm = (0.3 * fbm(p / 6.0, S + 23, 4) + 0.6 * fbm(p / 1.6, S + 24, 2)) * skin * front
    bm = np.zeros((H, W), np.float32); bm[ys, xs] = blood * A.mottle * Fp['blood']
    pm = np.zeros((H, W), np.float32); pm[ys, xs] = pigm * A.mottle * Fp['pigm']
    out *= np.exp(-bm[..., None] * np.array([0.01, 0.08, 0.065], np.float32)) * np.exp(-pm[..., None] * np.array([0.04, 0.055, 0.08], np.float32))
    # what the photo shows below half a millimetre (photo_stats.py, fit_photo.py): sharp, small, mostly brightness
    if A.dots or A.lines or A.bumps or A.grain or (A.fit and fine):
        wd = np.clip(pore_depth / 0.04, 0, 1)
        dot = (dot_shape(*RAW[S + 5], 0.75, Fp['dot_keep'], Fp['dot_rad']) * (1 - nose) + dot_shape(*RAW[S + 6], 0.9, Fp['dot_keep'], Fp['dot_rad']) * nose) * wd
        line = ((line_shape(f1, f2, Fp['line_w']) * (1 - forehead) + line_shape(g1, g2, Fp['line_w']) * forehead) * (1 - lid) + net_lid * lid) * brk * skin * front
        rim = (rim_shape(f1, f2, Fp['line_w']) * (1 - forehead) + rim_shape(g1, g2, Fp['line_w']) * forehead) * (1 - lid) * brk * skin * front
        bd, _, b1, b2 = worley(p / 0.9, S + 31)
        bump = bump_shape(bd, b1, b2, Fp['bump_keep'], Fp['bump_rad']) * skin * front * (1 - lid)
        fd = np.zeros((H, W, 3), np.float32)
        fd[ys, xs] = fine_log(dot, line, bump, fbm(p / 0.35, S + 33, 2) * skin, with_mods(Fp, fine_mods(p, S)), rim)
        out *= np.exp(fd)
    out = np.clip(out, 0, 1)
    log('maps done')

    return out, rough, nmap, cover, np.median(su[cover])


def png(a):
    b = io.BytesIO(); Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8), 'RGB').save(b, 'PNG', compress_level=6); return b.getvalue()

rough_full = rough_im.resize((W, H), Image.BICUBIC)
headF = head[F].all(1)
if not A.face:
    out, rough, nmap, _, t = make(UV, F[headF], base, rough_full, False)
    M['normalTexture'] = {'index': len(j['textures']), 'scale': 1.0}
    j['textures'].append({'sampler': j['textures'][pbr['baseColorTexture']['index']].get('sampler', 0), 'source': len(j['images'])})
    glb.save(A.dst, j, bin_, replace={base_i: png(out), rough_i: png(rough)}, add=[('skin_micro_normal', png(nmap))])
    log('wrote', A.dst); sys.exit()

# --- the face on its own maps: a second primitive of the same mesh (same vertices, its own indices, UVs and material) ----
from face_sel import face_tris
import copy
face, _, _, _ = face_tris(j, bin_, prim, base)
cv = UV[F].mean(1)[:, 1]
ears = UV[np.unique(F[face & (np.abs(P[F].mean(1)[:, 0] - mid[0]) > 1.05 * ipd)])][:, 1]     # the ears' span in v; past it are the strips of the nape
face &= (cv > ears.min() - 0.004) & (cv < ears.max() + 0.004)
fv = np.unique(F[face]); lo, hi = UV[fv].min(0), UV[fv].max(0)
pad = (hi - lo) * 12 / A.face; lo -= pad; hi += pad        # 12 texels of margin around the island
UV2 = (UV - lo) / (hi - lo)
box = (lo[0] * W, lo[1] * H, hi[0] * W, hi[1] * H)
fbase = np.asarray(Image.fromarray((base * 255 + 0.5).astype(np.uint8)).resize((A.face, A.face), Image.BICUBIC, box=box), np.float32) / 255
frough = rough_full.resize((A.face, A.face), Image.BICUBIC, box=box)
log(f'face: {face.sum()} triangles, uv box {lo.round(4)} - {hi.round(4)}')
out, rough, nmap, _, t = make(UV, F[headF & ~face], base, rough_full, False)
fout, frough, fnmap, _, ft = make(UV2, F[face], fbase, frough, True)
log(f'texel: body map {t:.3f} mm, face map {ft:.3f} mm')

def add_view(data):
    global bin_
    b = bytes(bin_); b += b'\0' * (-len(b) % 4)
    j['bufferViews'].append({'buffer': 0, 'byteOffset': len(b), 'byteLength': len(data)}); bin_ = b + data
    return len(j['bufferViews']) - 1
def add_acc(arr, typ, ctype, minmax=False):
    a = {'bufferView': add_view(arr.tobytes()), 'componentType': ctype, 'count': len(arr), 'type': typ}
    if minmax: a['min'] = arr.min(0).tolist(); a['max'] = arr.max(0).tolist()
    j['accessors'].append(a); return len(j['accessors']) - 1
mesh = next(me for me in j['meshes'] if prim in me['primitives'])
p2 = copy.deepcopy(prim)
prim['indices'] = add_acc(F[~face].astype(np.uint32).reshape(-1), 'SCALAR', 5125)
p2['indices'] = add_acc(F[face].astype(np.uint32).reshape(-1), 'SCALAR', 5125)
p2['attributes']['TEXCOORD_0'] = add_acc(UV2.astype(np.float32), 'VEC2', 5126)
smp = j['textures'][pbr['baseColorTexture']['index']].get('sampler', 0)
nt, ni = len(j['textures']), len(j['images'])
M2 = copy.deepcopy(M); M2['name'] = M['name']            # the same name: a viewer that treats the skin by its material's name treats both
M['normalTexture'] = {'index': nt, 'scale': 1.0}
M2['pbrMetallicRoughness']['baseColorTexture'] = {'index': nt + 1}
M2['pbrMetallicRoughness']['metallicRoughnessTexture'] = {'index': nt + 2}
M2['normalTexture'] = {'index': nt + 3, 'scale': 1.0}
j['textures'] += [{'sampler': smp, 'source': ni + k} for k in range(4)]
j['materials'].append(M2); p2['material'] = len(j['materials']) - 1
mesh['primitives'].append(p2)
glb.save(A.dst, j, bin_, replace={base_i: png(out), rough_i: png(rough)},
         add=[('skin_micro_normal', png(nmap)), ('face_colour', png(fout)), ('face_roughness', png(frough)), ('face_normal', png(fnmap))])
if A.debug:
    import os; os.makedirs(A.debug, exist_ok=True)
    Image.fromarray((fout * 255).astype(np.uint8)).resize((1024, 1024), Image.LANCZOS).save(f'{A.debug}/face_colour.jpg', quality=88)
    Image.fromarray((fnmap[1800:2600, 1800:2600] * 255).astype(np.uint8)).save(f'{A.debug}/face_normal_crop.png')
    Image.fromarray((fout[1800:2600, 1800:2600] * 255).astype(np.uint8)).save(f'{A.debug}/face_colour_crop.png')
log('wrote', A.dst)
