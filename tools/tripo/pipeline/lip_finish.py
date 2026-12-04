"""The reference face's lip finish on any person's finished face VRM.

The lip part of the reference face's finish, with its fixed numbers for that one face (the seam's height Y = 1.24968, the corner at UV (3728, 2036)) taken from this
person's own seam rows instead. On the head's colour texture: fine vertical creases, a rose warmth inside the vermilion, a
contact shadow along the seam and a small one at each corner. On the roughness map: the lips 0.44, smoother (down to 0.27)
toward the seam, the creases a little rougher; the rest of the map as it was. The face material's (unused) clearcoat is dropped
as on the reference face.

usage: lip_finish.py IN.vrm OUT.vrm PERSON_OUT_DIR   (after lip_subdivide.py; texture only, the mesh is not touched)
"""
import io, json, os, struct, sys

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

src, dst, O = sys.argv[1:4]


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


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
V = acc(p['attributes']['POSITION'], 3).astype(np.float64)
F = acc(p['indices'], 1).astype(np.int64).reshape(-1, 3)
mat = g['materials'][p['material']]; pbr = mat['pbrMetallicRoughness']
img_col = g['textures'][pbr['baseColorTexture']['index']]['source']
img_rgh = g['textures'][pbr['metallicRoughnessTexture']['index']]['source']
im_col = Image.open(io.BytesIO(bytes(views[g['images'][img_col]['bufferView']])))
skin = np.asarray(im_col.convert('RGB')).astype(np.float64)
im_rgh = Image.open(io.BytesIO(bytes(views[g['images'][img_rgh]['bufferView']])))
rough_orig = np.asarray(im_rgh.convert('RGB')).astype(np.float32)
H, W = skin.shape[:2]
S = W / 4096.0                                                    # the reference face's numbers are in texels at 4096
UV = acc(p['attributes']['TEXCOORD_0'], 2).astype(np.float64) * [W, H]

# ---- this person's seam: the rows found on the exported face (face_raw.vrm), the same vertex numbers here (lip_subdivide.py
# adds its vertices after the old ones) ----
def positions(path):
    r = open(path, 'rb').read(); n = struct.unpack_from('<I', r, 12)[0]; gg = json.loads(r[20:20 + n]); b0 = 20 + n + 8
    hh = next(x for x in gg['nodes'] if x.get('name') == 'Human'); pp = gg['meshes'][hh['mesh']]['primitives'][0]
    aa = gg['accessors'][pp['attributes']['POSITION']]; vv = gg['bufferViews'][aa['bufferView']]; o = b0 + vv.get('byteOffset', 0) + aa.get('byteOffset', 0)
    return np.frombuffer(r[o:o + aa['count'] * 12], '<f4').reshape(-1, 3).astype(np.float64)
P0 = positions(f'{O}/face_raw.vrm')
co = np.load(f'{O}/uvmesh.npz')['co']; sc = np.load(f'{O}/mouthfit/seam_curve.npz')
B2G = lambda c: np.stack([c[:, 0], c[:, 2], -c[:, 1]], 1)
t0 = cKDTree(P0)
rows = {k: V[t0.query(B2G(co[sc[k]]))[1]] for k in ('rowU', 'rowL')}
seam = np.vstack([rows['rowU'], rows['rowL']])
mid = seam[np.abs(seam[:, 0]) < 0.003]
mid_seam_y = float(np.median(mid[:, 1]))
ends = []
for sgn in (1, -1):
    side = [r[np.argmax(sgn * r[:, 0])] for r in rows.values()]
    ends.append(np.mean(side, 0))
corner_ax = float(np.mean([abs(e[0]) for e in ends])); corner_y = float(np.mean([e[1] for e in ends])); corner_z = float(np.mean([e[2] for e in ends]))
print(f'LIP_FINISH seam y {mid_seam_y:.5f}, corners |x| {corner_ax:.5f} y {corner_y:.5f} z {corner_z:.5f}')

# ---- the face's UV island rasterised with each texel's rest position (as upgrade_vrm_face.py 4c) ----
u0_f, u1_f, v0_f, v1_f = (int(round(c * S)) for c in (2950, 4050, 1550, 2680))
FW, FH = u1_f - u0_f, v1_f - v0_f
pos_uv = np.full((FH, FW, 3), np.nan)
near = np.ones(len(V), bool)   # the whole face island (the regional roughness below needs all of it)
tris = F[near[F].any(1)
         & (UV[F, 0].min(1) >= u0_f - 5) & (UV[F, 0].max(1) <= u1_f + 5)
         & (UV[F, 1].min(1) >= v0_f - 5) & (UV[F, 1].max(1) <= v1_f + 5)
         & (UV[F, 0].max(1) - UV[F, 0].min(1) < 250 * S)]
for a, b_, c in tris:
    uvt = UV[[a, b_, c]] - np.array([u0_f, v0_f])
    x0 = max(0, int(np.floor(uvt[:, 0].min()))); x1 = min(FW - 1, int(np.ceil(uvt[:, 0].max())))
    y0 = max(0, int(np.floor(uvt[:, 1].min()))); y1 = min(FH - 1, int(np.ceil(uvt[:, 1].max())))
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
    (ax0, ay0), (bx0, by0), (cx0, cy0) = uvt
    den = (by0 - cy0) * (ax0 - cx0) + (cx0 - bx0) * (ay0 - cy0)
    if abs(den) < 1e-12: continue
    l0 = ((by0 - cy0) * (gx - cx0) + (cx0 - bx0) * (gy - cy0)) / den
    l1 = ((cy0 - ay0) * (gx - cx0) + (ax0 - cx0) * (gy - cy0)) / den
    l2 = 1.0 - l0 - l1
    ins = (l0 >= -0.01) & (l1 >= -0.01) & (l2 >= -0.01)
    if not ins.any(): continue
    iy, ix = (gy - 0.5).astype(int)[ins], (gx - 0.5).astype(int)[ins]
    pos_uv[iy, ix] = l0[ins, None] * V[a] + l1[ins, None] * V[b_] + l2[ins, None] * V[c]
valid_f = ~np.isnan(pos_uv[..., 0])
px_3d = np.where(valid_f, pos_uv[..., 0], 0.0); py_3d = np.where(valid_f, pos_uv[..., 1], 0.0); pz_3d = np.where(valid_f, pos_uv[..., 2], 0.0)
ax_3d = np.abs(px_3d)
face_sub = skin[v0_f:v1_f, u0_f:u1_f].copy()

# ---- 3) Lips (upgrade_vrm_face.py 1102-1147, unchanged but for the landmarks) ----
lip_zone = (valid_f & (ax_3d < corner_ax + 0.0045)
            & (py_3d > mid_seam_y - 0.0115) & (py_3d < mid_seam_y + 0.0085)
            & (pz_3d > corner_z - 0.004))
rough4k_init = cv2.resize(rough_orig, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float64)
g_orig_face = rough4k_init[v0_f:v1_f, u0_f:u1_f, 1] / 255.0
orig_lip_gloss = smoothstep(0.535, 0.465, g_orig_face)
redness = face_sub[..., 0] - 0.55 * face_sub[..., 1] - 0.45 * face_sub[..., 2]
skin_red_base = float(np.median(redness[valid_f & (ax_3d > 0.024) & (ax_3d < 0.042) & (np.abs(py_3d - mid_seam_y) < 0.012)]))
verm_red = smoothstep(skin_red_base + 3.8, skin_red_base + 9.5, redness)
verm_mask = np.maximum(orig_lip_gloss, verm_red * 0.85) * lip_zone * (1.0 - smoothstep(corner_ax - 0.0005, corner_ax + 0.0025, ax_3d))
verm_mask = gaussian_filter(verm_mask, 2.2 * S)

y_fiss = mid_seam_y + (corner_y - mid_seam_y) * smoothstep(0.004, corner_ax, ax_3d)
dy_lip = py_3d - y_fiss
z_center_lip = float(np.nanmax(pz_3d[valid_f & (ax_3d < 0.003) & (np.abs(py_3d - mid_seam_y) < 0.004)]))
k_quad = (z_center_lip - corner_z) / max(corner_ax ** 2, 1e-5)
z_lip_front = z_center_lip - k_quad * (ax_3d ** 2)
front_vis = smoothstep(-0.0025, -0.0005, pz_3d - z_lip_front) * lip_zone

fan_x = px_3d * (1.0 - 14.0 * np.clip(dy_lip, -0.007, 0.004))
lip_creases = (0.58 * np.sin(fan_x * 2350.0 + 0.9 * np.sin(fan_x * 780.0 + dy_lip * 320.0))
               + 0.42 * np.sin(fan_x * 4600.0 - 1.1 * np.cos(fan_x * 1450.0 - dy_lip * 450.0)))
crease_groove = np.clip(-lip_creases, 0.0, 1.0) * verm_mask * front_vis * (1.0 - smoothstep(corner_ax - 0.004, corner_ax + 0.001, ax_3d))
face_sub *= 1.0 - crease_groove[..., None] * np.array([0.032, 0.056, 0.058])

inner_verm = np.exp(-((dy_lip / 0.0040) ** 2)) * verm_mask * front_vis * (1.0 - smoothstep(corner_ax - 0.004, corner_ax + 0.001, ax_3d))
face_sub *= 1.0 + inner_verm[..., None] * np.array([0.022, -0.034, -0.032])

not_already_dark = smoothstep(125.0, 168.0, face_sub.mean(2))
corner_spot = np.exp(-(((ax_3d - corner_ax) / 0.0026) ** 2) - ((dy_lip / 0.0011) ** 2)) * front_vis * not_already_dark
seam_line = (np.exp(-((dy_lip / 0.00065) ** 2)) * (1.0 - smoothstep(corner_ax - 0.001, corner_ax + 0.0025, ax_3d))
             * smoothstep(-0.0010, 0.0004, pz_3d - z_lip_front) * verm_mask * not_already_dark)
# SEAM_LINE: the seam's texels turn into the lips' rims
# when the mouth opens, and the line showed there as a dark row (L* 48 against the lip's 61); 0 leaves the seam's dark to the light
fiss_shadow = np.clip(float(os.environ.get('SEAM_LINE', 0.18)) * seam_line + float(os.environ.get('CORNER_SPOT', 0)) * corner_spot, 0.0, 0.28)
face_sub *= 1.0 - fiss_shadow[..., None] * np.array([0.65, 0.85, 0.88])
# the corner's pocket: her open mouth shows a short dark wedge at each corner (the inside of the corner); this person's was lip
# pink, so opened, the corner had no crease. Texels within
# POCKET_R mm of a corner that lie behind the lips' front (hidden while closed) darkened to POCKET_DARK, eased out.
PR = float(os.environ.get('POCKET_R', 3.5)) / 1000; PD = float(os.environ.get('POCKET_DARK', 1))   # 1 = off
if PD < 1:
    pk = np.zeros(valid_f.shape)
    for e in ends:
        d3 = np.sqrt((px_3d - e[0]) ** 2 + (py_3d - e[1]) ** 2 + (pz_3d - e[2]) ** 2)
        pk = np.maximum(pk, smoothstep(PR, 0.4 * PR, d3) * smoothstep(-float(os.environ.get("POCKET_Z0", 0.8)) / 1000, -float(os.environ.get("POCKET_Z1", 2.0)) / 1000, pz_3d - z_lip_front))
    pk *= valid_f
    face_sub *= 1.0 - (1.0 - PD) * pk[..., None]
    print(f'LIP_FINISH corner pockets: {int((pk > 0.5).sum())} texels darkened to x{PD}')
skin[v0_f:v1_f, u0_f:u1_f] = np.clip(face_sub, 0.0, 255.0)

# ---- the reference face's mouth corners: her bake has a soft round shadow round each corner (the upper lip tucked over the
# lower one), which this finish keeps; on a person whose corners were cleaned to skin (corner_horns.py, lip_inner_paint.py) the
# corner's rim caught the light as a pale hook. Her shading round each corner (her colour over her skin's, per channel, eased)
# is carried to this person's corner at the same UV offsets (the same base mesh, the same UV layout) and multiplied in, off the
# vermilion. CORNER_COPY (1) its strength, 0 = off. ----
import os
CC = float(os.environ.get('CORNER_COPY', 0))   # off by default
REF = os.environ.get('CORNER_REF', os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../../examples/vrm-face-viewer/assets/tripo-female-outfit.vrm'))
if CC > 0 and os.path.exists(REF):
    rr = open(REF, 'rb').read(); rn = struct.unpack_from('<I', rr, 12)[0]; rg = json.loads(rr[20:20 + rn]); rb0 = 20 + rn + 8
    rh = next(n for n in rg['nodes'] if n.get('name') == 'Human'); rp = rg['meshes'][rh['mesh']]['primitives'][0]
    rimg = rg['images'][rg['textures'][rg['materials'][rp['material']]['pbrMetallicRoughness']['baseColorTexture']['index']]['source']]
    rv = rg['bufferViews'][rimg['bufferView']]; ro = rb0 + rv.get('byteOffset', 0)
    REFT = cv2.cvtColor(cv2.imdecode(np.frombuffer(rr[ro:ro + rv['byteLength']], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float64)
    REFT = cv2.resize(REFT, (W, H), interpolation=cv2.INTER_AREA) if REFT.shape[:2] != (H, W) else REFT
    MIDV = 2116.9 * S
    ref_corners = [np.array([3728.0, 2036.0]) * S, np.array([3728.0 * S, 2 * MIDV - 2036.0 * S])]   # her corners (u, v); the second mirrored
    # this person's corners in UV: the texel whose rest position is nearest each corner
    vv_, uu_ = np.nonzero(valid_f)
    tp = cKDTree(pos_uv[vv_, uu_])
    my_corners = []
    for e in ends:
        k = tp.query(e)[1]; my_corners.append(np.array([uu_[k] + u0_f + 0.5, vv_[k] + v0_f + 0.5]))
    my_corners.sort(key=lambda c: c[1])
    R = int(round(90 * S)); gy, gx = np.mgrid[-R:R + 1, -R:R + 1]; rad = np.hypot(gx, gy)
    ring = (rad > 70 * S) & (rad < 88 * S)
    for rc, mc in zip(ref_corners, my_corners):
        ru, rv_ = int(round(rc[0])), int(round(rc[1])); mu, mv = int(round(mc[0])), int(round(mc[1]))
        win = REFT[rv_ - R:rv_ + R + 1, ru - R:ru + R + 1]
        red = win[..., 0] - 0.55 * win[..., 1] - 0.45 * win[..., 2]
        skin_ref = np.median(win[ring & (red < np.percentile(red[ring], 60))], 0)
        ratio = cv2.GaussianBlur((win / skin_ref).astype(np.float32), (0, 0), 2.0 * S).astype(np.float64)
        ratio = np.clip(ratio, 0.55, 1.0)                                   # her shadow only (not highlights)
        # not her lips: their red over her skin read as a shadow and, opened, it stayed on this person's cheek by the corner as a
        # smudge; the texels redder than her skin (and her dark inner strip) count as no shading
        skin_red = float(np.median(red[ring]))
        her_lip = cv2.GaussianBlur(smoothstep(skin_red + 3.0, skin_red + 8.0, red).astype(np.float32), (0, 0), 2.0 * S).astype(np.float64)
        ratio = ratio * (1 - her_lip[..., None]) + her_lip[..., None]
        CR_ = float(os.environ.get('CORNER_COPY_R', 90)) * S          # texels round the corner it is carried over (smaller: it stays by the corner when the mouth opens)
        fade = np.clip((CR_ - rad) / (0.4 * CR_), 0, 1)[..., None]
        mine = skin[mv - R:mv + R + 1, mu - R:mu + R + 1]
        vm = np.zeros((2 * R + 1, 2 * R + 1))
        ys_, xs_ = mv - R - v0_f, mu - R - u0_f
        vm[:, :] = verm_mask[ys_:ys_ + 2 * R + 1, xs_:xs_ + 2 * R + 1]
        off_lip = (1 - np.clip(vm * 1.5, 0, 1))[..., None]
        k = CC * fade * off_lip
        skin[mv - R:mv + R + 1, mu - R:mu + R + 1] = mine * (1 - k + k * ratio)
        print(f'LIP_FINISH corner shade from hers at {rc.round()} onto {mc.round()}: darkest x{ratio.mean(2).min():.2f}')

# ---- 4d. the lips' roughness (1177-1180); the rest of the map as it was ----
rough4k = rough4k_init.copy()
g_face = rough4k[v0_f:v1_f, u0_f:u1_f, 1] / 255.0
lip_cushion = np.exp(-((dy_lip / 0.0048) ** 2)) * (1.0 - smoothstep(0.012, corner_ax, ax_3d)) * verm_mask * front_vis
lip_r = 0.44 - 0.17 * lip_cushion + 0.06 * crease_groove
blend_valid = gaussian_filter(valid_f.astype(np.float64), 3.0 * S)
# her regional roughness (1155-1165): 0.55, glossier on the nose, the cheeks' tops, the brow ridge and the chin, matter on the
# lids; the heights are hers moved by this person's seam height against hers (1.24968). Hair painted on the scalp (> 0.78) kept.
dyh = mid_seam_y - 1.24968
hair_matte = smoothstep(0.78, 0.94, g_face)
anat_r = np.full_like(g_face, 0.55)
nose_sheen = np.exp(-((ax_3d / 0.011) ** 2) - (((py_3d - 1.284 - dyh) / 0.024) ** 2)) * valid_f
cheek_sheen = np.exp(-(((ax_3d - 0.036) / 0.018) ** 2) - (((py_3d - 1.284 - dyh) / 0.015) ** 2)) * valid_f
brow_sheen = np.exp(-((ax_3d / 0.034) ** 2) - (((py_3d - 1.346 - dyh) / 0.018) ** 2)) * valid_f
chin_sheen = np.exp(-((ax_3d / 0.014) ** 2) - (((py_3d - 1.216 - dyh) / 0.010) ** 2)) * valid_f
lid_matte = np.exp(-(((ax_3d - 0.027) / 0.016) ** 2) - (((py_3d - 1.312 - dyh) / 0.009) ** 2)) * valid_f
anat_r = anat_r - 0.14 * nose_sheen - 0.09 * cheek_sheen - 0.07 * brow_sheen - 0.06 * chin_sheen + 0.05 * lid_matte
anat_r = anat_r * (1.0 - verm_mask) + lip_r * verm_mask
# the lips' gloss stops at the corners: the input's glossy lip area ran past them and the corner's rim shone as a pale hook
# . Within CORNER_MATTE mm of a corner, outside the vermilion, skin roughness.
CM = float(os.environ.get('CORNER_MATTE', 3)) / 1000
if CM > 0:
    for e in ends:
        d3 = np.sqrt((px_3d - e[0]) ** 2 + (py_3d - e[1]) ** 2 + (pz_3d - e[2]) ** 2)
        wm = smoothstep(CM, 0.5 * CM, d3) * (1.0 - np.clip(verm_mask * 1.5, 0, 1))
        anat_r = anat_r * (1 - wm) + 0.55 * wm
anat_r = anat_r * (1.0 - hair_matte) + g_face * hair_matte
rough4k[v0_f:v1_f, u0_f:u1_f, 1] = np.clip((g_face * (1.0 - blend_valid) + anat_r * blend_valid) * 255.0, 0.0, 255.0)
rough_out = cv2.resize(rough4k.astype(np.float32), (rough_orig.shape[1], rough_orig.shape[0]), interpolation=cv2.INTER_AREA)
print(f'LIP_FINISH vermilion texels {int((verm_mask > 0.5).sum())}, creases {int((crease_groove > 0.3).sum())}, '
      f'lip roughness {lip_r[verm_mask > 0.5].min():.2f}-{lip_r[verm_mask > 0.5].max():.2f}')

mat.get('extensions', {}).pop('KHR_materials_clearcoat', None)
if not mat.get('extensions'): mat.pop('extensions', None)


def put(i, arr, mode, like):
    out = Image.fromarray(np.clip(np.round(arr), 0, 255).astype(np.uint8), 'RGB')
    if like.mode == 'RGBA': out.putalpha(like.getchannel('A'))
    buf = io.BytesIO(); out.save(buf, 'PNG'); views[g['images'][i]['bufferView']] = bytearray(buf.getvalue())


put(img_col, skin, 'RGB', im_col)
put(img_rgh, rough_out, 'RGB', im_rgh)
out_bin = bytearray()
for v, data in zip(g['bufferViews'], views):
    out_bin += b'\0' * (-len(out_bin) % 4)
    v['byteOffset'] = len(out_bin); v['byteLength'] = len(data); out_bin += data
out_bin += b'\0' * (-len(out_bin) % 4)
g['buffers'][0]['byteLength'] = len(out_bin)
js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
open(dst, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(out_bin)) + struct.pack('<I', len(js)) + b'JSON' + js
                      + struct.pack('<I', len(out_bin)) + b'BIN\0' + out_bin)
