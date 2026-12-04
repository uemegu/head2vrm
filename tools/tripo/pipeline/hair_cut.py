"""Drop the faces of an input hair part whose texture is skin (temple, sideburn and ear bits the input model put in the hair part);
painting them hair-coloured left flat dark flaps by the temples. Skin as in hair_skin_out.py.
blender --background --python hair_cut.py -- IN.glb OUT.glb   (CUT: share of skin samples to drop a face, default 0.5;
CUT_AREA: the smallest skin patch dropped, below)"""
import os, sys
import bpy, bmesh
import numpy as np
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


src, dst = sys.argv[sys.argv.index('--') + 1:]
CUT = float(os.environ.get('CUT', 0.5))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
o = next(o for o in bpy.data.objects if o.type == 'MESH')
img = next(n.image for n in o.data.materials[0].node_tree.nodes if n.type == 'TEX_IMAGE')
W, H = img.size
px = np.empty(W * H * 4, np.float32); img.pixels.foreach_get(px); px = px.reshape(H, W, 4)[..., :3]
srgb = np.where(px <= 0.0031308, px * 12.92, 1.055 * np.power(np.clip(px, 0, None), 1 / 2.4) - 0.055) * 255 if img.colorspace_settings.name != 'sRGB' else px * 255
R, B = srgb[..., 0], srgb[..., 2]
# warm and smooth (no strands), as hair_skin_out.py
Lm = srgb.mean(2)
def box(a, r=4):
    c = np.pad(a, r + 1, mode='edge').cumsum(0).cumsum(1); k = 2 * r + 1
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k])[:a.shape[0], :a.shape[1]] / k / k
sd = np.sqrt(np.maximum(box(Lm * Lm) - box(Lm) ** 2, 0))
skin = (R - B > 28) & (R > 60) & (sd < float(os.environ.get('SMOOTH', 9)))
bc = _by_colour(srgb)
if bc is not None:
    skin = bc & (sd < float(os.environ.get('SMOOTH', 9)))
bm = bmesh.new(); bm.from_mesh(o.data)
uvl = bm.loops.layers.uv.active
bary = np.array([[1/3, 1/3, 1/3], [.6, .2, .2], [.2, .6, .2], [.2, .2, .6], [.8, .1, .1], [.1, .8, .1], [.1, .1, .8]])
drop = []
for f in bm.faces:
    uv = np.array([l[uvl].uv[:] for l in f.loops])
    if len(uv) != 3: uv = uv[:3]
    s = bary @ uv
    x = np.clip((s[:, 0] * W).astype(int), 0, W - 1); y = np.clip((s[:, 1] * H).astype(int), 0, H - 1)   # Blender pixels: row 0 at the bottom
    if skin[y, x].mean() >= CUT: drop.append(f)
# CUT_AREA (in 1e-4 of the texture): only skin faces that join (by shared edges) into a patch at least this large in the texture
# are dropped. A bob's bangs had thin skin-coloured slivers on their strips' rims (each patch under 0.06% of the texture), and
# cutting them left holes in the bangs; those stay for hair_skin_out.py to paint. The temple flaps were 0.1% to 7%. 0: every face
CUT_AREA = float(os.environ.get('CUT_AREA', 0)) * 1e-4
if CUT_AREA > 0 and drop:
    cand = set(drop); seen = set(); keep = []
    def uv_area(f):
        u = [l[uvl].uv for l in f.loops]
        return sum(abs((u[i][0] - u[0][0]) * (u[i + 1][1] - u[0][1]) - (u[i + 1][0] - u[0][0]) * (u[i][1] - u[0][1])) for i in range(1, len(u) - 1)) / 2
    for f in drop:
        if f in seen: continue
        grp, stack = [], [f]; seen.add(f)
        while stack:
            g = stack.pop(); grp.append(g)
            for e in g.edges:
                for h in e.link_faces:
                    if h in cand and h not in seen: seen.add(h); stack.append(h)
        if sum(uv_area(g) for g in grp) >= CUT_AREA: keep += grp
    print('HAIR_CUT skin faces', len(drop), 'in patches under CUT_AREA kept', len(drop) - len(keep))
    drop = keep
print('HAIR_CUT faces', len(bm.faces), 'dropped', len(drop))
bmesh.ops.delete(bm, geom=drop, context='FACES')
bm.to_mesh(o.data); o.data.update()
bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o
bpy.ops.export_scene.gltf(filepath=dst, use_selection=True, export_format='GLB', export_image_format='AUTO')
