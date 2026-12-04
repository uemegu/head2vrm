"""Part-split bald input head -> head.glb: one mesh, one 4096 atlas, every part's texture copied
pixel for pixel (no rescale; the face keeps its 2048 texels). Parts not listed are dropped.
ATLAS=4096 blender -b -P prep.py -- GLB OUT_DIR PART:X0,Y0 [PART:X0,Y0 ...]     (X0,Y0: the cell's corner in the atlas, 0..1, v up)
"""
import math, os, sys
import bpy
import mathutils
import numpy as np
args = sys.argv[sys.argv.index('--') + 1:]
glb, out, cells = args[0], args[1], args[2:]
os.makedirs(out, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
parts = {int(o.name.split('_')[-1]): o for o in bpy.data.objects if o.type == 'MESH'}
# A GLB fetched through the input's MCP: each part keeps its own offset as a node transform (the Studio export has
# it in the vertices) and the face looked along +X, not -Y. The transforms go into the vertices, then PREP_YAW (degrees about the
# up axis; -90 turns +X to -Y). With a Studio export and no PREP_YAW nothing changes
yaw = float(os.environ.get('PREP_YAW', 0))
turn = mathutils.Matrix.Rotation(math.radians(yaw), 4, 'Z')
for o in parts.values():
    M = turn @ o.matrix_world
    if M != mathutils.Matrix.Identity(4):
        o.data.transform(M); o.matrix_world = mathutils.Matrix.Identity(4); o.data.update()
S = int(os.environ.get('ATLAS', 4096))   # ATLAS=8192 when the face's own texture is 4096 and other parts (eyeballs) must fit too
atlas = np.zeros((S, S, 4), np.float32); atlas[..., 3] = 1
used = []
part_img = lambda o: next(n for n in o.data.materials[0].node_tree.nodes if n.type == 'TEX_IMAGE').image
# PART:auto: the auto cells are packed in shelves,
# tallest first, after the cells given by hand; when they do not fit, every auto image is scaled down by the same factor
auto = [int(c.split(':')[0]) for c in cells if c.endswith(':auto')]
if auto:
    fixed = [c for c in cells if not c.endswith(':auto')]
    top = max([float(c.split(':')[1].split(',')[1]) + part_img(parts[int(c.split(':')[0])]).size[1] / S for c in fixed] + [0])
    k = 1.0
    while True:
        sz = {p: tuple(max(1, int(v * k)) for v in part_img(parts[p]).size) for p in auto}
        x = y = 0; row = 0; place = {}
        for p in sorted(auto, key=lambda p: -sz[p][1]):
            w, h = sz[p]
            if x + w > S: x, y, row = 0, y + row, 0
            place[p] = (x, y); x += w; row = max(row, h)
        if int(top * S) + y + row <= S: break
        k *= 0.85
    for p in auto:
        img = part_img(parts[p])
        if k < 1: img.scale(*sz[p])
    cells = fixed + ['%d:%f,%f' % (p, place[p][0] / S, top + place[p][1] / S) for p in auto]
    print('PREP auto-packed %d parts at scale %.2f' % (len(auto), k))
for c in cells:
    pid, xy = c.split(':'); pid = int(pid); x0, y0 = map(float, xy.split(','))
    o = parts[pid]
    img = part_img(o)
    w, h = img.size
    a = np.array(img.pixels[:], np.float32).reshape(h, w, 4)
    X, Y = int(S * x0), int(S * y0)
    assert X + w <= S and Y + h <= S
    atlas[Y:Y + h, X:X + w] = a
    uv = o.data.uv_layers.active.data
    arr = np.zeros(len(uv) * 2); uv.foreach_get('uv', arr); arr = arr.reshape(-1, 2)
    arr = np.clip(arr, 0, 1) * [w / S, h / S] + [x0, y0]
    uv.foreach_set('uv', arr.ravel())
    used.append(o)
    print('PREP part', pid, len(o.data.vertices), (w, h), 'at', X, Y)
for pid, o in parts.items():
    if o not in used:
        print('PREP dropped part', pid, len(o.data.vertices))
        bpy.data.objects.remove(o)
timg = bpy.data.images.new('head', S, S, alpha=True)
timg.pixels.foreach_set(atlas.ravel())
timg.filepath_raw = os.path.join(out, 'head_atlas.png'); timg.file_format = 'PNG'; timg.save()
mat = used[0].data.materials[0]
next(n for n in mat.node_tree.nodes if n.type == 'TEX_IMAGE').image = timg
mat.name = 'head'
for o in used:
    o.data.materials.clear(); o.data.materials.append(mat)
# DECIMATE: keep that share of the faces, each part on its own.
# A part decimated hard gets big triangles on its flat stretches whose UVs cross the atlas:
# triangles that baked one flat colour, a band across the neck
dec = os.environ.get('DECIMATE', '0')
for pid, o in parts.items():
    if o not in used: continue
    r = float(dict(x.split(':') for x in dec.split(',')).get(str(pid), 0)) if ':' in dec else float(dec)
    if r:
        bpy.context.view_layer.objects.active = o
        md = o.modifiers.new('dec', 'DECIMATE'); md.ratio = r; md.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier='dec')
        print('PREP part', pid, 'decimated to', len(o.data.polygons), 'faces')
# SUBDIV: Catmull-Clark levels per part: a low-poly input head has its brow ridge as
# one sharp edge; the base mesh fitted onto it folded there, and the bake streaked the brows. Smoothed, the fit has a surface
sub = os.environ.get('SUBDIV', '')
for pid, o in parts.items():
    if o not in used or not sub: continue
    lv = int(dict(x.split(':') for x in sub.split(',')).get(str(pid), 0))
    if lv:
        bpy.context.view_layer.objects.active = o
        # the glTF's vertices are split at every UV island's edge: subdivided as they are, each island shrank on its own and the
        # texture tore open (gaps of the atlas' black). Welded first (the UVs stay per face corner)
        import bmesh
        bm = bmesh.new(); bm.from_mesh(o.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6); bm.to_mesh(o.data); bm.free()
        md = o.modifiers.new('sub', 'SUBSURF'); md.levels = lv; md.render_levels = lv; md.uv_smooth = 'NONE'   # the input's texture is many small islands: smoothing the UVs smeared it
        bpy.ops.object.modifier_apply(modifier='sub')
        print('PREP part', pid, 'subdivided to', len(o.data.vertices), 'vertices')
# SUBDIV_JOINED="LEVELS" or "LEVELS:SKIP,SKIP": the head cut into skin, neck, ears, nose and a lip scrap.
# Subdivided part by part the cuts could open; the parts (all but SKIP, the eyeballs) are joined, their cut edges welded (every cut
# vertex had a partner on the neighbouring part), then subdivided as one surface
sj = os.environ.get('SUBDIV_JOINED', '')
if sj:
    lv, _, skip = sj.partition(':')
    skip = {int(x) for x in skip.split(',') if x}
    skin = [o for pid, o in parts.items() if o in used and pid not in skip]
    rest = [o for o in used if o not in skin]
    bpy.ops.object.select_all(action='DESELECT')
    for o in skin: o.select_set(True)
    bpy.context.view_layer.objects.active = skin[0]
    bpy.ops.object.join()
    import bmesh
    o = skin[0]; before = len(o.data.vertices)
    bm = bmesh.new(); bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=float(os.environ.get('WELD', 1e-4))); bm.to_mesh(o.data); bm.free()
    welded = len(o.data.vertices)
    md = o.modifiers.new('sub', 'SUBSURF'); md.levels = int(lv); md.render_levels = int(lv); md.uv_smooth = 'NONE'
    bpy.ops.object.modifier_apply(modifier='sub')
    print('PREP joined %d parts: %d -> %d vertices welded, subdivided to %d' % (len(skin), before, welded, len(o.data.vertices)))
    used = [o] + rest
bpy.ops.object.select_all(action='DESELECT')
for o in used: o.select_set(True)
bpy.context.view_layer.objects.active = used[0]
bpy.ops.object.join()
used[0].name = 'head'
bpy.ops.export_scene.gltf(filepath=os.path.join(out, 'head.glb'), use_selection=True, export_format='GLB')
print('PREP head.glb', len(used[0].data.vertices))
