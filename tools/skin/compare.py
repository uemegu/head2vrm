"""Render a VRM's face for the skin check: the same cameras and light for every file.

  blender -b -P compare.py -- <out dir> <tag>=<file.vrm> [<tag>=<file.vrm> ...]

Writes <out dir>/<tag>_<view>.png for the views front, cheek_l, cheek_r, brow. One sun from the upper left and a grey
sky: side light shows the relief, which a flat light hides.
"""
import sys, math
import bpy
from mathutils import Vector

out, items = sys.argv[sys.argv.index('--') + 1], sys.argv[sys.argv.index('--') + 2:]
VIEWS = {  # yaw [deg], distance [m], target offset from between the eyes (right, up) [m]
    'front': (0, 0.60, 0.0, -0.035), 'cheek_l': (28, 0.26, 0.03, -0.055), 'cheek_r': (-28, 0.26, -0.03, -0.055), 'brow': (-15, 0.26, 0.0, 0.035)}

for item in items:
    tag, path = item.split('=', 1)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try: bpy.ops.preferences.addon_enable(module='bl_ext.blender_org.vrm')
    except Exception: pass
    try: bpy.ops.import_scene.vrm(filepath=path)
    except Exception: bpy.ops.import_scene.gltf(filepath=path)
    sc = bpy.context.scene
    eyes = [o for o in sc.objects if o.type == 'MESH' and 'high-poly' in (o.name + o.data.name)]
    if eyes:
        ps = [o.matrix_world @ v.co for o in eyes for v in o.data.vertices]
        c = sum(ps, Vector()) / len(ps)
    else:                                                     # no eye mesh by that name: the head bone
        arm = next(o for o in sc.objects if o.type == 'ARMATURE')
        c = arm.matrix_world @ arm.data.bones['head'].head_local + Vector((0, -0.08, 0.07))
    for a in sc.objects:                                      # an armature drawn as sticks would be in the picture
        if a.type == 'ARMATURE': a.hide_render = True
    sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN')); sc.collection.objects.link(sun)
    sun.data.energy = 3.2; sun.data.angle = math.radians(8)
    sun.rotation_euler = (math.radians(58), 0, math.radians(-42))
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
    bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (0.55, 0.55, 0.58, 1); bg.inputs[1].default_value = 0.7
    cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); sc.collection.objects.link(cam); sc.camera = cam
    cam.data.lens = 85; cam.data.clip_start = 0.01
    for e in ('BLENDER_EEVEE', 'BLENDER_EEVEE_NEXT'):
        try: sc.render.engine = e; break
        except Exception: pass
    sc.render.resolution_x = sc.render.resolution_y = 900; sc.render.film_transparent = False
    sc.view_settings.view_transform = 'Standard'
    for name, (yaw, dist, dx, dz) in VIEWS.items():
        a = math.radians(yaw); t = c + Vector((dx, 0, dz))
        cam.location = t + Vector((math.sin(a) * dist, -math.cos(a) * dist, 0))   # the face looks along -Y in Blender
        cam.rotation_euler = (t - cam.location).to_track_quat('-Z', 'Y').to_euler()
        sc.render.filepath = f'{out}/{tag}_{name}.png'
        bpy.ops.render.render(write_still=True)
    print('COMPARE', tag, 'eyes at', [round(v, 3) for v in c])
