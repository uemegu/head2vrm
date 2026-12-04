"""Cut the sock out of the body's shoes, where the trousers cover it.   blender -b IN.blend -P shoe_trim.py -- OUT.blend

The base's shoes (MakeHuman shoes01) carry a sock tube up the shin, inside the trouser leg. The trouser leg hugs the shin,
so the sock came through it as white patches above the ankle. Under the trousers the sock is never seen: each shoe vertex
higher than its leg's trouser hem (the highest point of the hem's open edge) plus MARGIN is removed with its faces; the shoe
and the bit of sock just under the hem stay. Nothing is done when there are no trousers (HEAD_ONLY removes them).
"""
import sys

import bmesh
import bpy

MARGIN = 0.004   # m above the hem's highest point: the sock that stays under the hem's edge

out = sys.argv[sys.argv.index('--') + 1]
meshes = [o for o in bpy.data.objects if o.type == 'MESH']
legs = [o for o in meshes if any(k in o.name.lower() for k in ('suit', 'pants', 'jeans', 'trousers'))]
shoes = [o for o in meshes if 'shoes' in o.name.lower()]
if legs and shoes:
    # the hems: open-edge vertices of the trousers near the floor, per leg (the sign of x)
    hem = {}
    for o in legs:
        bm = bmesh.new(); bm.from_mesh(o.data)
        for v in bm.verts:
            if v.is_boundary:
                p = o.matrix_world @ v.co
                if p.z < 0.25:
                    s = 1 if p.x > 0 else -1
                    hem[s] = max(hem.get(s, -1.0), p.z)
        bm.free()
    if len(hem) == 2:
        for o in shoes:
            bm = bmesh.new(); bm.from_mesh(o.data)
            cut = [v for v in bm.verts if (p := o.matrix_world @ v.co).z > hem[1 if p.x > 0 else -1] + MARGIN]
            n = len(cut)
            bmesh.ops.delete(bm, geom=cut, context='VERTS')
            bm.to_mesh(o.data); bm.free(); o.data.update()
            print('SHOE_TRIM %s: %d sock vertices above the hems (%.3f, %.3f m) removed, %d left'
                  % (o.name, n, hem[1], hem[-1], len(o.data.vertices)))
    else:
        print('SHOE_TRIM no trouser hems found, left as is')
else:
    print('SHOE_TRIM no trousers or no shoes, left as is')
bpy.ops.wm.save_as_mainfile(filepath=out)
