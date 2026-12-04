"""Which skin texels sit under the grafted input hair: a ray out along the skin normal meets the hair within REACH mm.
The face the input model gave (within NEAR mm of its surface and facing forward) is kept out.
blender --background textured_hair.blend --python scalp_mask.py -- OUT_DIR MASK.npy   (mask at 1/STEP of the texel grid)"""
import os, sys
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

O, out = sys.argv[sys.argv.index('--') + 1:]
STEP, REACH, NEAR = 4, float(os.environ.get('REACH', 40)) / 1000, float(os.environ.get('NEAR', 3)) / 1000
hair = bpy.data.objects['tripo_hair']; human = bpy.data.objects['Human']
dg = bpy.context.evaluated_depsgraph_get()
bvh = BVHTree.FromObject(hair, dg)            # in hair-local space
toh = hair.matrix_world.inverted() @ human.matrix_world
t = np.load(f'{O}/texels.npz'); pos, nrm, have = t['pos'][::STEP, ::STEP], t['nrm'][::STEP, ::STEP], t['have'][::STEP, ::STEP]
dq = np.load(f"{O}/tripo_dist_q.npy")
mask = np.zeros(have.shape, np.float32)
# SCALP_REL=1 (face-maker: any head, any height): the heights from the eyes, in one reference head's units (eyes 1.440, top 1.554)
# scaled by this head's eye-to-top; CROWN and BACK_Z are then given from the eyes (defaults 0.02, -0.04). Else the heights are
# absolute, for the MPFB heads at the viewer's height (CROWN 1.46, BACK_Z 1.40)
REL = os.environ.get('SCALP_REL', '0') == '1'
if REL:
    eyes = bpy.data.objects['Human.high-poly']
    eye_z = float(np.mean([(eyes.matrix_world @ v.co).z for v in eyes.data.vertices]))
    top_z = max((human.matrix_world @ v.co).z for v in human.data.vertices)
    k = (top_z - eye_z) / 0.114
    at = lambda dz: eye_z + dz * k
    print('SCALP_MASK eyes %.3f top %.3f scale %.2f' % (eye_z, top_z, k))
else:
    k, at = 1.0, (lambda z: z)
ys, xs = np.nonzero(have & (pos[..., 2] > at(-0.19 if REL else 1.25)))
d = dq[ys, xs]
keep_face = (d < NEAR) & ((nrm[ys, xs, 1] < 0.2) | (np.abs(pos[ys, xs, 0]) > 0.062 * k))   # the input's face and ears, not the back of its neck
CROWN = at(float(os.environ.get('CROWN', 0.02 if REL else 1.46)))   # above this every non-face texel is scalp (the hair part has holes on the crown)
BACK_Z, BACK_Y = at(float(os.environ.get('BACK_Z', -0.04 if REL else 1.40))), float(os.environ.get('BACK_Y', 0.02)) * k   # and behind the ears above the nape (holes at the back)
R3 = np.array(toh.to_3x3())
P = pos[ys, xs] @ np.array(toh)[:3, :3].T + np.array(toh)[:3, 3]
N = nrm[ys, xs] @ R3.T; N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
# HIT_DARK=L: a ray counts only where the hair part's texture at the hit is darker than L (sRGB mean): a part kept whole
# carries the skin of the hairline, and the roots' colour under that skin showed as a dark line along the edge
HIT_DARK = float(os.environ.get('HIT_DARK', 0))
if HIT_DARK:
    from mathutils.geometry import barycentric_transform
    me = hair.evaluated_get(dg).to_mesh()
    uvs = me.uv_layers.active.data
    img = next(n.image for n in hair.data.materials[0].node_tree.nodes if n.type == 'TEX_IMAGE')
    W, H = img.size
    tex = np.empty(W * H * 4, np.float32); img.pixels.foreach_get(tex); tex = tex.reshape(H, W, 4)[..., :3] * 255

    def lum_at(face, loc):
        poly = me.polygons[face]; li = list(poly.loop_indices)[:3]
        a, b, c = (me.vertices[me.loops[k].vertex_index].co for k in li)
        ua, ub, uc = (Vector((*uvs[k].uv, 0)) for k in li)
        u = barycentric_transform(loc, a, b, c, ua, ub, uc)
        x = min(max(int(u[0] * W), 0), W - 1); y = min(max(int(u[1] * H), 0), H - 1)
        return float(tex[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3].mean())
hit = 0
for i in range(len(ys)):
    if keep_face[i]: continue
    p_ = pos[ys[i], xs[i]]
    if p_[2] > CROWN or (p_[2] > BACK_Z and p_[1] > BACK_Y):
        mask[ys[i], xs[i]] = 1; hit += 1; continue
    o = Vector(P[i] + N[i] * 0.0005)
    loc, _, face, dist = bvh.ray_cast(o, Vector(N[i]), REACH)
    if loc is not None and (not HIT_DARK or lum_at(face, loc) < HIT_DARK):
        mask[ys[i], xs[i]] = 1; hit += 1
np.save(out, mask)
print('SCALP_MASK head texels', len(ys), 'face kept', int(keep_face.sum()), 'under hair', hit)
