"""the input's stray specks: small triangles whose UVs point at another part of the atlas (a lash, a brow hair), so the head shows
dark or white flecks all over the skin. A triangle is a
speck when its colour (the mean of 7 samples over it) is far from the median of the triangles round it in 3D (K nearest by
centroid) in Lab, and few of those neighbours are as far: a brow or a lash line is many such triangles together, a speck is
alone. The specks are dropped from the mesh the bake reads (the colour then comes from the skin round them).
python tripo_specks.py MESH_NPZ BASECOLOR_PNG [OUT_PNG]   (MESH_NPZ: co, tris, tuv; rewritten without the specks)
env: SPECK_KEEP_UV (cells left alone), SPECK_SKIN_L (60: the neighbours' median lightness above which it counts as skin), SPECK_DE (Lab distance, 18: 14 took lip triangles, 22 left fine flecks on the cheeks), SPECK_K (24 neighbours), SPECK_SHARE (0.25: at most this share of the neighbours as far)"""
import os, sys
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import cv2

path, png = sys.argv[1], sys.argv[2]
DE, K, SHARE = float(os.environ.get('SPECK_DE', 18)), int(os.environ.get('SPECK_K', 24)), float(os.environ.get('SPECK_SHARE', 0.25))
m = dict(np.load(path))
tex = np.asarray(Image.open(png).convert('RGB'))
lab = cv2.cvtColor(tex, cv2.COLOR_RGB2LAB).astype(np.float32)
lab[..., 0] *= 100 / 255; lab[..., 1:] -= 128
h, w = lab.shape[:2]
B = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1/3, 1/3, 1/3], [2/3, 1/6, 1/6], [1/6, 2/3, 1/6], [1/6, 1/6, 2/3]], np.float32)
uv = np.einsum('gk,tkd->tgd', B, m['tuv'].astype(np.float32))
x = np.clip((uv[..., 0] * (w - 1)).round().astype(int), 0, w - 1); y = np.clip(((1 - uv[..., 1]) * (h - 1)).round().astype(int), 0, h - 1)
col = lab[y, x].mean(1)
cen = m['co'][m['tris']].mean(1)
_, nb = cKDTree(cen).query(cen, K + 1, workers=-1); nb = nb[:, 1:]
med = np.median(col[nb], 1)
far = np.linalg.norm(col - med, axis=1)
nfar = (np.linalg.norm(col[nb] - med[:, None], axis=2) > DE).mean(1)
# only on skin: the triangles round it mostly light (a brow, a lash line, the lid's edge are dark around), and not on parts
# listed in SPECK_KEEP_UV ("u0,v0,u1,v1 ...": the eyeballs' atlas cells, whose iris and catchlight are small and sharp by design)
skin_round = med[:, 0] > float(os.environ.get('SPECK_SKIN_L', 60))
keep = np.zeros(len(col), bool); tc = m['tuv'].mean(1)
for r in os.environ.get('SPECK_KEEP_UV', '').split():
    u0, v0, u1, v1 = map(float, r.split(','))
    keep |= (tc[:, 0] >= u0) & (tc[:, 0] < u1) & (tc[:, 1] >= v0) & (tc[:, 1] < v1)
speck = (far > DE) & (nfar <= SHARE) & skin_round & ~keep
# a coarse head (median triangle over SPECK_COARSE mm2, 5): its 24 neighbours span the lips and the skin round them, and the lip
# line's own dark triangles came out as lone flecks (holes in the lips). Flecks are small triangles of a dense head (0.05-1.3 mm2
# median on the heads that had them); a coarse one is left as it is
tri = m['co'][m['tris']]; area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2 * 1e6
if np.median(area) > float(os.environ.get('SPECK_COARSE', 5)):
    print('SPECKS none: a coarse head (median triangle %.1f mm2)' % np.median(area)); speck[:] = False
print('SPECKS %d of %d triangles dropped (Lab distance > %g, alone among %d)' % (speck.sum(), len(speck), DE, K))
m['tris'], m['tuv'] = m['tris'][~speck], m['tuv'][~speck]
np.savez(path, **m)
if len(sys.argv) > 3: np.save(sys.argv[3], speck)
