"""Distance from each head texel (1/4 grid) to the input's surface fitted into MPFB -> OUT/tripo_dist_q.npy (scalp_mask.py reads it)."""
import os, sys
import numpy as np
from scipy.spatial import cKDTree
O = sys.argv[1]
t = np.load(f'{O}/texels.npz'); pos = t['pos'][::4, ::4]; have = t['have'][::4, ::4]
tri = np.load(f'{O}/tripo_in_mpfb.npz'); tc, tt = tri['co'], tri['tris']
r = np.random.default_rng(0).dirichlet([1, 1, 1], size=(len(tt), 40))
samp = np.einsum('fsk,fkd->fsd', r, tc[tt]).reshape(-1, 3)
d = np.full(have.shape, 1.0, np.float32)
# SCALP_REL=1 (any head at any height): every texel; else only above 1.25 m (the MPFB heads at the viewer's height). Below the
# measured part every texel counts as far from the input, so a lower head lost its jaw to the scalp paint
low = -np.inf if os.environ.get('SCALP_REL', '0') == '1' else 1.25
ys, xs = np.nonzero(have & (pos[..., 2] > low))
d[ys, xs] = cKDTree(np.vstack([samp, tc])).query(pos[ys, xs])[0]
np.save(f'{O}/tripo_dist_q.npy', d)
