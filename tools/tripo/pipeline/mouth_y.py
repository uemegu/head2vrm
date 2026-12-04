"""The mouth's height (the VRM's y, m) for the mouth steps: this person's lip seam (mouthfit/seam_curve.npz on the fitted base,
uvmesh.npz), the women's 1.252 m when the seam is within 8 mm of it (their regions stay exactly as they were). Without the
person's folder (PERSON_OUT_DIR on the command line or in PERSON_OUT) 1.252.
The steps had 1.252 written in: on the man's base (1.375 m) and on a head standing lower they looked at the chin or the nose."""
import os
import numpy as np

WOMEN = 1.252


def mouth_y(O=None):
    # MOUTH_Y_LEGACY=1: 1.252 whatever the seam (the men built before this was found keep their look until it is seen)
    if os.environ.get('MOUTH_Y_LEGACY') == '1':
        return WOMEN
    O = O or os.environ.get('PERSON_OUT')
    if not O or not os.path.exists(f'{O}/mouthfit/seam_curve.npz'):
        return WOMEN
    co = np.load(f'{O}/uvmesh.npz')['co']; sc = np.load(f'{O}/mouthfit/seam_curve.npz')
    ym = float(np.median(co[np.r_[sc['rowU'], sc['rowL']], 2]))      # the base mesh's z is the VRM's y
    return ym if abs(ym - WOMEN) > 0.008 else WOMEN
