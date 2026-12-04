"""Which triangles of the body mesh are the face (the head's UV island less the scalp under the hair)."""
import io
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import glb

def face_tris(j, bin_, prim, base):
    """base: the skin's colour image, float HxWx3. Returns a bool per triangle."""
    P = glb.accessor(j, bin_, prim['attributes']['POSITION']).astype(np.float64)
    UV = glb.accessor(j, bin_, prim['attributes']['TEXCOORD_0']).astype(np.float64)
    F = glb.accessor(j, bin_, prim['indices']).reshape(-1, 3).astype(np.int64)
    n = len(P); H, W = base.shape[:2]
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]])
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    head = lab[F[:, 0]] == lab[np.argmax(P[:, 1])]          # the UV island that holds the crown
    c = UV[F].mean(1)
    lum = base[np.clip((c[:, 1] * H).astype(int), 0, H - 1), np.clip((c[:, 0] * W).astype(int), 0, W - 1)] @ [0.2126, 0.7152, 0.0722]
    dark = head & (lum < 0.22)
    # the scalp: the dark triangles joined (by an edge) to the crown's
    idx = np.nonzero(dark)[0]
    key = lambda a, b: np.minimum(a, b) * n + np.maximum(a, b)
    ek = np.concatenate([key(F[idx, 0], F[idx, 1]), key(F[idx, 1], F[idx, 2]), key(F[idx, 2], F[idx, 0])]); et = np.tile(np.arange(len(idx)), 3)
    o = np.argsort(ek); ek, et = ek[o], et[o]; same = ek[1:] == ek[:-1]
    _, tl = connected_components(coo_matrix((np.ones(same.sum()), (et[:-1][same], et[1:][same])), shape=(len(idx), len(idx))), directed=False)
    crown = idx[np.argmax(P[F[idx]].mean(1)[:, 1])]
    scalp = np.zeros(len(F), bool); scalp[idx[tl == tl[np.nonzero(idx == crown)[0][0]]]] = True
    return head & ~scalp, P, UV, F

if __name__ == '__main__':
    import sys
    j, b = glb.load(sys.argv[1]); prim = j['meshes'][0]['primitives'][0]
    pbr = j['materials'][prim['material']]['pbrMetallicRoughness']
    base = np.asarray(Image.open(io.BytesIO(glb.image_bytes(j, b, j['textures'][pbr['baseColorTexture']['index']]['source']))).convert('RGB'), np.float32) / 255
    sel, P, UV, F = face_tris(j, b, prim, base)
    v = np.unique(F[sel]); print('face tris', sel.sum(), 'uv box', UV[v].min(0).round(4), UV[v].max(0).round(4), 'y', P[v, 1].min().round(3))
    from PIL import ImageDraw
    im = Image.fromarray((base * 255).astype(np.uint8)).resize((2048, 2048)); d = ImageDraw.Draw(im, 'RGBA')
    for f in F[sel]: d.polygon([tuple(UV[k] * 2048) for k in f], outline=(0, 255, 0, 90))
    im.crop((1250, 300, 2048, 1800)).save('shots/face_sel.jpg', quality=85)
