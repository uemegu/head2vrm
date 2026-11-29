"""Take from a finished reference VRM what finish.py carries onto new faces (run once; the result is ref/).

  python extract_ref.py REFERENCE.vrm OUT_DIR

The reference is a VRM built on the same base body (the same UV layout and eyelid topology) whose eyes, lashes,
mouth and closed lids have been finished by hand. Saved:
  ref.npz   the eye openings' edges (per eye, upper and lower, at rest and in every shape key the lashes use), the eye
            centres, and the lash cards (positions, normals, UVs, triangles, shape keys)
  ref.json  the materials of the lashes, eyes, teeth, tongue and skin, the lash keys' names, the closed-lid crop's place
  *.png     the lash, eye, teeth and tongue images, the skin's roughness map, and the skin around the closed lids
"""
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from finish import Glb, base_data, lid_edges, eye_centres  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tripo/look"))
import glb_tex  # noqa: E402


def main(src, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    D = Glb(src)
    V, UV, F, T, _, _ = base_data(D)
    cen = eye_centres(D)
    eye_y = (cen[1][1] + cen[-1][1]) / 2
    ed = lid_edges(V, UV, F, eye_y)
    ml = D.mesh("eyelashes01"); pl = ml["primitives"][0]
    lnames = ml["extras"]["targetNames"]
    arr = {"eye_c_1": cen[1], "eye_c_-1": cen[-1],
           "L": D.acc(pl["attributes"]["POSITION"]).astype(np.float64),
           "LN": D.acc(pl["attributes"]["NORMAL"]).astype(np.float64),
           "LUV": D.acc(pl["attributes"]["TEXCOORD_0"]).astype(np.float32),
           "LI": D.acc(pl["indices"]).astype(np.uint32)}
    for i, n in enumerate(lnames):
        arr[f"LT_{n}"] = D.acc(pl["targets"][i]["POSITION"]).astype(np.float64)
    lids = sorted({n[:-len("Follow")] if n.endswith("Follow") else n for n in lnames} & set(T))
    for (sd, pt), idx in ed.items():
        arr[f"E_{sd}_{pt}"] = V[idx]
        for n in lids:
            arr[f"ED_{n}_{sd}_{pt}"] = T[n][idx]
    np.savez_compressed(out / "ref.npz", **arr)

    mats = {}
    def mat(mesh, prim=0):
        return D.j["materials"][D.mesh(mesh)["primitives"][prim]["material"]]
    images = {}
    for key, mesh, tex in (("lashes", "eyelashes01", "baseColorTexture"), ("eye", "high-poly", "baseColorTexture"),
                           ("teeth", "teeth_base", "baseColorTexture"), ("tongue", "tongue01", "baseColorTexture"),
                           ("roughness", "base", "metallicRoughnessTexture")):
        m = mat(mesh)
        mats[key] = {k: v for k, v in m.items() if k not in ("name",)}
        (out / f"{key}.png").write_bytes(glb_tex.image(D.j, bytes(D.b), D.image_of(m, tex)))
    # the skin around the closed lids (the part that shows only when the eye shuts, and a margin to match tones)
    skin = np.asarray(Image.open(io.BytesIO(glb_tex.image(D.j, bytes(D.b), D.image_of(mat("base"))))).convert("RGB"))
    H = skin.shape[0]
    disp = np.maximum(np.linalg.norm(T["eyeBlinkLeft"], axis=1), np.linalg.norm(T["eyeBlinkRight"], axis=1))
    sel = (disp[F].mean(1) > 0.0015) & (UV[F].mean(1)[:, 0] > 0.7) & (V[F].mean(1)[:, 1] > eye_y - 0.007)
    p = (UV[F[sel]].reshape(-1, 2) * H)
    x0, y0 = np.maximum(p.min(0).astype(int) - 260, 0); x1, y1 = np.minimum(p.max(0).astype(int) + 260, H)
    Image.fromarray(skin[y0:y1, x0:x1]).save(out / "lidskin.png")
    meta = {"materials": mats, "lash_keys": lnames, "lidskin_box": [int(x0), int(y0), int(x1), int(y1)], "skin_size": H,
            "lid_keys": lids}
    (out / "ref.json").write_text(json.dumps(meta, indent=1))
    print("REF", out, "lash verts", len(arr["L"]), "edges", {k: len(v) for k, v in ed.items()}, "lid crop", meta["lidskin_box"])


if __name__ == "__main__":
    main(*sys.argv[1:3])
