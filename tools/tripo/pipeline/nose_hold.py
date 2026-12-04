"""The nose held still by the mouth's keys.
In every mouth / jaw key and the vowel presets' targets, the movement of the nose (bridge, tip, wings, down to the nostrils'
base) is taken to 15 % of itself, fading out sideways, upward and toward the upper lip, which moves as before.
Found from the nose tip (the most forward vertex of the midline between mouth and eyes), so it fits any head's height.
python nose_hold.py IN.vrm OUT.vrm        (NOSE_KEEP=0.15)
Why: singing, vowel after vowel, the wings moved up to 2.6 mm."""
import json
import os
import struct
import sys

import numpy as np

src, dst = sys.argv[1:3]
KEEP = float(os.environ.get('NOSE_KEEP', 0.15))
raw = open(src, 'rb').read()
jl = struct.unpack_from('<I', raw, 12)[0]
g = json.loads(raw[20:20 + jl]); binary = bytearray(raw[20 + jl + 8:])


def span(i):
    a = g['accessors'][i]
    assert a['componentType'] == 5126 and a['type'] == 'VEC3' and 'sparse' not in a, 'a dense float accessor expected'
    v = g['bufferViews'][a['bufferView']]
    assert v.get('byteStride', 12) == 12
    return v.get('byteOffset', 0) + a.get('byteOffset', 0), a['count']


def read(i):
    off, n = span(i)
    return np.frombuffer(bytes(binary[off:off + n * 12]), '<f4').reshape(n, 3)


hn = next(i for i, n in enumerate(g['nodes']) if n.get('name') == 'Human')
mesh = g['meshes'][g['nodes'][hn]['mesh']]
presets = g['extensions']['VRMC_vrm']['expressions']['preset']
vowel = {b['index'] for v in ('aa', 'ih', 'ou', 'ee', 'oh') for b in presets.get(v, {}).get('morphTargetBinds', []) if b['node'] == hn}
done, held, worst = set(), 0, 0.0
for prim in mesh['primitives']:
    names = (prim.get('extras') or {}).get('targetNames') or (mesh.get('extras') or {}).get('targetNames') or []
    P = read(prim['attributes']['POSITION']).astype(float)
    # the face looks along +z; the mouth is near 1.365 m on the male base, 1.252 on the female: the tip from the midline above it
    top = P[:, 1].max()
    mid = (np.abs(P[:, 0]) < 0.004) & (P[:, 1] > top - 0.19) & (P[:, 1] < top - 0.12)
    tip = P[mid][P[mid][:, 2].argmax()]

    def smooth(e0, e1, x):
        t = np.clip((x - e0) / (e1 - e0), 0, 1)
        return t * t * (3 - 2 * t)

    s = (smooth(tip[1] - 0.017, tip[1] - 0.009, P[:, 1]) * (1 - smooth(tip[1] + 0.040, tip[1] + 0.056, P[:, 1]))
         * (1 - smooth(0.022, 0.033, np.abs(P[:, 0]))) * smooth(tip[2] - 0.042, tip[2] - 0.030, P[:, 2]))
    scale = (1 - (1 - KEEP) * s).astype(np.float32)[:, None]
    for i, t in enumerate(prim.get('targets', [])):
        name = names[i] if i < len(names) else ''
        if not (name.startswith('mouth') or name.startswith('jaw') or i in vowel):
            continue
        for key, acc_i in t.items():
            if acc_i in done or key not in ('POSITION', 'NORMAL'):
                continue
            done.add(acc_i)
            d = read(acc_i)
            if key == 'POSITION':
                worst = max(worst, float((np.linalg.norm(d, axis=1) * (s > 0.99)).max()))
            out = (d * scale).astype('<f4')
            off, n = span(acc_i)
            binary[off:off + n * 12] = out.tobytes()
            a = g['accessors'][acc_i]
            if 'min' in a:
                a['min'], a['max'] = out.min(0).tolist(), out.max(0).tolist()
            held += key == 'POSITION'
    print('NOSE_HOLD tip at y %.3f z %.3f: %d vertices held, %d keys; the most a key moved the nose before %.1f mm, now %.0f %% of it'
          % (tip[1], tip[2], int((s > 0.5).sum()), held, worst * 1000, KEEP * 100))
js = json.dumps(g, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
with open(dst, 'wb') as f:
    f.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(js) + 8 + len(binary)))
    f.write(struct.pack('<I4s', len(js), b'JSON') + js)
    f.write(struct.pack('<I4s', len(binary), b'BIN\x00') + bytes(binary))
