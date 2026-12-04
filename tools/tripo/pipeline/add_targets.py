"""Add morph targets to the head mesh ('Human') of a VRM: one per name, every primitive getting its own move (zeros allowed).

usage: add_targets.py IN.vrm OUT.vrm SHAPES.npz
  SHAPES.npz: arrays NAME_K (float32, the moves of primitive K's vertices, metres, the mesh's own axes)
The targets are appended after the existing ones (indices of the old ones and every expression bind stay valid); bind them with
pipeline/vowels.py. A name already there is replaced in place. Used for the vowels' corrective shapes (mouth_check/fit_corrective.py).
"""
import json, struct, sys
from collections import defaultdict

import numpy as np

src, dst, npz = sys.argv[1:4]
shapes = defaultdict(dict)
for key, arr in np.load(npz).items():
    name, k = key.rsplit('_', 1)
    shapes[name][int(k)] = arr.astype('<f4')

raw = open(src, 'rb').read()
jl = struct.unpack_from('<I', raw, 12)[0]
g = json.loads(raw[20:20 + jl])
binary = bytearray(raw[20 + jl + 8:])
head = next(n for n in g['nodes'] if n.get('name') == 'Human')
mesh = g['meshes'][head['mesh']]
names = mesh.setdefault('extras', {}).setdefault('targetNames', [])
for name, per in shapes.items():
    for k, p in enumerate(mesh['primitives']):
        n = g['accessors'][p['attributes']['POSITION']]['count']
        d = per.get(k, np.zeros((n, 3), '<f4'))
        assert d.shape == (n, 3), (name, k, d.shape, n)
        binary += b'\0' * (-len(binary) % 4)
        g['bufferViews'].append({'buffer': 0, 'byteOffset': len(binary), 'byteLength': d.nbytes})
        binary += d.tobytes()
        g['accessors'].append({'bufferView': len(g['bufferViews']) - 1, 'componentType': 5126, 'count': n, 'type': 'VEC3',
                               'min': d.min(0).tolist(), 'max': d.max(0).tolist()})
        t = {'POSITION': len(g['accessors']) - 1}
        p.setdefault('targets', [])
        if name in names:
            p['targets'][names.index(name)] = t
        else:
            p['targets'].append(t)
    if name not in names:
        names.append(name)
        if 'weights' in mesh:
            mesh['weights'].append(0)
    for p in mesh['primitives']:
        p.setdefault('extras', {})
        if 'targetNames' in p['extras']:
            p['extras']['targetNames'] = names
    print('ADD_TARGETS', name, 'index', names.index(name))
binary += b'\0' * (-len(binary) % 4)
g['buffers'][0]['byteLength'] = len(binary)
js = json.dumps(g, separators=(',', ':')).encode()
js += b' ' * (-len(js) % 4)
out = struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(binary)) + struct.pack('<I', len(js)) + b'JSON' + js + struct.pack('<I', len(binary)) + b'BIN\0' + binary
open(dst, 'wb').write(out)
