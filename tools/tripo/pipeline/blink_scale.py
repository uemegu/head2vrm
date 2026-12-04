"""The eyeBlink shape keys of a finished VRM scaled (BLINK_K), the lids' and the lashes'.
python blink_scale.py IN.vrm OUT.vrm K

Why: the male base mesh's own eyeBlink carries the upper lid well under the lower one (measured on the
unfitted base: Seen at
blink weights 0.1-1.0 on both men: at 0.82 a sliver of white was left on one eye, at 0.86 both closed and the lid hung less.
The scale goes into the keys, so every expression that uses them (blink, the ARKit eyeBlinkLeft/Right) closes the same way.
The female base is left as it is (not checked; make_face.sh gives it 1)."""
import json, struct, sys

import numpy as np

src, dst = sys.argv[1], sys.argv[2]
KS = [float(k) for k in sys.argv[3].split(',')]
key_k = lambda n: KS[-1] if (len(KS) == 2 and 'Right' in n) else KS[0]
raw = open(src, 'rb').read()
jl = struct.unpack_from('<I', raw, 12)[0]
g = json.loads(raw[20:20 + jl]); binary = bytearray(raw[20 + jl + 8:])
done = set(); meshes = 0
for m in g['meshes']:
    names = (m.get('extras') or {}).get('targetNames') or []
    keys = [i for i, n in enumerate(names) if n.startswith('eyeBlink')]
    if not keys:
        continue
    meshes += 1
    for p in m['primitives']:
        names_p = (p.get('extras') or {}).get('targetNames') or names
        for i in keys:
            assert names_p[i].startswith('eyeBlink')
            for acc_i in p['targets'][i].values():
                if acc_i in done:
                    continue
                done.add(acc_i)
                a = g['accessors'][acc_i]
                assert a['componentType'] == 5126 and a['type'] == 'VEC3' and 'sparse' not in a, 'a dense float morph accessor expected'
                v = g['bufferViews'][a['bufferView']]
                assert v.get('byteStride', 12) == 12
                off = v.get('byteOffset', 0) + a.get('byteOffset', 0)
                K = key_k(names_p[i])
                x = np.frombuffer(bytes(binary[off:off + a['count'] * 12]), '<f4') * np.float32(K)
                binary[off:off + a['count'] * 12] = x.astype('<f4').tobytes()
                for lim in ('min', 'max'):
                    if lim in a:
                        a[lim] = [float(np.float32(c) * np.float32(K)) for c in a[lim]]
js = json.dumps(g, separators=(',', ':')).encode()
js += b' ' * ((4 - len(js) % 4) % 4)
out = struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(binary)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(binary), 0x004E4942) + bytes(binary)
open(dst, 'wb').write(out)
print('BLINK_SCALE %s on %d accessors of %d meshes' % (sys.argv[3], len(done), meshes))
