"""Write the vowels (VRM presets aa ih ou ee oh) as mixes of the ARKit keys, from a weights file.

usage: vowels.py IN.vrm OUT.vrm [WEIGHTS.json]     (default: pipeline/data/vowels.json)

The mixes are solved against photos of a person saying each vowel:
a-i-u-e-o, and the old mixes (mpfb/export_vrm.py ARKIT_MAP) had been chosen by eye. Every mesh that has a key gets
it (the head, and the teeth and tongue for the jaw keys). The closed mouth is left alone: only the five presets change.
"""
import json, os, struct, sys

src, dst = sys.argv[1:3]
wfile = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data/vowels.json')
weights = json.load(open(wfile))

raw = open(src, 'rb').read()
jl = struct.unpack_from('<I', raw, 12)[0]
g = json.loads(raw[20:20 + jl])
rest = raw[20 + jl:]

names = {}   # node -> its mesh's target names
for i, n in enumerate(g['nodes']):
    if 'mesh' in n:
        m = g['meshes'][n['mesh']]
        tn = m.get('extras', {}).get('targetNames') or m['primitives'][0].get('extras', {}).get('targetNames') or []
        if tn:
            names[i] = tn
preset = g['extensions']['VRMC_vrm']['expressions']['preset']
for vowel, mix in weights.items():
    binds = []
    for key, w in mix.items():
        hit = [{'node': node, 'index': tn.index(key), 'weight': float(w)} for node, tn in names.items() if key in tn]
        assert hit, f'no mesh has {key}'
        binds += hit
    preset[vowel]['morphTargetBinds'] = binds
    print(f'VOWELS {vowel}: {len(mix)} keys, {len(binds)} binds')

js = json.dumps(g, separators=(',', ':')).encode()
js += b' ' * (-len(js) % 4)
out = bytearray(raw[:12]) + struct.pack('<I', len(js)) + b'JSON' + js + rest
struct.pack_into('<I', out, 8, len(out))
open(dst, 'wb').write(out)
