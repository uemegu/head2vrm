"""Read and rewrite a GLB/VRM: JSON + one binary chunk, images replaced or added by name."""
import json, struct
import numpy as np

def load(path):
    b = open(path, 'rb').read()
    n, _ = struct.unpack('<II', b[12:20]); j = json.loads(b[20:20 + n])
    m, _ = struct.unpack('<II', b[20 + n:28 + n]); bin_ = b[28 + n:28 + n + m]
    return j, bin_

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
def accessor(j, bin_, i):
    a = j['accessors'][i]; bv = j['bufferViews'][a['bufferView']]
    dt = np.dtype(CT[a['componentType']]); nc = NC[a['type']]
    off = bv.get('byteOffset', 0) + a.get('byteOffset', 0); stride = bv.get('byteStride', 0)
    if stride and stride != dt.itemsize * nc:
        raw = np.frombuffer(bin_, np.uint8, stride * a['count'], off).reshape(a['count'], stride)[:, :dt.itemsize * nc]
        return np.ascontiguousarray(raw).view(dt).reshape(a['count'], nc)
    return np.frombuffer(bin_, dt, a['count'] * nc, off).reshape(a['count'], nc)

def image_bytes(j, bin_, i):
    bv = j['bufferViews'][j['images'][i]['bufferView']]; o = bv.get('byteOffset', 0)
    return bin_[o:o + bv['byteLength']]

def save(path, j, bin_, replace=None, add=None):
    """replace: {image index: png bytes}; add: [(name, png bytes)] -> returns the new image indices.
    The binary chunk is rebuilt view by view, so offsets stay consistent."""
    replace = replace or {}; add = add or []
    views = j['bufferViews']; img_of = {im['bufferView']: k for k, im in enumerate(j['images'])}
    out = bytearray()
    for vi, bv in enumerate(views):
        o = bv.get('byteOffset', 0); data = bin_[o:o + bv['byteLength']]
        if vi in img_of and img_of[vi] in replace: data = replace[img_of[vi]]
        while len(out) % 4: out.append(0)
        bv['byteOffset'] = len(out); bv['byteLength'] = len(data); out += data
    new = []
    for name, data, *mime in add:   # (name, bytes) is a PNG; (name, bytes, mime type) for anything else
        while len(out) % 4: out.append(0)
        views.append({'buffer': 0, 'byteOffset': len(out), 'byteLength': len(data)}); out += data
        j['images'].append({'name': name, 'mimeType': mime[0] if mime else 'image/png', 'bufferView': len(views) - 1}); new.append(len(j['images']) - 1)
    while len(out) % 4: out.append(0)
    j['buffers'][0]['byteLength'] = len(out)
    js = json.dumps(j, separators=(',', ':')).encode()
    while len(js) % 4: js += b' '
    with open(path, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(out)))
        f.write(struct.pack('<II', len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack('<II', len(out), 0x004E4942)); f.write(out)
    return new
