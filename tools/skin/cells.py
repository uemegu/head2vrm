"""Hashed cells and noise in 3D, and the shapes of the fine colour detail (shared by skin_micro.py and patch_sim.py)."""
import numpy as np

# --- hashed cells in 3D ----------------------------------------------------------------------------------------------
def hash3(c, salt):
    h = (c[:, 0].astype(np.uint32) * np.uint32(73856093)) ^ (c[:, 1].astype(np.uint32) * np.uint32(19349663)) ^ (c[:, 2].astype(np.uint32) * np.uint32(83492791)) ^ np.uint32((salt * 2654435761) & 0xffffffff)
    h ^= h >> 15; h *= np.uint32(0x2c1b3c6d); h ^= h >> 12; h *= np.uint32(0x297a2d39); h ^= h >> 15
    return h
def rnd(h, k): return ((h * np.uint32(1664525 + 2 * k * 7919) + np.uint32(1013904223 + k * 104729)) >> np.uint32(8)).astype(np.float32) / 16777216
def worley(q, salt):
    """q: points in cell units. Returns F1, F2 (distances to the nearest two sites) and two random numbers of the nearest site."""
    base_c = np.floor(q).astype(np.int32); fr = q - base_c
    f1 = np.full(len(q), 9, np.float32); f2 = f1.copy(); r1 = np.zeros(len(q), np.float32); r2 = r1.copy()
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                o = np.array([dx, dy, dz], np.int32); h = hash3(base_c + o, salt)
                d = np.sqrt((o[0] + rnd(h, 1) - fr[:, 0]) ** 2 + (o[1] + rnd(h, 2) - fr[:, 1]) ** 2 + (o[2] + rnd(h, 3) - fr[:, 2]) ** 2)
                nearer = d < f1
                f2 = np.where(nearer, f1, np.minimum(f2, d)); r1 = np.where(nearer, rnd(h, 4), r1); r2 = np.where(nearer, rnd(h, 5), r2); f1 = np.where(nearer, d, f1)
    return f1, f2, r1, r2
def vnoise(q, salt):
    c = np.floor(q).astype(np.int32); f = q - c; f = f * f * (3 - 2 * f); out = 0
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                wgt = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out = out + wgt * rnd(hash3(c + np.array([dx, dy, dz], np.int32), salt), 1)
    return out
def fbm(q, salt, oct=4):
    s = 0; a = 1; n = 0
    for k in range(oct): s = s + a * vnoise(q * 2 ** k, salt + k); n += a; a *= 0.5
    return s / n - 0.5

# --- fine colour detail: what a photo at 0.2-0.3 mm per pixel shows below half a millimetre ----------------------------
DOT_C = np.array([0.10, 0.14, 0.15], np.float32); LINE_C = np.array([0.04, 0.05, 0.05], np.float32)
BUMP_C = np.array([0.05, 0.05, 0.045], np.float32); GRAIN_C = 0.06
def dot_shape(d, r1, r2, keep, dkeep, drad):
    """A dark dot on some of the pores. d: distance to the pore's site in cells; keep: which sites are pores."""
    q = (r2 * 7.13) % 1
    return np.where((r1 < keep) & (q < dkeep), np.exp(-(d / ((0.078 + 0.054 * r2) * drad)) ** 2), 0)
def line_shape(f1, f2, w): return np.exp(-((f2 - f1) / w) ** 2)
def bump_shape(bd, b1, b2, keep, rad): return np.where(b1 < keep, np.exp(-(bd / ((0.14 + 0.08 * b2) * rad)) ** 2), 0)
def fine_log(dot, line, bump, grain, T, rim=0):
    """log of the colour's multiplier, [N, 3]. T: dict of amounts (dots, lines, bumps, grain)."""
    c = lambda a: np.asarray(a, np.float32)[:, None]        # the amounts may be one number or one per point
    return (-c(T['dots'] * dot) * DOT_C - c(T['lines'] * line) * LINE_C + c(T.get('rims', 0) * rim) * RIM_C + c(T['bumps'] * bump) * BUMP_C + c(T['grain'] * grain) * GRAIN_C)
# light as well as dark: a paler rim along each line, as a lit groove has
RIM_C = np.array([0.045, 0.05, 0.05], np.float32)
def rim_shape(f1, f2, w): return np.exp(-((f2 - f1) / (2.6 * w)) ** 2) - np.exp(-((f2 - f1) / w) ** 2)
# the same pattern at the same strength all over the face reads as a print: each part's amount drifts by itself, in patches of 1-3 cm
MOD = ('dots', 'lines', 'bumps', 'grain')
def fine_mods(p, S): return {k: np.clip(1 + 1.8 * fbm(p / 14.0, S + 51 + i, 2), 0.3, 1.7) for i, k in enumerate(MOD)}
def with_mods(T, mod):
    T = dict(T)
    for k in MOD: T[k] = T[k] * mod[k]
    T['rims'] = T.get('rims', 0) * mod['lines']
    return T

# --- the furrow net of the fine (face) map: small cells, and not every edge drawn (closed, even cells read as scales) ---
NET = 0.42; NET_FH = 0.60; NET_LID = 0.40; NET_W = 0.16      # cell sizes [mm] on the cheeks / forehead (longer across) / lids; line width in cells
def net_break(p, salt):
    """0.3-1: how much of the net shows here, in patches of a millimetre or two."""
    t = np.clip((fbm(p / 1.4, salt, 2) + 0.5 - 0.3) / 0.4, 0, 1)
    return 0.3 + 0.7 * t * t * (3 - 2 * t)
