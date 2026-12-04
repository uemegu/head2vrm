"""Named flecks painted out of the skin (SPOT_CLEAN in face.env: "x,y,r ..." texels of skin_nolash.png, rows from the top).
Within r of each, only the texels darker than the ring round them are filled from their surround (the pores around stay). For
the dots skin_specks.py leaves.
python spot_clean.py SKIN_IN SKIN_OUT "x,y,r x,y,r" """
import sys
import cv2
import numpy as np
src, dst, spec = sys.argv[1:4]
im = cv2.imread(src, cv2.IMREAD_UNCHANGED)
grey = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
mask = np.zeros(grey.shape, np.uint8)
yy, xx = np.mgrid[:grey.shape[0], :grey.shape[1]]
for t in spec.split():
    x, y, r = (int(v) for v in t.split(','))
    win = (slice(y - 2 * r, y + 2 * r + 1), slice(x - 2 * r, x + 2 * r + 1))
    d = np.hypot(xx[win] - x, yy[win] - y)
    ring = np.median(grey[win][(d > r) & (d < 2 * r)])
    m = (d <= r) & (grey[win] < ring - 14)
    mask[win] = np.maximum(mask[win], (m * 255).astype(np.uint8))
    print('SPOT_CLEAN at %d,%d: %d texels darker than the ring (%.0f)' % (x, y, int(m.sum()), ring))
mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)
rgb = cv2.inpaint(im[..., :3], mask, 5, cv2.INPAINT_TELEA)
im[..., :3][mask > 0] = rgb[mask > 0]
cv2.imwrite(dst, im)
