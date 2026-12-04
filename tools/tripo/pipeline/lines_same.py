"""Whether the lid or mouth lines just extracted are the ones a person approved, within LINE_TOL px (8).
python lines_same.py DIR [--save]   (--save: before extracting again; DIR/check_lines.txt: now; DIR/approved: the md5 of the approved lines; DIR/approved_lines.txt: them)
Exit 0 (and DIR/approved updated to the new lines' md5) when they are the approved lines or within LINE_TOL px of them; else 1.
Why: the lines are kept
in pixels of a camera placed on the fitted head's eyeballs, so every change upstream (the fit, the parts, the decimation) moved
them 3-7 px and the md5 asked the person again for the same lines."""
import hashlib, os, shutil, sys
import numpy as np
D = sys.argv[1]; TOL = float(os.environ.get('LINE_TOL', 8))
if sys.argv[2:] == ['--save']:   # before the lines are extracted again: keep the approved ones (a folder approved by md5 alone)
    if os.path.exists(f'{D}/check_lines.txt') and os.path.exists(f'{D}/approved') and not os.path.exists(f'{D}/approved_lines.txt') \
            and hashlib.md5(open(f'{D}/check_lines.txt').read().encode()).hexdigest() == open(f'{D}/approved').read().strip():
        shutil.copy(f'{D}/check_lines.txt', f'{D}/approved_lines.txt')
    sys.exit(0)
now = open(f'{D}/check_lines.txt').read()
md5 = hashlib.md5(now.encode()).hexdigest()
ok_md5 = open(f'{D}/approved').read().strip() if os.path.exists(f'{D}/approved') else ''
if md5 == ok_md5:
    shutil.copy(f'{D}/check_lines.txt', f'{D}/approved_lines.txt'); sys.exit(0)
if not os.path.exists(f'{D}/approved_lines.txt'):
    sys.exit(1)
rd = lambda t: [np.array(r.split(), float) for r in t.splitlines() if r.strip()]
a, b = rd(open(f'{D}/approved_lines.txt').read()), rd(now)
if len(a) != len(b) or any(len(x) != len(y) for x, y in zip(a, b)):
    print('LINES changed shape'); sys.exit(1)
d = max(float(np.abs(x - y).max()) for x, y in zip(a, b))
if d > TOL:
    print('LINES moved %.0f px from the approved ones (more than %g)' % (d, TOL)); sys.exit(1)
open(f'{D}/approved', 'w').write(md5 + '\n')
print('LINES the approved ones, moved %.0f px at most' % d)
