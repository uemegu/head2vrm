"""The check sheet of the skin step: before on the left, after on the right, one row per view.

  python sheet.py <dir with before_*.png and after_*.png>   ->   <dir>/check.jpg
"""
import sys
from PIL import Image, ImageDraw
d = sys.argv[1]; views = ['front', 'cheek_l', 'cheek_r', 'brow']; n = 760
s = Image.new('RGB', (n * 2 + 10, (n + 10) * len(views) - 10), 'white')
for r, v in enumerate(views):
    for c, t in enumerate(('before', 'after')):
        s.paste(Image.open(f'{d}/{t}_{v}.png').convert('RGB').resize((n, n), Image.LANCZOS), (c * (n + 10), r * (n + 10)))
ImageDraw.Draw(s).text((12, 8), 'before', fill='white'); ImageDraw.Draw(s).text((n + 22, 8), 'after', fill='white')
s.save(f'{d}/check.jpg', quality=93); print('SKIN_CHECK sheet', f'{d}/check.jpg')
