# Writes a JPEG-compressed copy (PIL, given quality) of an image folder tree <src>/<class>/<img> to <dst>.
import os, sys, time
from PIL import Image
def main():
    src, dst, q = sys.argv[1], sys.argv[2], int(sys.argv[3])
    items = [(c, f) for c in sorted(os.listdir(src)) if os.path.isdir(os.path.join(src, c))
             for f in sorted(os.listdir(os.path.join(src, c))) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    t0 = last = time.time()
    for i, (c, f) in enumerate(items, 1):
        os.makedirs(os.path.join(dst, c), exist_ok=True)
        out = os.path.join(dst, c, os.path.splitext(f)[0] + '.jpg')
        if not os.path.exists(out):
            Image.open(os.path.join(src, c, f)).convert('RGB').save(out + '.tmp', 'JPEG', quality=q)
            os.replace(out + '.tmp', out)
        if time.time() - last > 15 or i == len(items):
            last = time.time(); print(f'  [jpeg q{q}] {dst}: {i}/{len(items)}  {last - t0:.0f} s', flush=True)
    n = sum(len(fs) for _, _, fs in os.walk(dst))
    if n != len(items): sys.exit(f'!! {dst}: {n} files, expected {len(items)}')
    print(f'  done {dst}: {n} images', flush=True)
if __name__ == '__main__':
    main()
