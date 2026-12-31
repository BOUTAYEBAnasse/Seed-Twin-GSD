"""Reduced-resolution calibration in the regime of use: several small inputs share one canvas of the size of a real LR image.

A generator that enlarges every input to a fixed working size (StableSR: 512 pixels) treats a small image differently from a
real one. Here the reduced images are mirrored at their borders and assembled into a canvas that has the size of the LR images
themselves, so that the generator applies the same magnification in calibration and in use. No HR image is involved.

build  <in>/LR_wald/*.png          -> <in>/LR_mosaic/mosaic_<id>.png and <in>/mosaic.json
split  one output folder per seed  -> <out>/<image>.npy, arrays (K, 3, h*scale, w*scale) read by evaluate.py
"""
import argparse, json, zlib
from pathlib import Path
import numpy as np
from PIL import Image

def grid_size(scale):
    """Tiles per side: 2 at x3 and x4 (mirrored borders of about half a tile), 1 at x2, where a tile is half the canvas."""
    return 1 if scale == 2 else 2

def cells(H, W, h, w, g):
    """(top, left, cell height, cell width, tile top, tile left) of the g x g cells of an H x W canvas."""
    r, c = [i*H//g for i in range(g + 1)], [i*W//g for i in range(g + 1)]
    return [(r[i], c[j], r[i+1] - r[i], c[j+1] - c[j], r[i] + (r[i+1] - r[i] - h)//2, c[j] + (c[j+1] - c[j] - w)//2) for i in range(g) for j in range(g)]

def assemble(tiles, H, W, g):
    """tiles: arrays (h, w, 3), repeated if there are fewer than g*g."""
    h, w = tiles[0].shape[:2]; canvas = np.zeros((H, W, 3), tiles[0].dtype)
    for k, (t, l, ch, cw, a, b) in enumerate(cells(H, W, h, w, g)):
        canvas[t:t + ch, l:l + cw] = np.pad(tiles[k % len(tiles)], ((a - t, t + ch - a - h), (b - l, l + cw - b - w), (0, 0)), mode='symmetric')
    return canvas

def build(folder, scale):
    d = Path(folder); g = grid_size(scale); out = d/'LR_mosaic'; out.mkdir(exist_ok=True); groups, plan = {}, {}
    for old in out.glob('mosaic_*.png'): old.unlink()
    for name in [Path(l.strip()).stem for l in open(d/'list.txt') if l.strip()]:
        full, red = Image.open(d/'LR'/f'{name}.png').size, Image.open(d/'LR_wald'/f'{name}.png').size
        groups.setdefault((full, red), []).append(name)
    for ((W, H), (w, h)), names in groups.items():
        for i in range(0, len(names), g*g):
            part = names[i:i + g*g]; key = f'mosaic_{zlib.crc32("|".join(part).encode()):08x}'       # the name follows the content
            x = [np.asarray(Image.open(d/'LR_wald'/f'{n}.png').convert('RGB')) for n in part]
            Image.fromarray(assemble(x, H, W, g)).save(out/f'{key}.png')
            plan[key] = dict(names=part, tiles=[[a, b, h, w] for *_, a, b in cells(H, W, h, w, g)][:len(part)], size=[H, W])
    json.dump(plan, open(d/'mosaic.json', 'w'), indent=1); print(len(plan), 'mosaics of', g*g, 'images ->', out); return plan

def split(folder, seeds, scale, out):
    plan = json.load(open(Path(folder)/'mosaic.json')); out = Path(out); out.mkdir(parents=True, exist_ok=True); n = 0
    for key, p in plan.items():
        g = [np.asarray(Image.open(Path(s)/f'{key}.png').convert('RGB'), dtype=np.float32).transpose(2, 0, 1) for s in seeds]
        want = (3, p['size'][0]*scale, p['size'][1]*scale)
        if any(x.shape != want for x in g):
            raise SystemExit(f'{key}: expected {want}, got {[x.shape for x in g]}')
        if any(np.array_equal(g[i], g[j]) for i in range(len(g)) for j in range(i)):
            raise SystemExit(f'{key}: two seeds gave the same image; twins must use different seeds.')
        for name, (a, b, h, w) in zip(p['names'], p['tiles']):
            a, b, h, w = (v*scale for v in (a, b, h, w))
            np.save(out/f'{name}.npy', np.stack([x[:, a:a + h, b:b + w] for x in g]).astype(np.float16)); n += 1
    print(n, 'images,', len(seeds), 'seeds ->', out)

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('action', choices=('build', 'split')); p.add_argument('--input', required=True, help='folder written by prepare_lr.py')
    p.add_argument('--scale', type=int, default=4); p.add_argument('--seeds', nargs='+'); p.add_argument('--out'); a = p.parse_args(argv)
    return build(a.input, a.scale) if a.action == 'build' else split(a.input, a.seeds, a.scale, a.out)

if __name__ == '__main__':
    main()
