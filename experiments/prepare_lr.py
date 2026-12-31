"""Write the LR inputs of an external generator (StableSR, ...) as PNG files.

<out>/LR       LR = Q(H HR), the usual synthetic protocol
<out>/LR_wald  Q(H LR), the reduced-resolution input used to fit kappa without HR
<out>/list.txt the HR files, in evaluation order
"""
import argparse, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twingsd import Degradation
from experiments.common import read_hr, crop_multiple

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hr', help='folder of HR images (searched recursively)'); p.add_argument('--list', help='or a text file, one HR image per line'); p.add_argument('--out', required=True)
    p.add_argument('--scale', type=int, default=4); p.add_argument('--size', type=int, default=0); p.add_argument('--per-class', type=int, default=0)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args(argv)
    if a.list:
        files = [Path(l.strip()) for l in open(a.list) if l.strip()]
    else:
        files = sorted(f for f in Path(a.hr).rglob('*') if f.suffix.lower() in ('.png', '.tif', '.tiff', '.jpg', '.jpeg', '.bmp'))
    if len({f.stem for f in files}) != len(files):
        raise SystemExit('image names must be unique')
    if a.size:                                                          # some UCMerced images are smaller than 256x256
        ok = [f for f in files if min(Image.open(f).size) >= a.size]; print(len(files) - len(ok), 'images smaller than', a.size, 'skipped'); files = ok
    if a.per_class:                                                     # class = file name without digits
        from experiments.common import scene_class
        rng, by = np.random.default_rng(a.seed), {}
        for f in files: by.setdefault(scene_class(f), []).append(f)
        files = sorted(f for v in by.values() for f in rng.permutation(np.array(v, dtype=object))[:a.per_class])
    H, out = Degradation(a.scale), Path(a.out); (out/'LR').mkdir(parents=True, exist_ok=True); (out/'LR_wald').mkdir(exist_ok=True)
    png = lambda x, d: Image.fromarray(x.astype(np.uint8).transpose(1, 2, 0)).save(d)
    for f in files:
        y = H.degrade(read_hr(f, a.scale, a.size or None), quantize=True)
        png(y, out/'LR'/f'{f.stem}.png'); png(H.degrade(crop_multiple(y, a.scale), quantize=True), out/'LR_wald'/f'{f.stem}.png')
    (out/'list.txt').write_text('\n'.join(map(str, files)) + '\n'); print(len(files), 'images ->', out)

if __name__ == '__main__':
    main()
