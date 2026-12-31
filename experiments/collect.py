"""Stack the PNG folders produced with different seeds into the (K, 3, H, W) arrays read by evaluate.py."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', nargs='+', required=True, help='one folder per seed'); p.add_argument('--lr', required=True, help='LR folder given to the generator')
    p.add_argument('--scale', type=int, default=4); p.add_argument('--out', required=True)
    a = p.parse_args(argv); Path(a.out).mkdir(parents=True, exist_ok=True); n = 0
    for lr in sorted(Path(a.lr).glob('*.png')):
        w, h = (a.scale*v for v in Image.open(lr).size)
        g = [np.asarray(Image.open(Path(s)/lr.name).convert('RGB'), dtype=np.float32).transpose(2, 0, 1) for s in a.seeds]
        if any(x.shape != (3, h, w) for x in g):
            raise SystemExit(f'{lr.name}: expected {(3, h, w)}, got {[x.shape for x in g]}. Do not resize: check the --upscale option.')
        if any(np.array_equal(g[i], g[j]) for i in range(len(g)) for j in range(i)):
            raise SystemExit(f'{lr.name}: two seeds gave the same image; twins must use different seeds.')
        np.save(Path(a.out)/f'{lr.stem}.npy', np.stack(g).astype(np.float16)); n += 1
    print(n, 'images,', len(a.seeds), 'seeds ->', a.out)

if __name__ == '__main__':
    main()
