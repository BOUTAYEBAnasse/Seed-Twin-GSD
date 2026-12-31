"""Mosaics: same size as a real input, exact recovery of every tile, no influence of the neighbours inside a tile."""
import json, sys, tempfile, unittest
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import mosaic

class Mosaic(unittest.TestCase):
    def test_round_trip(self):
        rng = np.random.default_rng(0)
        for s, L in ((2, 300), (3, 200), (4, 150), (2, 128), (3, 85), (4, 64)):
            with tempfile.TemporaryDirectory() as t:
                t = Path(t); n = L//s; X = {}
                for d in ('LR', 'LR_wald'): (t/d).mkdir()
                for i in range(6):
                    X[f'a{i}'] = rng.integers(0, 256, (n, n, 3), dtype=np.uint8)
                    Image.fromarray(X[f'a{i}']).save(t/'LR_wald'/f'a{i}.png'); Image.fromarray(np.zeros((L, L, 3), np.uint8)).save(t/'LR'/f'a{i}.png')
                (t/'list.txt').write_text('\n'.join(f'/x/{k}.tif' for k in X))
                plan = mosaic.build(t, s); self.assertEqual(sum(len(p['names']) for p in plan.values()), 6)
                for k in (1, 2):                                          # stand-in generator: pixel replication and a seed-dependent offset
                    (t/f's{k}').mkdir()
                    for key in plan:
                        x = Image.open(t/'LR_mosaic'/f'{key}.png'); self.assertEqual(x.size, (L, L))
                        Image.fromarray((np.asarray(x)//2 + k).repeat(s, 0).repeat(s, 1)).save(t/f's{k}'/f'{key}.png')
                mosaic.split(t, [t/'s1', t/'s2'], s, t/'out')
                for name, x in X.items():
                    g = np.load(t/'out'/f'{name}.npy'); want = (x//2).repeat(s, 0).repeat(s, 1).transpose(2, 0, 1)
                    np.testing.assert_array_equal(g[0], want + 1); np.testing.assert_array_equal(g[1], want + 2)

    def test_same_as_resshift_layout(self):
        """At x4 on 64-pixel inputs the canvas is the one used for ResShift: 16-pixel tiles mirrored by 8 pixels."""
        x = [np.random.default_rng(i).integers(0, 256, (16, 16, 3), dtype=np.uint8) for i in range(4)]
        want = np.zeros((64, 64, 3), np.uint8)
        for j in range(4): want[32*(j//2):32*(j//2) + 32, 32*(j % 2):32*(j % 2) + 32] = np.pad(x[j], ((8, 8), (8, 8), (0, 0)), mode='symmetric')
        np.testing.assert_array_equal(mosaic.assemble(x, 64, 64, 2), want)

if __name__ == '__main__':
    unittest.main()
