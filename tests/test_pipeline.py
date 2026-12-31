"""End-to-end run on synthetic images with a fake generator: PNG seeds -> arrays -> statistics -> summary."""
import tempfile, unittest
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from experiments import prepare_lr, collect, evaluate, summarize
from twingsd import Degradation

class Pipeline(unittest.TestCase):
    def test_everything(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); (t/'HR').mkdir()
            for i in range(6):
                x = 128 + 60*gaussian_filter(rng.standard_normal((3, 130, 134)), (0, 1.2, 1.2))/.25
                Image.fromarray(np.clip(x, 0, 255).astype(np.uint8).transpose(1, 2, 0)).save(t/'HR'/f'scene{"ab"[i % 2]}{i}.png')
            prepare_lr.main(['--hr', str(t/'HR'), '--out', str(t/'in'), '--size', '128'])
            H = Degradation(4)
            for part in ('LR', 'LR_wald'):
                for s in range(3):
                    d = t/part/f'seed{s}'; d.mkdir(parents=True)
                    for f in (t/'in'/part).glob('*.png'):
                        y = np.asarray(Image.open(f), float).transpose(2, 0, 1)
                        g = H.upsample(y) + 12*rng.standard_normal((3, 4*y.shape[1], 4*y.shape[2]))
                        Image.fromarray(np.clip(g, 0, 255).astype(np.uint8).transpose(1, 2, 0)).save(d/f.name)
                collect.main(['--seeds', *[str(t/part/f'seed{s}') for s in range(3)], '--lr', str(t/'in'/part), '--out', str(t/(part + '_npy'))])
            D = evaluate.main(['--list', str(t/'in'/'list.txt'), '--samples', str(t/'LR_npy'), '--reduced', str(t/'LR_wald_npy'), '--size', '128',
                               '--out', str(t/'toy_fake.npz'), '--window', '32'])
            self.assertEqual(D['R'].shape, (6, 32))
            S = summarize.main([str(t/'toy_fake.npz'), '--out', str(t/'s.json'), '--bootstrap', '20'])['toy_fake']
            self.assertLess(S['bound_worst_margin'], .15)
            self.assertGreaterEqual(S['kappa_hr'], .5)

if __name__ == '__main__':
    unittest.main()
