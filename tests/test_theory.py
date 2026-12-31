"""Synthetic checks: the bound must hold for every generator, calibrated or not."""
import unittest
import numpy as np
from twingsd import (Degradation, ring_statistics, twin_frc, truth_bound, frc, trusted_gsd,
                     ring_gain, fuse, oracle_gain)
from twingsd.twin import ring_centers, ring_index
from scipy.fft import dctn, idctn

N, R = 96, 12

def gaussian_field(rng, power, n=1):
    f = np.hypot(*np.meshgrid(np.arange(N)/(2*N), np.arange(N)/(2*N), indexing='ij'))
    s = 100/(1 + (f/0.02)**2)**(power/4)
    return idctn(rng.standard_normal((n, N, N))*s, axes=(-2, -1), norm='ortho')

class Theory(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_ring_energy_is_parseval(self):
        x = self.rng.standard_normal((4, N, N))
        st = ring_statistics(x, R)
        idx = ring_index(N, N, R)
        m = x.mean(0)
        corner = (dctn(m, norm='ortho')**2)[idx == R].sum()
        self.assertAlmostEqual(st['M'].sum() + corner, (m**2).sum(), places=6)

    def test_unbiased_cross_energy(self):
        mu = gaussian_field(self.rng, 2)[0]
        A = np.mean([ring_statistics(mu + gaussian_field(self.rng, 1, 3), R)['A'] for _ in range(60)], 0)
        ref = ring_statistics(np.stack([mu, mu]), R)['A']
        self.assertTrue(np.allclose(A, ref, rtol=.15, atol=.05*ref.max()))

    def test_bound_holds_for_biased_generators(self):
        """truth unrelated, partly related, or equal to the generator mean."""
        mu, other = gaussian_field(self.rng, 2)[0], gaussian_field(self.rng, 2)[0]
        for a in (0., .5, 1.):
            truth = a*mu + (1 - a)*other
            sts = [ring_statistics(mu + gaussian_field(self.rng, 1.2, 4), R, truth=truth) for _ in range(40)]
            pooled = {k: sum(s[k] for s in sts) for k in ('A', 'V', 'M', 'S', 'E')}; pooled['K'] = 4
            true = pooled['S']/np.sqrt(pooled['M']*pooled['E'])
            self.assertTrue(np.all(true <= truth_bound(pooled) + .02))
            if a == 1.:
                self.assertTrue(np.allclose(true, truth_bound(pooled), atol=.02))

    def test_calibrated_generator(self):
        """truth exchangeable with the samples: twin FRC equals FRC with the truth."""
        t, u = 0, 0
        for _ in range(80):
            mu = gaussian_field(self.rng, 2)[0]
            g = mu + gaussian_field(self.rng, 1.5, 3)
            t = t + frc(g[0], g[1], R); u = u + frc(g[0], g[2], R)
        self.assertTrue(np.allclose(t/80, u/80, atol=.04))

    def test_gain_vanishes_for_the_mmse_regression(self):
        mu = gaussian_field(self.rng, 2)[0]
        sts = [ring_statistics(mu + gaussian_field(self.rng, 1.2, 4), R, reference=mu) for _ in range(60)]
        p = {k: sum(s[k] for s in sts) for k in ('A', 'V')}; p['K'] = 4
        self.assertLess(ring_gain(p).max(), .15)

    def test_projection(self):
        for s in (2, 3, 4):
            H = Degradation(s)
            y = H.degrade(self.rng.uniform(80, 160, (3, 96, 96)))
            z = H.project(self.rng.uniform(80, 160, (3, 96, 96)), y)
            self.assertLess(np.abs(H.degrade(z) - y).max(), 1e-6)

    def test_gsd_limits(self):
        self.assertEqual(trusted_gsd(np.ones(32), .3), .3)
        c = (ring_centers(32) < .25).astype(float)
        self.assertAlmostEqual(trusted_gsd(c, .3), .6, delta=.05)

    def test_fuse_extremes(self):
        a, b = self.rng.uniform(0, 255, (2, 3, 32, 32))
        self.assertTrue(np.allclose(fuse(a, b, np.zeros(8)), a)); self.assertTrue(np.allclose(fuse(a, b, np.ones(8)), b))

if __name__ == '__main__':
    unittest.main()
