"""Robustness check: same protocol with a Hann-windowed Fourier transform instead of the DCT (kappa fitted with HR)."""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twingsd import Degradation, fit_kappa, above_lr_nyquist
from twingsd.twin import luma
from experiments.common import read_hr
from experiments.summarize import gsd

def ring_correlation(a, b, n=32):
    h, w = a.shape; win = np.outer(np.hanning(h), np.hanning(w))
    f = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None]); idx = np.minimum((f/0.5*n).astype(int), n)
    A, B = (np.fft.fft2((x - x.mean())*win) for x in (a, b)); s = lambda z: np.bincount(idx.ravel(), z.ravel(), n + 1)[:n]
    return s((A*B.conj()).real)/np.sqrt(s(np.abs(A)**2)*s(np.abs(B)**2))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--list', required=True); p.add_argument('--samples', required=True); p.add_argument('--scale', type=int, default=4)
    p.add_argument('--size', type=int, default=256); p.add_argument('--stop', type=int); p.add_argument('--out', required=True); a = p.parse_args()
    H, R, F = Degradation(a.scale), [], []
    for f in [l.strip() for l in open(a.list) if l.strip()][:a.stop]:
        hr = read_hr(f, a.scale, a.size or None); y = H.degrade(hr, quantize=True)
        g = luma(np.stack([H.project(x, y) for x in np.load(Path(a.samples)/(Path(f).stem + '.npy')).astype(float)[:3]]))
        R.append(ring_correlation(g[0], g[1])); F.append(ring_correlation(g[2], luma(hr)))
    R, F, m = np.clip(R, 1e-9, 1), np.array(F), above_lr_nyquist(32, a.scale); k = fit_kappa(R, F, m); me, pr = gsd(F), gsd(R**k)
    out = dict(kappa_hr=k, spearman=float(spearmanr(me, pr)[0]), mape=float(100*np.mean(np.abs(pr/me - 1))), n=len(R)); print(out); json.dump(out, open(a.out, 'w'), indent=1)

if __name__ == '__main__':
    main()
