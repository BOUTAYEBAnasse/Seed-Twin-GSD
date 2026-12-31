"""Evaluate one configuration (generator, data set) and write every per-image quantity to <out>.npz.

Protocol: seeds 1 and 2 are the twins. The correlation with the HR image is measured on seed 3, which is not
used by any prediction. HR images are used for validation only; the reduced-resolution protocol (arrays r_*)
replaces the truth with the LR image, so that kappa can be fitted without any HR image.
"""
import argparse, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twingsd import Degradation, ring_statistics, frc, band_edges
from twingsd.twin import luma
from twingsd.local import band_images
from twingsd.baselines import spectral_resolution, high_frequency_ratio
from experiments.common import read_hr, scene_class, crop_multiple

def local_blocks(G, t, edges, win):
    """Block-wise twin correlation, true correlation of seed 3 and competing indicators; (bands, h, w) each."""
    B, T = band_images(G[:3], edges), band_images(t, edges)
    s = slice(win//2, None, win)
    box = lambda z: uniform_filter(z, size=(0, win, win))[:, s, s]
    e = [box(B[:, i]**2) for i in range(3)]
    sd = uniform_filter(np.abs(G[0] - G[1])/np.sqrt(2), win)[s, s]
    return dict(R=box(B[:, 0]*B[:, 1])/np.sqrt(np.maximum(e[0]*e[1], 1e-12)),
                F=box(B[:, 2]*T)/np.sqrt(np.maximum(e[2]*box(T**2), 1e-12)),
                P=(e[0] + e[1])/2, sd=np.broadcast_to(sd, e[0].shape),
                err=np.sqrt(uniform_filter((G[2] - t)**2, win)[s, s])[None])

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--list', required=True); p.add_argument('--samples', required=True)
    p.add_argument('--reduced'); p.add_argument('--regression', help='directory of regression estimates (SwinIR, HAUNet, ...)')
    p.add_argument('--scale', type=int, default=4); p.add_argument('--mtf', type=float)
    p.add_argument('--rings', type=int, default=32); p.add_argument('--bands', type=int, default=6)
    p.add_argument('--window', type=int, default=32); p.add_argument('--size', type=int, default=256, help='centre crop; 0 keeps the full image')
    p.add_argument('--start', type=int, default=0); p.add_argument('--stop', type=int); p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    H = Degradation(a.scale, a.mtf); edges = band_edges(a.scale, a.bands)
    load = lambda d, f: np.load(Path(d)/(Path(f).stem + '.npy')).astype(np.float64)
    files = [l.strip() for l in open(a.list) if l.strip()][a.start:a.stop]
    files = [f for f in files if (Path(a.samples)/(Path(f).stem + '.npy')).exists()]
    out = {}
    def push(**k):
        for n, v in k.items():
            out.setdefault(n, []).append(v)
    for f in files:
        hr = read_hr(f, a.scale, a.size or None); y = H.degrade(hr, quantize=True)
        g = np.stack([H.project(x, y) for x in load(a.samples, f)])
        G, t = luma(g), luma(hr)
        if len(G) < 3:
            raise ValueError('three seeds are needed: two twins and one held-out sample')
        push(R=frc(G[0], G[1], a.rings), F=frc(G[2], t, a.rings),
             sharp=spectral_resolution(G[0], a.scale, a.rings), hf=high_frequency_ratio(G[0], a.scale),
             sd=np.abs(G[0] - G[1]).mean()/np.sqrt(2),
             twin_mse=((G[0] - G[1])**2).mean(), true_mse=((G[2] - t)**2).mean())
        st = ring_statistics(G, a.rings, truth=t); push(**{'full_' + k: st[k] for k in 'AVMSE'})
        push(**{'loc_' + k: v for k, v in local_blocks(G, t, edges, a.window).items()})
        if a.reduced:
            yc = crop_multiple(y, a.scale); y2 = H.degrade(yc, quantize=True)
            r = luma(np.stack([H.project(x, y2) for x in load(a.reduced, f)])); ty = luma(yc)
            n, k = a.rings//2, len(r)                          # calibration: every pair and every seed is used
            push(r_R=np.mean([frc(r[i], r[j], n) for i in range(k) for j in range(i)], 0),
                 r_F=np.mean([frc(z, ty, n) for z in r], 0))
    out = {k: np.array(v) for k, v in out.items()}
    out.update(name=np.array([Path(f).stem for f in files]), cls=np.array([scene_class(f) for f in files]),
               K=len(g), scale=a.scale, edges=edges)
    np.savez_compressed(a.out, **out)
    return out

if __name__ == '__main__':
    main()
