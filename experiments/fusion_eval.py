"""PSNR and SSIM of ring-wise fusion against its ingredients. Gains use twins and kappa only; no HR image."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
from skimage.metrics import structural_similarity
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twingsd import Degradation, ring_statistics, ring_gain, oracle_gain, fuse
from twingsd.twin import luma
from experiments.common import read_hr

def metrics(x, hr, b):
    x = np.clip(np.round(x), 0, 255); c = (slice(b, -b),)*2
    X, T = luma(x)[c] + 16, luma(hr)[c] + 16
    d = (x - hr)[:, b:-b, b:-b]
    return dict(PSNR_Y=10*np.log10(255**2/((X - T)**2).mean()), PSNR_RGB=10*np.log10(255**2/(d**2).mean()),
                SSIM_Y=structural_similarity(X, T, data_range=255, gaussian_weights=True, sigma=1.5, use_sample_covariance=False))

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--list', required=True); p.add_argument('--samples', required=True); p.add_argument('--regression', required=True)
    p.add_argument('--kappa', type=float, required=True); p.add_argument('--scale', type=int, default=4); p.add_argument('--rings', type=int, default=32)
    p.add_argument('--size', type=int, default=256); p.add_argument('--start', type=int, default=0); p.add_argument('--stop', type=int); p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    H = Degradation(a.scale); load = lambda d, f: np.load(Path(d)/(Path(f).stem + '.npy')).astype(np.float64)
    files = [l.strip() for l in open(a.list) if l.strip()][a.start:a.stop]
    files = [f for f in files if (Path(a.samples)/(Path(f).stem + '.npy')).exists()]
    data, stats = [], {'bicubic': [], 'network': []}
    for f in files:
        hr = read_hr(f, a.scale, a.size or None); y = H.degrade(hr, quantize=True)
        g = np.stack([H.project(x, y) for x in load(a.samples, f)])
        reg = dict(bicubic=H.project(H.upsample(y), y), network=H.project(load(a.regression, f), y))
        st = {k: ring_statistics(luma(g), a.rings, reference=luma(v), truth=luma(hr)) for k, v in reg.items()}
        for k in reg: stats[k].append(st[k])
        data.append((f, hr.astype(np.float32), y, g.mean(0).astype(np.float32), g[0].astype(np.float32), {k: v.astype(np.float32) for k, v in reg.items()}, st))
    orc = {k: oracle_gain(v) for k, v in stats.items()}
    sca = {k: float(np.clip(sum(s['S'].sum() for s in v)/sum(s['M'].sum() for s in v), 0, 1)) for k, v in stats.items()}
    rows = []
    for f, hr, y, m, one, reg, st in data:
        out = {('generative', 'one sample'): one, ('generative', 'mean of K'): m}
        for k, xr in reg.items():
            out[k, 'regression'] = xr
            out[k, 'scalar weight (HR)'] = xr + sca[k]*(m - xr)
            out[k, 'ring gain, kappa=1'] = fuse(xr, m, ring_gain(st[k], 1.0))
            out[k, 'ring gain, kappa'] = fuse(xr, m, ring_gain(st[k], a.kappa))
            out[k, 'ring gain, HR oracle'] = fuse(xr, m, orc[k])
        for (b, n), x in out.items():
            rows.append(dict(image=Path(f).stem, branch=b, method=n, **metrics(H.project(x, y), hr, a.scale)))
    T = pd.DataFrame(rows); T.to_csv(a.out, index=False)
    S = T.groupby(['branch', 'method'], sort=False)[['PSNR_Y', 'SSIM_Y', 'PSNR_RGB']].mean()
    print(S.round(4).to_string()); print('scalar weights', sca)
    return T

if __name__ == '__main__':
    main()
