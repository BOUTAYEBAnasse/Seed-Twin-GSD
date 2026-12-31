"""Trusted GSD of a super-resolved product from the product, its twin (another seed) and kappa.

python -m twingsd.cli --product sr_seed1.tif --twin sr_seed2.tif --lr lr.tif --scale 4 --gsd 0.3 --kappa 2.6 --map trusted_gsd.tif

The map is written as float32 metres. With rasterio and a georeferenced product, it keeps the georeference.
"""
import argparse, json
import numpy as np
from .operators import Degradation
from .twin import luma, frc, trusted_gsd, NYQUIST
from .calibration import predict
from .local import band_edges, local_statistics, gsd_map

def read(path):
    try:
        import rasterio
        with rasterio.open(path) as d:
            x = d.read(); profile = d.profile
            return (x[:3] if x.shape[0] >= 3 else np.repeat(x[:1], 3, 0)).astype(float), profile
    except ImportError:
        from PIL import Image
        return np.asarray(Image.open(path).convert('RGB'), dtype=float).transpose(2, 0, 1), None

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--product', required=True); p.add_argument('--twin', required=True)
    p.add_argument('--lr', help='LR input; if given, both images are projected onto {Hx = y} first (8-bit data)')
    p.add_argument('--scale', type=int, required=True); p.add_argument('--gsd', type=float, required=True, help='nominal GSD of the product, in metres')
    p.add_argument('--kappa', type=float, required=True); p.add_argument('--tau', type=float, default=.5); p.add_argument('--mtf', type=float)
    p.add_argument('--window', type=int, default=32); p.add_argument('--map')
    a = p.parse_args(argv)
    (x1, prof), (x2, _) = read(a.product), read(a.twin)
    if x1.shape != x2.shape:
        raise SystemExit(f'product {x1.shape} and twin {x2.shape} differ in size')
    if np.array_equal(x1, x2):
        raise SystemExit('product and twin are identical: they must come from different seeds')
    if a.lr:
        y, H = read(a.lr)[0], Degradation(a.scale, a.mtf); x1, x2 = H.project(x1, y), H.project(x2, y)
    G = luma(np.stack([x1, x2])); R = frc(G[0], G[1], 32)
    out = dict(nominal_gsd=a.gsd, lr_gsd=a.gsd*a.scale, trusted_gsd=round(float(trusted_gsd(predict(R, a.kappa), a.gsd, a.tau)), 3),
               finest_gsd_allowed_by_the_bound=round(float(trusted_gsd(predict(R, .5), a.gsd, a.tau)), 3), kappa=a.kappa, tau=a.tau)
    if a.map:
        e = band_edges(a.scale); st = local_statistics(G, e, a.window)
        A = np.maximum(st['A'], 0); m = gsd_map((A/np.maximum(A + st['V'], 1e-9))**a.kappa, e, a.gsd, a.tau).astype(np.float32)
        out['share_of_pixels_finer_than_twice_nominal'] = round(float((m <= 2*a.gsd).mean()), 3)
        if prof is not None and a.map.lower().endswith(('.tif', '.tiff')):
            import rasterio
            prof = {k: v for k, v in prof.items() if k in ('width', 'height', 'crs', 'transform')}
            with rasterio.open(a.map, 'w', driver='GTiff', count=1, dtype='float32', compress='deflate', **prof) as d:
                d.write(m, 1); d.set_band_description(1, 'trusted GSD (m)')
        else:
            from PIL import Image
            Image.fromarray(m).save(a.map if a.map.lower().endswith(('.tif', '.tiff')) else a.map + '.tif')
    print(json.dumps(out, indent=1)); return out

if __name__ == '__main__':
    main()
