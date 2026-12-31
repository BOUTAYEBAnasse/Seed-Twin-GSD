"""Local version of the twin statistics: a reliability value per position and frequency band."""
import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import uniform_filter
from .twin import NYQUIST

def band_edges(scale, n_bands=6):
    """n_bands equal bands between the LR Nyquist and the HR Nyquist, in cycles/pixel of the SR grid."""
    return np.linspace(NYQUIST/scale, NYQUIST, n_bands + 1)

def band_images(x, edges):
    """(..., H, W) -> (bands, ..., H, W), ideal radial DCT bands."""
    X = dctn(np.asarray(x, float), axes=(-2, -1), norm='ortho')
    h, w = X.shape[-2:]
    f = np.hypot(np.arange(h)[:, None]/(2*h), np.arange(w)[None]/(2*w))
    return np.stack([idctn(X*((f >= a) & (f < b)), axes=(-2, -1), norm='ortho') for a, b in zip(edges[:-1], edges[1:])])

def local_statistics(samples, edges, window=32, truth=None):
    """Windowed A and V (and S, E with a truth) for luma samples (K, H, W); arrays (bands, H, W)."""
    g = band_images(samples, edges)                                   # bands, K, H, W
    K = g.shape[1]
    box = lambda z: uniform_filter(z, size=(0, window, window), mode='reflect')
    m = g.mean(1)
    M, P = box(m**2), box((g**2).mean(1))
    A = (K*M - P)/(K - 1)
    out = dict(A=A, V=P - A, K=K)
    if truth is not None:
        t = band_images(truth, edges)
        out['S'], out['E'] = box(m*t), box(t**2)
    return out

def gsd_map(rel, edges, pixel_size=1.0, tau=0.5):
    """Per-pixel trusted GSD from rel = R^kappa per band: bands are accepted from coarse to fine until rel < tau."""
    ok = np.cumprod(rel >= tau, axis=0).sum(0)
    return pixel_size*NYQUIST/np.asarray(edges)[ok]
