"""Reference-free indicators that only look at one super-resolved image (used for comparison)."""
import numpy as np
from .twin import _spec, _ringsum, ring_index, ring_centers, trusted_frequency, NYQUIST

def spectral_resolution(img, scale, n_rings=32, level=0.5):
    """Sharpness-based effective resolution, in cycles/pixel.

    The amplitude spectrum is compared with the power law fitted below the LR Nyquist frequency (natural images
    follow such a law); the cut-off is the frequency at which the ratio falls below `level`, as an MTF50 would."""
    X = _spec(img); idx = ring_index(*X.shape, n_rings); f = ring_centers(n_rings)
    p = _ringsum(X**2, idx, n_rings)/np.maximum(_ringsum(np.ones_like(X), idx, n_rings), 1)
    m = (f > 0.1*NYQUIST/scale) & (f < 0.9*NYQUIST/scale)
    a, b = np.polyfit(np.log(f[m]), np.log(np.maximum(p[m], 1e-9)), 1)
    return trusted_frequency(np.sqrt(p/np.exp(a*np.log(f) + b)), level, NYQUIST/scale)

def high_frequency_ratio(img, scale):
    """Share of the non-constant energy that lies above the LR Nyquist frequency."""
    X = _spec(img); h, w = X.shape
    f = np.hypot(np.arange(h)[:, None]/(2*h), np.arange(w)[None]/(2*w))
    return (X[f > NYQUIST/scale]**2).sum()/(X[f > 0]**2).sum()
