"""Seed-twin ring statistics.

Two super-resolved images drawn from the same LR input with independent seeds are 'twins'. Their ring
correlation bounds the ring correlation with the unknown truth, for any generator (see docs/theory.md).
Rings are defined on the orthonormal DCT-II, whose even extension avoids boundary leakage and for
which ring energies add up exactly to the pixel-domain energy.
"""
import numpy as np
from scipy.fft import dctn

NYQUIST = 0.5
_LUMA = np.array([65.481, 128.553, 24.966])/255.0

def luma(x):
    """BT.601 luma without its constant; (..., 3, H, W) -> (..., H, W)."""
    return np.einsum('c,...chw->...hw', _LUMA, np.asarray(x, float))

def ring_index(h, w, n_rings=64):
    """Ring of every DCT coefficient; ring b covers radial frequency [b, b+1)*0.5/n_rings cycles/pixel.
    Corner frequencies above Nyquist get index n_rings."""
    fy, fx = np.arange(h)/(2*h), np.arange(w)/(2*w)
    f = np.hypot(fy[:, None], fx[None])
    return np.minimum((f/NYQUIST*n_rings).astype(int), n_rings)

def ring_centers(n_rings=64):
    return (np.arange(n_rings) + 0.5)*NYQUIST/n_rings

def _spec(x):
    return dctn(np.asarray(x, float), axes=(-2, -1), norm='ortho')

def _ringsum(a, idx, n):
    return np.bincount(idx.ravel(), a.ravel(), n + 1)[:n]

def ring_statistics(samples, n_rings=64, reference=None, truth=None):
    """Ring energies of K twins (K, H, W), optionally after subtracting `reference`.

    A   cross energy between different seeds, unbiased for |E[g|y] - ref|^2
    V   seed variance (energy that changes with the seed)
    with truth: S = <mean, truth>, M = |mean|^2, E = |truth|^2 (both after subtracting reference)
    """
    g = np.asarray(samples, float)
    K = g.shape[0]
    if K < 2:
        raise ValueError('at least two seeds are needed')
    idx = ring_index(*g.shape[-2:], n_rings)
    ref = 0 if reference is None else _spec(reference)
    G = _spec(g) - ref
    m = G.mean(0)
    tot = _ringsum((G**2).sum(0), idx, n_rings)                 # sum_i |g_i|^2
    M = _ringsum(m**2, idx, n_rings)                            # |mean|^2
    A = (K**2*M - tot)/(K*(K - 1))
    out = dict(A=A, V=tot/K - A, M=M, K=K)
    if truth is not None:
        T = _spec(truth) - ref
        out['S'] = _ringsum(m*T, idx, n_rings)
        out['E'] = _ringsum(T**2, idx, n_rings)
    return out

def twin_frc(st):
    """Correlation between two single-seed images, ring by ring."""
    return st['A']/np.maximum(st['A'] + st['V'], 1e-12)

def truth_bound(st, k=None):
    """Upper bound on the ring correlation between the k-seed mean and ANY truth (k=1: a single sample)."""
    k = st['K'] if k is None else k
    A = np.maximum(st['A'], 0)
    return np.sqrt(A/np.maximum(A + st['V']/k, 1e-12))

def seed_fraction(st):
    """Share of ring energy that changes with the seed; none of it can be true detail."""
    return 1 - twin_frc(st)

def frc(a, b, n_rings=64):
    A, B = _spec(a), _spec(b)
    idx = ring_index(*A.shape[-2:], n_rings)
    s = [_ringsum(z, idx, n_rings) for z in (A*B, A*A, B*B)]
    return s[0]/np.sqrt(np.maximum(s[1]*s[2], 1e-24))

def trusted_frequency(curve, tau=0.5, start=0.0, smooth=3):
    """First radial frequency (cycles/pixel) above `start` at which the curve falls below tau."""
    n = len(curve)
    c = np.convolve(np.pad(curve, smooth//2, mode='edge'), np.ones(smooth)/smooth, 'valid')
    f = ring_centers(n)
    for i in range(n):
        if f[i] < start or c[i] >= tau:
            continue
        if i == 0:
            return f[0]
        t = np.clip((c[i-1] - tau)/max(c[i-1] - c[i], 1e-12), 0, 1)
        return f[i-1] + t*(f[i] - f[i-1])
    return NYQUIST

def trusted_gsd(curve, pixel_size=1.0, tau=0.5, start=0.0):
    """Finest GSD at which the image can still correlate with the truth at level tau."""
    return pixel_size*NYQUIST/trusted_frequency(curve, tau, start)
