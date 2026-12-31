"""Overconfidence exponent: the correlation with the truth is modelled as (twin ring correlation)^kappa.

kappa = 1/2  largest value allowed by the bound (the generator mean is exact)
kappa = 1    calibrated generator (twins and truth are exchangeable)
kappa > 1    overconfident generator: seeds agree on detail that is not in the scene
"""
import numpy as np
from scipy.optimize import minimize_scalar
from .twin import ring_centers, trusted_gsd

def fit_kappa(twin, true, mask=None):
    """Least-squares exponent over all (image, ring) pairs; arrays (images, rings)."""
    r, t = np.asarray(twin, float), np.asarray(true, float)
    if mask is not None:
        r, t = r[..., mask], t[..., mask]
    r = np.clip(r, 1e-6, 1)
    return float(minimize_scalar(lambda k: ((t - r**k)**2).sum(), bounds=(0.2, 20), method='bounded').x)

def above_lr_nyquist(n_rings, scale):
    return ring_centers(n_rings) > 0.5/scale

def predict(twin, kappa):
    """Estimated correlation of one sample with the truth."""
    return np.clip(twin, 0, 1)**kappa

def twin_threshold(kappa, tau=0.5):
    """Twin correlation at which the estimated correlation with the truth equals tau."""
    return tau**(1/kappa)

def product_gsd(sample_a, sample_b, pixel_size, kappa, tau=0.5, n_rings=32):
    """Trusted GSD of a super-resolved product and its twin (two luma images)."""
    from .twin import frc
    return trusted_gsd(predict(frc(sample_a, sample_b, n_rings), kappa), pixel_size, tau)
