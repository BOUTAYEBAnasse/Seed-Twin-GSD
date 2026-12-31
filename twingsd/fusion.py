"""Ring-wise fusion of a regression estimate with K generative samples."""
import numpy as np
from scipy.fft import dctn, idctn
from .twin import ring_index

def ring_gain(st, kappa=1.0):
    """Gain of the K-seed mean detail on every ring; `st` is computed with reference = regression estimate.
    The MSE-optimal gain is <mean detail, true detail>/|mean detail|^2. With the power law and equal detail
    energies it becomes R^kappa/(R + (1 - R)/K), which needs no reference image."""
    A = np.maximum(st['A'], 0)
    R = A/np.maximum(A + st['V'], 1e-12)
    return np.clip(R**kappa/np.maximum(R + (1 - R)/st['K'], 1e-12), 0, 1)

def oracle_gain(stats):
    """Best common gain per ring, from statistics that include the truth (upper reference only)."""
    return np.clip(sum(s['S'] for s in stats)/np.maximum(sum(s['M'] for s in stats), 1e-12), 0, 1)

def fuse(regression, samples_mean, gain):
    """x_r + sum_rings gain * P_ring(mean - x_r); arrays (C, H, W)."""
    d = np.asarray(samples_mean, float) - regression
    n = len(gain)
    G = np.append(gain, gain[-1])[ring_index(*d.shape[-2:], n)]
    return regression + idctn(dctn(d, axes=(-2, -1), norm='ortho')*G, axes=(-2, -1), norm='ortho')
