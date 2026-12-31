"""Separable degradation H and projection onto the measurement-consistency set {x : Hx = y}.

Images are float arrays (C, H, W) in [0, 255]. H is either the MATLAB-compatible antialiased bicubic
kernel or a Gaussian point-spread function parameterised by its MTF at the LR Nyquist frequency.
"""
import numpy as np

def _cubic(t):
    a = np.abs(t)
    return ((1.5*a**3 - 2.5*a**2 + 1)*(a <= 1) + (-0.5*a**3 + 2.5*a**2 - 4*a + 2)*((a > 1) & (a <= 2)))

def imresize_matrix(n_in, n_out):
    s = n_out/n_in
    kw = 4.0/s if s < 1 else 4.0
    u = np.arange(1, n_out + 1)/s + 0.5*(1 - 1/s)
    left = np.floor(u - kw/2)
    idx = left[:, None] + np.arange(int(np.ceil(kw)) + 2)[None]
    w = s*_cubic((u[:, None] - idx)*s) if s < 1 else _cubic(u[:, None] - idx)
    w = w/w.sum(1, keepdims=True)
    i0 = idx.astype(int) - 1
    i0 = np.where(i0 < 0, -i0 - 1, i0)
    i0 = np.where(i0 >= n_in, 2*n_in - i0 - 1, i0)
    R = np.zeros((n_out, n_in))
    np.add.at(R, (np.repeat(np.arange(n_out), idx.shape[1]), i0.ravel()), w.ravel())
    return R

def mtf_matrix(n_in, n_out, mtf):
    s = n_in/n_out
    sig = s*np.sqrt(-2*np.log(mtf))/np.pi
    r = int(np.ceil(3*sig + s))
    c = (np.arange(n_out) + 0.5)*s - 0.5
    idx = np.floor(c)[:, None] + np.arange(-r, r + 2)[None]
    w = np.exp(-0.5*((idx - c[:, None])/sig)**2)
    w = w/w.sum(1, keepdims=True)
    i0 = idx.astype(int)
    i0 = np.where(i0 < 0, -i0 - 1, i0)
    i0 = np.where(i0 >= n_in, 2*n_in - i0 - 1, i0)
    R = np.zeros((n_out, n_in))
    np.add.at(R, (np.repeat(np.arange(n_out), idx.shape[1]), i0.ravel()), w.ravel())
    return R

class Degradation:
    """H = separable blur + decimation by an integer factor. mtf=None selects the bicubic kernel."""
    def __init__(self, scale, mtf=None):
        self.scale, self.mtf, self._cache = int(scale), mtf, {}

    def _mat(self, n):
        if n not in self._cache:
            if n % self.scale:
                raise ValueError(f"size {n} is not a multiple of the scale {self.scale}")
            m = n//self.scale
            R = imresize_matrix(n, m) if self.mtf is None else mtf_matrix(n, m, self.mtf)
            self._cache[n] = (R, np.linalg.pinv(R))
        return self._cache[n]

    def degrade(self, x, quantize=False):
        Rh, Rw = self._mat(x.shape[-2])[0], self._mat(x.shape[-1])[0]
        y = Rh @ np.asarray(x, float) @ Rw.T
        return np.clip(np.round(y), 0, 255) if quantize else y

    def upsample(self, y):
        h, w = y.shape[-2]*self.scale, y.shape[-1]*self.scale
        return np.clip(imresize_matrix(y.shape[-2], h) @ np.asarray(y, float) @ imresize_matrix(y.shape[-1], w).T, 0, 255)

    def project(self, x, y, iterations=4, box=True):
        """Alternating projection onto {Hx = y} and [0, 255]^n (exact in one step when box=False)."""
        x = np.asarray(x, float)
        Rh, Ph = self._mat(x.shape[-2]); Rw, Pw = self._mat(x.shape[-1])
        for _ in range(iterations if box else 1):
            x = x + Ph @ (y - Rh @ x @ Rw.T) @ Pw.T
            if box:
                x = np.clip(x, 0, 255)
        return x
