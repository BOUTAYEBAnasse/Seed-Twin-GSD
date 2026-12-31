import numpy as np
from pathlib import Path
from PIL import Image

def read_hr(path, scale, size=256):
    """RGB float array (3, H, W), centre-cropped to size x size (size=None keeps the largest multiple of scale)."""
    x = np.asarray(Image.open(path).convert('RGB'), dtype=np.float64).transpose(2, 0, 1)
    if size:
        h, w = x.shape[1:]
        if min(h, w) < size:
            raise ValueError(f'{path}: {x.shape} is smaller than {size}')
        t, l = (h - size)//2, (w - size)//2
        x = x[:, t:t + size, l:l + size]
    h, w = (n - n % scale for n in x.shape[1:])
    return x[:, :h, :w]

def scene_class(path):
    return ''.join(c for c in Path(path).stem if not c.isdigit())

def crop_multiple(x, m):
    """Crop the bottom and right borders so that both sides are multiples of m."""
    h, w = (n - n % m for n in x.shape[-2:])
    return x[..., :h, :w]
