import numpy as np

def haar_lowpass_1d(x, strength=0.75):
    """1-level Haar low-pass residual mix."""
    x = np.asarray(x, dtype=np.float32)
    x0 = x.shape[-1]
    if x.shape[-1] % 2:
        pad = [(0, 0)] * (x.ndim - 1) + [(0, 1)]
        x = np.pad(x, pad, mode="edge")
    even = x[..., 0::2]
    odd = x[..., 1::2]
    low = (even + odd) * 0.5
    smoothed = np.repeat(low, 2, axis=-1)[..., :x.shape[-1]]
    return ((1.0 - strength) * x + strength * smoothed)[..., :x0]
