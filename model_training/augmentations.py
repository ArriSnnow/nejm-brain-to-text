# model_training/augmentations.py
import numpy as np

def add_gaussian_noise(x, std=0.5, rng=None):
    r = np.random.default_rng(None if rng is None else rng)
    return x + r.normal(0.0, std, size=x.shape).astype(x.dtype)

def amplitude_scale(x, low=0.95, high=1.05, rng=None):
    r = np.random.default_rng(None if rng is None else rng)
    gain = r.uniform(low, high, size=(x.shape[-1],))  # per-channel
    return x * gain

def temporal_mask(x, ms_window=(20,80), step_ms=20, max_frac=0.1, rng=None):
    r = np.random.default_rng(None if rng is None else rng)
    T, C = x.shape
    max_mask = int(T * max_frac)
    w = r.integers(ms_window[0]//step_ms, ms_window[1]//step_ms + 1)
    t0 = r.integers(0, max(1, T - w))
    x2 = x.copy()
    x2[t0:t0+w, :] = 0  # or x2.mean(0)
    return x2

def time_scale(x, scale=1.03):
    # naive resample with linear interp, then crop/pad back to original len
    T, C = x.shape
    new_T = max(1, int(round(T * scale)))
    t_old = np.linspace(0, 1, T)
    t_new = np.linspace(0, 1, new_T)
    x_rs = np.stack([np.interp(t_new, t_old, x[:, c]) for c in range(C)], axis=1)
    # back to original T
    if new_T >= T:
        return x_rs[:T, :]
    out = np.zeros_like(x)
    out[:new_T, :] = x_rs
    return out