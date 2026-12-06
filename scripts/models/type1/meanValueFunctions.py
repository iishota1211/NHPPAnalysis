import numpy as np


def exp(t, a=None, b=None, loc=None, scale=None, shape=None, **kwargs):
    t = np.asarray(t, dtype=float)
    if loc is not None:
        a = loc
    if scale is not None:
        b = scale
    if a is None or b is None:
        raise ValueError("exp requires a and b (or loc and scale)")
    return a * (1 - np.exp(-b * t))
