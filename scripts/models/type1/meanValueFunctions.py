import numpy as np

def exp(t, a, b):
    t = np.asarray(t)
    return a * (1 - np.exp(-b * t))
