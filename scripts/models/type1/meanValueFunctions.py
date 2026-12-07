"""Finite-failure (Type-I) NHPP mean value functions from Li et al. (2023).

Parameter meanings are listed in ``scripts/models/registry.py``. All
functions accept a vector or scalar of non-negative observation times.
"""

try:  # supports both ``python scripts/main.py`` and package imports
    from models._distributions import type1_mean
except ImportError:  # pragma: no cover - package import from repository root
    from .._distributions import type1_mean


def exp(t, a=None, b=None, loc=None, scale=None, shape=None, **kwargs):
    a = loc if a is None else a
    b = scale if b is None else b
    if a is None or b is None:
        raise ValueError("exp requires a (finite-failure scale) and b (rate)")
    return type1_mean(t, "exp", a, b)


def gamma(t, a, b, c): return type1_mean(t, "gamma", a, b, c)
def pareto(t, a, b, c): return type1_mean(t, "pareto", a, b, c)
def tnorm(t, a, b, c): return type1_mean(t, "tnorm", a, b, c)
def tlogist(t, a, b, c): return type1_mean(t, "tlogist", a, b, c)
def txvmax(t, a, b, c): return type1_mean(t, "txvmax", a, b, c)
def txvmin(t, a, b, c): return type1_mean(t, "txvmin", a, b, c)
def lnorm(t, a, b, c): return type1_mean(t, "lnorm", a, b, c)
def llogist(t, a, b, c): return type1_mean(t, "llogist", a, b, c)
def lxvmax(t, a, b, c): return type1_mean(t, "lxvmax", a, b, c)
def lxvmin(t, a, b, c): return type1_mean(t, "lxvmin", a, b, c)

# Paper-style aliases used in some SRM literature.
Tnorm = tnorm
Tlogist = tlogist
Txvmax = txvmax
Txvmin = txvmin
Lnorm = lnorm
Llogist = llogist
Lxvmax = lxvmax
Lxvmin = lxvmin
