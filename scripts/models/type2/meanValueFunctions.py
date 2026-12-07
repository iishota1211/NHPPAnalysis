"""Infinite-failure (Type-II) NHPP mean value functions from Li et al. (2023)."""

try:
    from models._distributions import type2_mean
except ImportError:  # pragma: no cover
    from .._distributions import type2_mean


def exp(t, a): return type2_mean(t, "exp", a=a)
def gamma(t, b, c): return type2_mean(t, "gamma", b=b, c=c)
def pareto(t, b, c): return type2_mean(t, "pareto", b=b, c=c)
def tnorm(t, b, c): return type2_mean(t, "tnorm", b=b, c=c)
def tlogist(t, b, c): return type2_mean(t, "tlogist", b=b, c=c)
def txvmax(t, b, c): return type2_mean(t, "txvmax", b=b, c=c)
def txvmin(t, b, c): return type2_mean(t, "txvmin", b=b, c=c)
def lnorm(t, b, c): return type2_mean(t, "lnorm", b=b, c=c)
def llogist(t, b, c): return type2_mean(t, "llogist", b=b, c=c)
def lxvmax(t, b, c): return type2_mean(t, "lxvmax", b=b, c=c)
def lxvmin(t, b, c): return type2_mean(t, "lxvmin", b=b, c=c)

Tnorm = tnorm
Tlogist = tlogist
Txvmax = txvmax
Txvmin = txvmin
Lnorm = lnorm
Llogist = llogist
Lxvmax = lxvmax
Lxvmin = lxvmin
