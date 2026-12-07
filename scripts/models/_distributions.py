"""Numerically stable distribution helpers shared by Type-I and Type-II NHPPs.

Parameter convention used by the public model functions:
- ``a``: Type-I finite-failure scale (when applicable), or Type-II HPP rate.
- ``b``/``c``: distribution parameters. Their meanings are documented in
  ``scripts/models/registry.py``.

The Type-II construction is M(t) = -log(S(t) / S(0)); this is the
infinite-failure counterpart of the same fault-detection distribution.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def _as_times(t):
    values = np.asarray(t, dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("times must contain only finite values")
    if np.any(values < 0):
        raise ValueError("NHPP observation times must be non-negative")
    return values


def _distribution(name, b, c):
    """Return a scipy distribution with the paper's parameterization."""
    if name == "exp":
        if b <= 0:
            raise ValueError("the exponential rate b must be positive")
        return stats.expon(scale=1.0 / b)
    if name == "gamma":
        if b <= 0 or c <= 0:
            raise ValueError("gamma shape b and rate c must be positive")
        return stats.gamma(a=b, scale=1.0 / c)
    if name == "pareto":
        if b <= 0 or c <= 0:
            raise ValueError("Pareto shape b and scale c must be positive")
        # Lomax (shifted Pareto-II) CDF: 1 - (c / (c+t))**b.
        return stats.lomax(c=b, scale=c)
    if name == "tnorm":
        if c <= 0:
            raise ValueError("normal scale c must be positive")
        return stats.norm(loc=b, scale=c)
    if name == "tlogist":
        if c <= 0:
            raise ValueError("logistic scale c must be positive")
        return stats.logistic(loc=b, scale=c)
    if name == "txvmax":
        if c <= 0:
            raise ValueError("extreme-value scale c must be positive")
        return stats.gumbel_r(loc=b, scale=c)
    if name == "txvmin":
        if c <= 0:
            raise ValueError("extreme-value scale c must be positive")
        return stats.gumbel_l(loc=-b, scale=c)
    if name == "lnorm":
        if c <= 0:
            raise ValueError("log-normal scale c must be positive")
        return stats.lognorm(s=c, scale=np.exp(b))
    if name == "llogist":
        if c <= 0:
            raise ValueError("log-logistic scale c must be positive")
        # Logistic distribution on log-time: b is log-location, c is scale.
        return stats.logistic(loc=b, scale=c)
    if name == "lxvmax":
        if c <= 0:
            raise ValueError("log-extreme-value scale c must be positive")
        return stats.gumbel_r(loc=b, scale=c)  # applied to log(t)
    if name == "lxvmin":
        if c <= 0:
            raise ValueError("log-extreme-value scale c must be positive")
        # Equivalent to 1 - Gumbel_max(-log(t)); this gives the
        # log-extreme-value-minimum CDF in the paper.
        return stats.gumbel_l(loc=-b, scale=c)  # applied to log(t)
    raise KeyError(f"Unknown NHPP distribution: {name}")


def _base_times(name, t):
    if name.startswith("l"):
        # The log-time distributions have CDF 0 at t=0.
        return np.where(t > 0, np.log(np.maximum(t, np.finfo(float).tiny)), -np.inf)
    return t


def type1_mean(t, name, a, b, c=None):
    """Finite-failure NHPP mean value function for one distribution."""
    times = _as_times(t)
    if not np.isfinite(a) or a <= 0:
        raise ValueError("Type-I scale a must be positive")
    dist = _distribution(name, b, c) if name != "exp" else _distribution(name, b, 1.0)
    x = _base_times(name, times)
    log_survival = np.asarray(dist.logsf(x), dtype=float)
    log_survival_0 = float(dist.logsf(0.0)) if not name.startswith("l") else 0.0
    # Conditional CDF on non-negative time, evaluated through log-survival
    # to avoid cancellation when F(0) is close to one.
    result = a * (-np.expm1(log_survival - log_survival_0))
    return np.maximum(result, 0.0)


def type2_mean(t, name, a=None, b=None, c=None):
    """Infinite-failure NHPP mean value function for one distribution."""
    times = _as_times(t)
    if name == "exp":
        if a is None or not np.isfinite(a) or a <= 0:
            raise ValueError("Type-II exponential/HPP rate a must be positive")
        return a * times
    dist = _distribution(name, b, c)
    x = _base_times(name, times)
    log_survival = np.asarray(dist.logsf(x), dtype=float)
    log_survival_0 = float(dist.logsf(0.0)) if not name.startswith("l") else 0.0
    result = log_survival_0 - log_survival
    # Roundoff can produce tiny negative values at t=0.
    return np.maximum(result, 0.0)
