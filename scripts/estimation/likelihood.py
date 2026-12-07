"""Joint maximum-likelihood estimation for multi-version NHPP models.

Each version contributes its own independent-increment NHPP likelihood and
all contributions are summed. Parameter vector layout is
[version-1 parameters, ..., version-k parameters, shared parameters].
"""

from collections.abc import Mapping

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln


def _extract_times_and_counts(version_data):
    """Extract (times, cumulative counts) from a tuple or mapping."""
    if isinstance(version_data, Mapping):
        times = version_data.get("times", version_data.get("t"))
        counts = version_data.get(
            "counts", version_data.get("cumulative_counts", version_data.get("count"))
        )
        if times is None or counts is None:
            raise ValueError("Version data mappings need 'times' and 'counts'.")
        return times, counts
    if not isinstance(version_data, (tuple, list)) or len(version_data) != 2:
        raise ValueError("Each version must contain (times, cumulative_counts).")
    return version_data


def joint_log_likelihood(
    params,
    version_data,
    mean_value_function,
    version_parameter_names,
    shared_parameter_names=(),
):
    """Return the sum of the grouped-data NHPP log-likelihoods.

    For version j, increments are independent Poisson variables with means
    H_j(t_i)-H_j(t_{i-1}). Thus the version log-likelihood is
    sum_i[dN_i*log(dH_i)-log(dN_i!)]-H_j(t_last).
    """
    if not isinstance(version_data, Mapping) or not version_data:
        raise ValueError("version_data must be a non-empty mapping")
    versions = list(version_data)
    version_parameter_names = tuple(version_parameter_names)
    shared_parameter_names = tuple(shared_parameter_names)
    n_version_params = len(version_parameter_names)
    expected = len(versions) * n_version_params + len(shared_parameter_names)
    params = np.asarray(params, dtype=float)
    if params.ndim != 1 or len(params) != expected or not np.all(np.isfinite(params)):
        return -np.inf

    version_params = {}
    offset = 0
    for version in versions:
        version_params[version] = dict(
            zip(version_parameter_names, params[offset:offset + n_version_params])
        )
        offset += n_version_params
    shared_params = dict(zip(shared_parameter_names, params[offset:]))

    total_llf = 0.0
    for version, raw_data in version_data.items():
        try:
            raw_times, raw_counts = _extract_times_and_counts(raw_data)
            times = np.asarray(raw_times, dtype=float)
            counts = np.asarray(raw_counts, dtype=float)
            if times.ndim != 1 or counts.ndim != 1 or len(times) != len(counts) or len(times) == 0:
                return -np.inf
            if not np.all(np.isfinite(times)) or not np.all(np.isfinite(counts)):
                return -np.inf
            if np.any(times < 0) or np.any(counts < 0) or np.any(counts != np.floor(counts)):
                return -np.inf
            if times[0] > 0:
                times = np.insert(times, 0, 0.0)
                counts = np.insert(counts, 0, 0.0)
            if np.any(np.diff(times) <= 0) or np.any(np.diff(counts) < 0):
                return -np.inf

            model_params = {**version_params[version], **shared_params}
            mean_values = np.asarray(mean_value_function(times, **model_params), dtype=float).reshape(-1)
            if len(mean_values) != len(times) or not np.all(np.isfinite(mean_values)):
                return -np.inf
            increments_h = np.diff(mean_values)
            increments_n = np.diff(counts)
            if np.any(mean_values < 0) or np.any(increments_h <= 0):
                return -np.inf
            llf = np.sum(increments_n * np.log(increments_h) - gammaln(increments_n + 1)) - mean_values[-1]
            if not np.isfinite(llf):
                return -np.inf
            total_llf += float(llf)
        except (TypeError, ValueError, KeyError, FloatingPointError, OverflowError):
            return -np.inf
    return float(total_llf)


def estimate_nhpp(
    version_data,
    mean_value_function,
    initial_params,
    bounds,
    version_parameter_names,
    shared_parameter_names=(),
    method="L-BFGS-B",
    options=None,
):
    """Maximize the joint log-likelihood using SciPy's bounded optimizer."""
    if not isinstance(version_data, Mapping) or not version_data:
        raise ValueError("version_data must be a non-empty mapping")
    initial_params = np.asarray(initial_params, dtype=float)
    bounds = list(bounds)
    expected = len(version_data) * len(version_parameter_names) + len(shared_parameter_names)
    if initial_params.ndim != 1 or len(initial_params) != expected or len(bounds) != expected:
        raise ValueError(
            f"Parameter setup mismatch: expected {expected} initial values and bounds; "
            f"received {len(initial_params)} and {len(bounds)}."
        )
    if not np.all(np.isfinite(initial_params)):
        raise ValueError("initial_params must contain only finite values")

    def objective(p):
        llf = joint_log_likelihood(
            p, version_data, mean_value_function,
            version_parameter_names, shared_parameter_names,
        )
        return -llf if np.isfinite(llf) else 1e100

    initial_llf = joint_log_likelihood(
        initial_params,
        version_data,
        mean_value_function,
        version_parameter_names,
        shared_parameter_names,
    )

    if not np.isfinite(initial_llf):
        raise ValueError(
            f"Initial parameters produce an invalid likelihood: {initial_llf}. "
            "Check parameter values and bounds."
        )

    result = minimize(
        objective, initial_params, method=method, bounds=bounds, options=options
    )
    result["parameters"] = np.asarray(result.x, dtype=float)
    result["log_likelihood"] = float(-result.fun) if np.isfinite(result.fun) else -np.inf
    return result
