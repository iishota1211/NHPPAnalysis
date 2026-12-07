from itertools import product

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from .likelihood import (
    joint_log_likelihood,
    _extract_times_and_counts,
)


def _prepare_data(raw_data):
    """Validate and prepare one version's grouped NHPP data."""
    raw_times, raw_counts = _extract_times_and_counts(raw_data)

    times = np.asarray(raw_times, dtype=float)
    counts = np.asarray(raw_counts, dtype=float)

    if times.ndim != 1 or counts.ndim != 1:
        raise ValueError("Times and counts must be 1D arrays.")

    if len(times) != len(counts) or len(times) == 0:
        raise ValueError("Invalid times/counts dimensions.")

    if not np.all(np.isfinite(times)):
        raise ValueError("Times contain non-finite values.")

    if not np.all(np.isfinite(counts)):
        raise ValueError("Counts contain non-finite values.")

    if np.any(counts < 0) or np.any(np.diff(counts) < 0):
        raise ValueError("Counts must be nonnegative and cumulative.")

    if times[0] > 0:
        times = np.insert(times, 0, 0.0)
        counts = np.insert(counts, 0, 0.0)

    if np.any(np.diff(times) <= 0):
        raise ValueError("Times must be strictly increasing.")

    return times, counts


def _single_version_llf(
    scale_value,
    data,
    mean_value_function,
    scale_name,
    shared_params,
):
    """Calculate one version's grouped-data log-likelihood."""

    times, counts = data

    params = {
        scale_name: float(scale_value),
        **shared_params,
    }

    try:
        mean = np.asarray(
            mean_value_function(times, **params),
            dtype=float
        ).reshape(-1)

        if len(mean) != len(times):
            return -np.inf

        increments = np.diff(mean)
        delta_counts = np.diff(counts)

        if (
            not np.all(np.isfinite(mean))
            or np.any(mean < 0)
            or np.any(increments <= 0)
        ):
            return -np.inf

        llf = np.sum(
            delta_counts * np.log(increments)
            - gammaln(delta_counts + 1)
        ) - mean[-1]

        return float(llf) if np.isfinite(llf) else -np.inf

    except (ValueError, TypeError, FloatingPointError, OverflowError):
        return -np.inf


def _candidate_shared_values(name, bounds, time_scale):
    """Generate deterministic candidate values for one shared parameter."""

    lower, upper = bounds

    if lower is None:
        lower = 1e-8

    if upper is not None:
        if lower > upper:
            raise ValueError(f"Invalid bounds for {name}.")

        if lower == upper:
            return [float(lower)]

        if lower > 0:
            return np.geomspace(lower, upper, 5).tolist()

        return np.linspace(lower, upper, 5).tolist()

    # Unbounded upper limit: use parameter-specific initial candidates.
    rate_names = {"b", "rate", "lambda", "lam", "beta"}

    if name.lower() in rate_names:
        raw = np.array([
            0.1 / time_scale,
            1.0 / time_scale,
            10.0 / time_scale,
        ])
    else:
        raw = np.array([0.25, 0.5, 1.0, 2.0, 5.0, 10.0])

    return sorted(set(
        float(max(value, lower))
        for value in raw
    ))


def _estimate_scale(
    data,
    mean_value_function,
    scale_name,
    shared_params,
    scale_bounds,
):
    """Estimate one version-specific parameter conditionally."""

    lower, upper = scale_bounds

    if lower is None:
        lower = 1e-10

    if lower <= 0:
        lower = 1e-10

    times, counts = data

    if upper is None:
        upper = max(
            1000.0,
            100.0 * float(counts[-1]),
            lower * 1e6,
        )

    if upper <= lower:
        raise ValueError(
            f"Invalid scale bounds: {(lower, upper)}"
        )

    def objective(value):
        llf = _single_version_llf(
            value,
            data,
            mean_value_function,
            scale_name,
            shared_params,
        )

        return -llf if np.isfinite(llf) else 1e100

    # Optimize on logarithmic scale for positive parameters.
    log_lower = np.log(lower)
    log_upper = np.log(upper)

    result = minimize_scalar(
        lambda x: objective(np.exp(x)),
        bounds=(log_lower, log_upper),
        method="bounded",
        options={"xatol": 1e-8},
    )

    candidates = [
        lower,
        upper,
        np.exp(result.x),
    ]

    best_value = None
    best_score = np.inf

    for value in candidates:
        score = objective(value)

        if np.isfinite(score) and score < best_score:
            best_score = score
            best_value = value

    if best_value is None or best_score >= 1e100:
        raise RuntimeError(
            f"Could not find a valid initial value for {scale_name}."
        )

    return float(best_value)


def initialize_nhpp_parameters(
    version_data,
    mean_value_function,
    bounds,
    version_parameter_names,
    shared_parameter_names,
    max_candidates=100,
):
    """Automatically initialize NHPP parameters.

    Supports one version-specific parameter for Type-I models and
    shared-only parameters for Type-II models.
    """
    if len(version_parameter_names) > 1:
        raise ValueError(
            "Automatic profile initialization requires at most one "
            "version-specific parameter."
        )

    versions = list(version_data)
    n_version_params = len(version_parameter_names)
    expected = len(versions) * n_version_params + len(shared_parameter_names)

    if len(bounds) != expected:
        raise ValueError(
            f"Expected {expected} bounds, received {len(bounds)}."
        )

    prepared_data = {
        version: _prepare_data(data)
        for version, data in version_data.items()
    }

    all_times = np.concatenate([
        data[0][1:]
        for data in prepared_data.values()
    ])
    positive_times = all_times[all_times > 0]

    if len(positive_times) == 0:
        raise ValueError("No positive observation times found.")

    time_scale = float(np.median(positive_times))

    scale_bounds = bounds[:len(versions) * n_version_params]
    shared_bounds = bounds[len(versions) * n_version_params:]

    candidate_values = [
        _candidate_shared_values(name, bound, time_scale)
        for name, bound in zip(shared_parameter_names, shared_bounds)
    ]
    shared_candidates = list(product(*candidate_values))

    if not shared_parameter_names:
        shared_candidates = [()]

    if len(shared_candidates) > max_candidates:
        indices = np.linspace(
            0, len(shared_candidates) - 1, max_candidates, dtype=int
        )
        shared_candidates = [shared_candidates[i] for i in indices]

    best_params = None
    best_llf = -np.inf

    for shared_values in shared_candidates:
        shared_params = dict(zip(shared_parameter_names, shared_values))

        try:
            if n_version_params == 1:
                scale_name = version_parameter_names[0]
                scale_values = [
                    _estimate_scale(
                        prepared_data[version],
                        mean_value_function,
                        scale_name,
                        shared_params,
                        scale_bounds[i],
                    )
                    for i, version in enumerate(versions)
                ]
            else:
                scale_values = []
        except (ValueError, RuntimeError):
            continue

        candidate = np.asarray(
            scale_values + list(shared_values),
            dtype=float,
        )

        llf = joint_log_likelihood(
            candidate,
            version_data,
            mean_value_function,
            version_parameter_names,
            shared_parameter_names,
        )

        if np.isfinite(llf) and llf > best_llf:
            best_llf = llf
            best_params = candidate

    if best_params is None:
        raise RuntimeError(
            "No valid initial parameter combination was found. "
            "Check the model implementation and parameter bounds."
        )

    return best_params, best_llf
