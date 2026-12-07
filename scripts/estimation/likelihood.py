from collections.abc import Mapping

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln


def _extract_times_and_counts(version_data):
    """Extract (times, counts) from a tuple or a named-data mapping."""
    if isinstance(version_data, Mapping):
        times = version_data.get("times", version_data.get("t"))
        counts = version_data.get(
            "counts",
            version_data.get("cumulative_counts", version_data.get("count"))
        )
        if times is None or counts is None:
            raise ValueError(
                "Version data mappings must contain 'times' and 'counts'."
            )
        return times, counts

    if not isinstance(version_data, (tuple, list)) or len(version_data) != 2:
        raise ValueError("Each version must contain (times, counts).")
    return version_data


def joint_log_likelihood(
    params,
    version_data,
    mean_value_function,
    version_parameter_names,
    shared_parameter_names=(),
):
    """
    Joint log-likelihood for multiple software versions.

    Parameter order:
        [version 1 parameters,
         version 2 parameters,
         ...
         shared parameters]
    """
    n_versions = len(version_data)

    a_values = params[:n_versions]
    b = params[n_versions]

    versions = list(version_data.keys())
    n_params = len(version_parameter_names)

    expected = len(versions) * n_params + len(shared_parameter_names)

    if len(params) != expected:
        return -np.inf

    version_params = {}
    offset = 0

    for version in versions:
        version_params[version] = dict(
            zip(
                version_parameter_names,
                params[offset:offset + n_params]
            )
        )
        offset += n_params

    shared_params = dict(
        zip(shared_parameter_names, params[offset:])
    )

    total_llf = 0.0

    for version, raw_version_data in version_data.items():
        try:
            raw_times, raw_counts = _extract_times_and_counts(raw_version_data)
            times = np.asarray(raw_times, dtype=float)
            counts = np.asarray(raw_counts, dtype=float)
        except (TypeError, ValueError, KeyError):
            return -np.inf

        if times.ndim != 1 or counts.ndim != 1:
            return -np.inf

        if len(times) != len(counts):
            return -np.inf

        if len(times) == 0:
            return -np.inf

        if not np.all(np.isfinite(times)) or not np.all(np.isfinite(counts)):
            return -np.inf

        if np.any(counts < 0):
            return -np.inf

        if times[0] > 0:
            times = np.insert(times, 0, 0.0)
            counts = np.insert(counts, 0, 0.0)

        if (
            np.any(np.diff(times) <= 0)
            or np.any(np.diff(counts) < 0)
        ):
            return -np.inf

        model_params = {
            **version_params[version],
            **shared_params
        }

        try:
            H = np.asarray(
                mean_value_function(times, **model_params),
                dtype=float
            ).reshape(-1)

            if len(H) != len(times):
                return -np.inf

            delta_H = np.diff(H)
            delta_N = np.diff(counts)

            if (
                not np.all(np.isfinite(H))
                or np.any(H < 0)
                or np.any(delta_H <= 0)
            ):
                return -np.inf

            llf = (
                np.sum(
                    delta_N * np.log(delta_H)
                    - gammaln(delta_N + 1)
                )
                - H[-1]
            )

            if not np.isfinite(llf):
                return -np.inf

            total_llf += llf

        except (ValueError, TypeError, FloatingPointError):
            return -np.inf

    return total_llf


def estimate_nhpp(
    version_data,
    mean_value_function,
    initial_params,
    bounds,
    version_parameter_names,
    shared_parameter_names=(),
):

    objective = lambda p: -joint_log_likelihood(
        p,
        version_data,
        mean_value_function,
        version_parameter_names,
        shared_parameter_names
    )

    initial_params = np.asarray(initial_params, dtype=float)

    if len(initial_params) != len(bounds):
        raise ValueError(
            f"Parameter/bounds mismatch: "
            f"{len(initial_params)} parameters, "
            f"{len(bounds)} bounds."
        )

    expected = (
        len(version_data) * len(version_parameter_names)
        + len(shared_parameter_names)
    )
    if len(initial_params) != expected:
        raise ValueError(
            f"Parameter setup mismatch: expected {expected} parameters, "
            f"received {len(initial_params)}."
        )

    result = minimize(
        objective,
        initial_params,
        method="L-BFGS-B",
        bounds=bounds
    )

    if not result.success:
        print("Optimization failed:", result.message)

    result["parameters"] = result.x
    result["log_likelihood"] = -result.fun

    return result
