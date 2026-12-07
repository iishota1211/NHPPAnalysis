"""Evaluation metrics for fitted Type-I/Type-II NHPP mean-value models.

The functions are model-agnostic: pass the appropriate mean-value function
for either NHPP formulation.
"""

from collections.abc import Mapping

import numpy as np

from .likelihood import _extract_times_and_counts


def calculate_aic(log_likelihood, n_parameters):
    """Return AIC = 2*k - 2*log_likelihood."""
    log_likelihood = float(log_likelihood)
    if not np.isfinite(log_likelihood):
        raise ValueError("log_likelihood must be finite.")
    if isinstance(n_parameters, bool) or int(n_parameters) != n_parameters:
        raise ValueError("n_parameters must be a non-negative integer.")
    n_parameters = int(n_parameters)
    if n_parameters < 0:
        raise ValueError("n_parameters must be non-negative.")
    return 2 * n_parameters - 2 * log_likelihood


def calculate_mse(observed, predicted):
    """Mean squared error between observed and fitted cumulative counts."""
    observed, predicted = _validated_pair(observed, predicted)
    return float(np.mean((observed - predicted) ** 2))


def calculate_pmse(observed, predicted):
    """Predictive mean squared error over the supplied future observations."""
    return calculate_mse(observed, predicted)


def calculate_pmse_periods(observed, predicted, normal_support_length):
    """Return (PMSE1, PMSE2) for normal-support and full LTS horizons.

    PMSE1 uses the first ``normal_support_length`` future observations;
    PMSE2 uses all supplied future observations.
    """
    observed, predicted = _validated_pair(observed, predicted)
    if (
        isinstance(normal_support_length, bool)
        or int(normal_support_length) != normal_support_length
        or not 1 <= int(normal_support_length) <= len(observed)
    ):
        raise ValueError(
            "normal_support_length must be an integer between 1 and "
            "the number of future observations."
        )
    split = int(normal_support_length)
    pmse1 = calculate_pmse(observed[:split], predicted[:split])
    pmse2 = calculate_pmse(observed, predicted)
    return pmse1, pmse2


def _validated_pair(observed, predicted):
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if observed.ndim != 1 or predicted.ndim != 1:
        raise ValueError("observed and predicted must be one-dimensional.")
    if len(observed) == 0 or len(observed) != len(predicted):
        raise ValueError("observed and predicted must have equal non-zero length.")
    if not np.all(np.isfinite(observed)) or not np.all(np.isfinite(predicted)):
        raise ValueError("observed and predicted must contain only finite values.")
    return observed, predicted


def _parameter_dicts(
    params, versions, version_parameter_names, shared_parameter_names
):
    params = np.asarray(params, dtype=float)
    n_version_params = len(version_parameter_names)
    expected = len(versions) * n_version_params + len(shared_parameter_names)
    if params.ndim != 1 or len(params) != expected:
        raise ValueError(f"Expected {expected} fitted parameters; got {len(params)}.")
    if not np.all(np.isfinite(params)):
        raise ValueError("Fitted parameters must be finite.")

    by_version = {}
    offset = 0
    for version in versions:
        by_version[version] = dict(
            zip(version_parameter_names, params[offset:offset + n_version_params])
        )
        offset += n_version_params
    shared = dict(zip(shared_parameter_names, params[offset:]))
    return by_version, shared


def _evaluate_in_sample(data, mean_value_function, model_params):
    times, counts = _extract_times_and_counts(data)
    times = np.asarray(times, dtype=float)
    counts = np.asarray(counts, dtype=float)
    if times.ndim != 1 or counts.ndim != 1 or len(times) != len(counts) or not len(times):
        raise ValueError("Each dataset must contain equal-length, non-empty 1D arrays.")
    fitted = np.asarray(mean_value_function(times, **model_params), dtype=float)
    if fitted.shape != times.shape or not np.all(np.isfinite(fitted)):
        raise ValueError("mean_value_function must return finite values matching times.")
    return calculate_mse(counts, fitted)


def _forecast(train_data, future_data, mean_value_function, model_params):
    train_times, train_counts = _extract_times_and_counts(train_data)
    future_times, future_counts = _extract_times_and_counts(future_data)
    train_times = np.asarray(train_times, dtype=float)
    train_counts = np.asarray(train_counts, dtype=float)
    future_times = np.asarray(future_times, dtype=float)
    future_counts = np.asarray(future_counts, dtype=float)

    if (
        train_times.ndim != 1 or train_counts.ndim != 1
        or future_times.ndim != 1 or future_counts.ndim != 1
        or len(train_times) != len(train_counts) or len(future_times) != len(future_counts)
        or not len(train_times) or not len(future_times)
    ):
        raise ValueError("Training and future data must be non-empty 1D time/count pairs.")
    if not all(np.all(np.isfinite(x)) for x in (train_times, train_counts, future_times, future_counts)):
        raise ValueError("Training and future data must contain only finite values.")
    if np.any(np.diff(train_times) <= 0) or np.any(np.diff(future_times) <= 0):
        raise ValueError("Observation times must be strictly increasing.")
    if np.any(np.diff(train_counts) < 0) or np.any(np.diff(future_counts) < 0):
        raise ValueError("Cumulative counts must be non-decreasing.")
    if future_times[0] <= train_times[-1]:
        raise ValueError("Future observation times must be after the final training time.")

    fitted_train = np.asarray(
        mean_value_function(np.array([train_times[-1]]), **model_params), dtype=float
    ).reshape(-1)
    fitted_future = np.asarray(
        mean_value_function(future_times, **model_params), dtype=float
    ).reshape(-1)
    if (
        len(fitted_train) != 1 or len(fitted_future) != len(future_times)
        or not np.all(np.isfinite(fitted_train))
        or not np.all(np.isfinite(fitted_future))
    ):
        raise ValueError("mean_value_function returned invalid forecast values.")

    predicted = train_counts[-1] + fitted_future - fitted_train[0]
    return future_counts, predicted



def _forecast_transferred_parameters(
    future_data,
    mean_value_function,
    model_params,
):
    """
    Forecast a new version using parameters transferred from a
    previously trained version.

    Assumption:
        The new version's cumulative fault count starts at zero,
        and its time axis starts at zero.
    """
    future_times, future_counts = _extract_times_and_counts(future_data)

    future_times = np.asarray(future_times, dtype=float)
    future_counts = np.asarray(future_counts, dtype=float)

    if (
        future_times.ndim != 1
        or future_counts.ndim != 1
        or len(future_times) != len(future_counts)
        or len(future_times) == 0
    ):
        raise ValueError(
            "Future data must contain equal-length, non-empty 1D arrays."
        )

    if not (
        np.all(np.isfinite(future_times))
        and np.all(np.isfinite(future_counts))
    ):
        raise ValueError("Future data must contain finite values.")

    if np.any(future_times < 0):
        raise ValueError("Observation times must be non-negative.")

    if np.any(np.diff(future_times) <= 0):
        raise ValueError("Future observation times must be strictly increasing.")

    if np.any(future_counts < 0) or np.any(np.diff(future_counts) < 0):
        raise ValueError("Cumulative counts must be non-negative and non-decreasing.")

    predicted = np.asarray(
        mean_value_function(future_times, **model_params),
        dtype=float,
    ).reshape(-1)

    if (
        len(predicted) != len(future_times)
        or not np.all(np.isfinite(predicted))
    ):
        raise ValueError("mean_value_function returned invalid predictions.")

    return future_counts, predicted



def evaluate_nhpp(
    estimation_result,
    train_version_data,
    mean_value_function,
    version_parameter_names,
    shared_parameter_names=(),
    future_version_data=None,
    normal_support_length=None,
    future_parameter_sources=None,
):
    """
    Evaluate a joint NHPP model.

    Parameters
    ----------
    estimation_result:
        Result returned by estimate_nhpp().

    train_version_data:
        Training datasets used for joint parameter estimation.

    mean_value_function:
        NHPP mean-value function.

    version_parameter_names:
        Names of version-specific parameters.

    shared_parameter_names:
        Names of parameters shared across versions.

    future_version_data:
        Held-out datasets to evaluate.

    normal_support_length:
        Optional number of observations used for PMSE1.
        PMSE2 uses the complete future dataset.

    future_parameter_sources:
        Mapping specifying which trained version supplies
        the version-specific parameters for each future version.

        Example:
            {"Version 35": "Version 34"}
    """

    if not isinstance(train_version_data, Mapping) or not train_version_data:
        raise ValueError("train_version_data must be a non-empty mapping.")

    # Extract optimization results.
    if "parameters" in estimation_result:
        params = estimation_result["parameters"]
    elif "x" in estimation_result:
        params = estimation_result["x"]
    else:
        raise ValueError(
            "estimation_result must contain 'parameters' or 'x'."
        )

    if "log_likelihood" in estimation_result:
        log_likelihood = estimation_result["log_likelihood"]
    elif "fun" in estimation_result:
        log_likelihood = -estimation_result["fun"]
    else:
        raise ValueError(
            "estimation_result must contain 'log_likelihood' or 'fun'."
        )

    if not np.isfinite(log_likelihood):
        raise ValueError("The fitted log-likelihood must be finite.")

    # Recover fitted parameters for each training version.
    versions = list(train_version_data)

    version_params, shared_params = _parameter_dicts(
        params,
        versions,
        version_parameter_names,
        shared_parameter_names,
    )

    n_parameters = len(np.asarray(params))

    metrics = {
        "AIC": calculate_aic(log_likelihood, n_parameters),
        "log_likelihood": float(log_likelihood),
        "n_parameters": n_parameters,
        "MSE": {},
        "PMSE": {},
    }

    # Calculate training MSE.
    for version, train_data in train_version_data.items():

        model_params = {
            **version_params[version],
            **shared_params,
        }

        metrics["MSE"][version] = _evaluate_in_sample(
            train_data,
            mean_value_function,
            model_params,
        )

    # Calculate predictive MSE.
    if future_version_data is not None:

        if not isinstance(future_version_data, Mapping) or not future_version_data:
            raise ValueError(
                "future_version_data must be a non-empty mapping."
            )

        if future_parameter_sources is None:
            future_parameter_sources = {}

        all_observed = []
        all_predicted = []

        pmse1_observed = []
        pmse1_predicted = []

        for future_version, future_data in future_version_data.items():

            if not version_parameter_names:
                model_params = dict(shared_params)

                observed, predicted = _forecast_transferred_parameters(
                    future_data,
                    mean_value_function,
                    model_params,
                )

                version_metrics = {
                    "parameter_source": None,
                    "PMSE": calculate_pmse(observed, predicted),
                }

                if normal_support_length is not None:
                    p1, p2 = calculate_pmse_periods(
                        observed,
                        predicted,
                        normal_support_length,
                    )
                    version_metrics.update({"PMSE1": p1, "PMSE2": p2})
                    pmse1_observed.extend(observed[:normal_support_length])
                    pmse1_predicted.extend(predicted[:normal_support_length])

                metrics["PMSE"][future_version] = version_metrics
                all_observed.extend(observed)
                all_predicted.extend(predicted)
                continue

            # Determine which trained version supplies the parameters.
            if future_version in future_parameter_sources:
                parameter_source = future_parameter_sources[future_version]

            elif future_version in version_params:
                # Existing behavior: use the same version's parameters.
                parameter_source = future_version

            else:
                raise ValueError(
                    f"No parameter source specified for {future_version!r}. "
                    "Specify it in future_parameter_sources."
                )

            if parameter_source not in version_params:
                raise ValueError(
                    f"Parameter source {parameter_source!r} "
                    "is not present in training data."
                )

            # Transfer version-specific parameters and retain shared parameters.
            model_params = {
                **version_params[parameter_source],
                **shared_params,
            }

            # Predict the new version.
            observed, predicted = _forecast_transferred_parameters(
                future_data,
                mean_value_function,
                model_params,
            )

            version_metrics = {
                "parameter_source": parameter_source,
                "PMSE": calculate_pmse(observed, predicted),
            }

            # Optional PMSE1 and PMSE2.
            if normal_support_length is not None:

                p1, p2 = calculate_pmse_periods(
                    observed,
                    predicted,
                    normal_support_length,
                )

                version_metrics.update({
                    "PMSE1": p1,
                    "PMSE2": p2,
                })

                pmse1_observed.extend(
                    observed[:normal_support_length]
                )
                pmse1_predicted.extend(
                    predicted[:normal_support_length]
                )

            metrics["PMSE"][future_version] = version_metrics

            all_observed.extend(observed)
            all_predicted.extend(predicted)

        # Overall PMSE.
        metrics["PMSE"]["overall"] = {
            "PMSE": calculate_pmse(
                all_observed,
                all_predicted,
            )
        }

        if normal_support_length is not None:

            metrics["PMSE"]["overall"].update({
                "PMSE1": calculate_pmse(
                    pmse1_observed,
                    pmse1_predicted,
                ),
                "PMSE2": calculate_pmse(
                    all_observed,
                    all_predicted,
                ),
            })

    return metrics
