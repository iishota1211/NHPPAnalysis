
"""
Reusable reporting utilities for NHPP parameter estimation and evaluation.

Supports:
- Optimization summaries
- Version-specific parameter estimates
- Shared parameter estimates
- Joint log-likelihood and AIC
- Training-version MSE
- Future-version PMSE
- Parameter transfer reporting
"""

from collections.abc import Mapping
from pathlib import Path

import numpy as np


def _get_result_value(result, key, default=None):
    """Read a value from a dictionary or scipy OptimizeResult."""
    if isinstance(result, Mapping):
        return result.get(key, default)

    return getattr(result, key, default)


def _format_parameter(value):
    """Format parameter values consistently."""
    return f"{float(value):.6g}"


def print_nhpp_report(
    estimation_result,
    evaluation,
    train_version_data,
    version_parameter_names,
    shared_parameter_names=None,
    future_parameter_sources=None,
    output_path=None,
    title="NHPP ESTIMATION AND EVALUATION REPORT",
):
    """
    Print a formatted report for joint NHPP estimation.

    Parameters
    ----------
    estimation_result:
        scipy.optimize.OptimizeResult returned by estimate_nhpp().

    evaluation:
        Dictionary returned by evaluate_nhpp().

    train_version_data:
        Dictionary containing training data for each software version.
        Insertion order must match the estimation parameter order.

    version_parameter_names:
        Names of version-specific parameters.
        Example: ["a"]

    shared_parameter_names:
        Names of parameters shared across versions.
        Example: ["b"]

    future_parameter_sources:
        Dictionary specifying parameter transfer sources.
        Example: {"Version 35": "Version 34"}

    output_path:
        Optional path to generated CSV data.

    title:
        Report title.
    """

    if shared_parameter_names is None:
        shared_parameter_names = []

    if future_parameter_sources is None:
        future_parameter_sources = {}

    versions = list(train_version_data.keys())

    version_parameter_names = list(version_parameter_names)
    shared_parameter_names = list(shared_parameter_names)

    # ---------------------------------------------------------
    # Extract optimized parameters
    # ---------------------------------------------------------

    fitted = _get_result_value(estimation_result, "x")

    if fitted is None:
        fitted = _get_result_value(estimation_result, "parameters")

    if fitted is None:
        raise ValueError(
            "Cannot find optimized parameters in estimation_result."
        )

    fitted = np.asarray(fitted, dtype=float).reshape(-1)

    if not np.all(np.isfinite(fitted)):
        raise ValueError(
            "Optimized parameters contain NaN or infinity."
        )

    n_versions = len(versions)
    n_version_params = len(version_parameter_names)
    n_shared_params = len(shared_parameter_names)

    expected_size = (
        n_versions * n_version_params + n_shared_params
    )

    if len(fitted) != expected_size:
        raise ValueError(
            f"Parameter vector size mismatch: "
            f"expected {expected_size}, got {len(fitted)}."
        )

    # Parameter layout:
    # [version-specific parameters, ..., shared parameters]

    version_values = fitted[
        :n_versions * n_version_params
    ].reshape(n_versions, n_version_params)

    shared_values = fitted[
        n_versions * n_version_params:
    ]

    # Store fitted parameters by version.
    fitted_by_version = {}

    for version, values in zip(versions, version_values):
        fitted_by_version[version] = {
            name: float(value)
            for name, value in zip(
                version_parameter_names, values
            )
        }

    # ---------------------------------------------------------
    # 1. Report header
    # ---------------------------------------------------------

    separator = "=" * 72

    print("\n" + separator)
    print(title.center(72))
    print(separator)

    # ---------------------------------------------------------
    # 2. Optimization summary
    # ---------------------------------------------------------

    print("\n[1] OPTIMIZATION SUMMARY")

    success = _get_result_value(
        estimation_result, "success", "Unknown"
    )

    message = _get_result_value(
        estimation_result, "message", "Not provided"
    )

    iterations = _get_result_value(
        estimation_result, "nit", "Not provided"
    )

    objective = _get_result_value(
        estimation_result, "fun"
    )

    print(f"Success          : {success}")
    print(f"Optimizer message: {message}")
    print(f"Iterations       : {iterations}")

    if objective is not None:
        print(f"Final objective  : {float(objective):.8f}")

    # ---------------------------------------------------------
    # 3. Version-specific parameter estimates
    # ---------------------------------------------------------

    print("\n[2] ESTIMATED VERSION-SPECIFIC PARAMETERS")

    headers = ["Version"] + version_parameter_names

    widths = [
        max(16, len(header) + 2)
        for header in headers
    ]

    print(
        "  ".join(
            header.ljust(width)
            for header, width in zip(headers, widths)
        )
    )

    print(
        "  ".join("-" * width for width in widths)
    )

    for version, values in zip(versions, version_values):

        row = [version] + [
            _format_parameter(value)
            for value in values
        ]

        print(
            "  ".join(
                value.ljust(width)
                for value, width in zip(row, widths)
            )
        )

    # ---------------------------------------------------------
    # 4. Shared parameters
    # ---------------------------------------------------------

    print("\n[3] SHARED PARAMETERS")

    if shared_parameter_names:

        for name, value in zip(
            shared_parameter_names, shared_values
        ):
            print(
                f"{name:<18}: {_format_parameter(value)}"
            )

    else:
        print("No shared parameters.")

    # ---------------------------------------------------------
    # 5. Likelihood and AIC
    # ---------------------------------------------------------

    print("\n[4] LIKELIHOOD AND MODEL SELECTION")

    log_likelihood = evaluation.get("log_likelihood")
    aic = evaluation.get("AIC")

    if log_likelihood is not None:
        print(
            f"Joint log-likelihood: "
            f"{float(log_likelihood):.8f}"
        )

    if aic is not None:
        print(f"AIC                 : {float(aic):.8f}")

    # ---------------------------------------------------------
    # 6. Training-version evaluation
    # ---------------------------------------------------------

    print("\n[5] TRAINING-VERSION EVALUATION")

    mse_results = evaluation.get("MSE", {})

    if mse_results:

        for version, mse in mse_results.items():
            print(
                f"{version:<18} MSE: {float(mse):.6f}"
            )

    else:
        print("No MSE results available.")

    # ---------------------------------------------------------
    # 7. Future-version evaluation and parameter transfer
    # ---------------------------------------------------------

    print("\n[6] FUTURE-VERSION PARAMETER TRANSFER")

    pmse_results = evaluation.get("PMSE", {})

    for future_version, details in pmse_results.items():

        print(f"\n{future_version}:")

        source = future_parameter_sources.get(
            future_version
        )

        # Use evaluation metadata if available.
        if isinstance(details, Mapping):
            source = details.get(
                "parameter_source", source
            )

        print(f"  Parameter source: {source}")

        if source in fitted_by_version:

            transferred_parameters = (
                fitted_by_version[source]
            )

            for name, value in transferred_parameters.items():
                print(
                    f"  Transferred {name}: "
                    f"{_format_parameter(value)}"
                )

            for name, value in zip(
                shared_parameter_names, shared_values
            ):
                print(
                    f"  Shared {name}: "
                    f"{_format_parameter(value)}"
                )

        if isinstance(details, Mapping):
            pmse = details.get("PMSE")

            if pmse is not None:
                print(f"  PMSE: {float(pmse):.6f}")

        else:
            print(f"  PMSE: {details}")

    if not pmse_results:
        print("No future-version evaluation available.")

    # ---------------------------------------------------------
    # 8. Output information
    # ---------------------------------------------------------

    if output_path is not None:

        print("\n[7] OUTPUT")

        print(
            f"Generated observations: {Path(output_path)}"
        )

    # ---------------------------------------------------------
    # End report
    # ---------------------------------------------------------

    print("\n" + separator)
    print("END OF REPORT".center(72))
    print(separator + "\n")
