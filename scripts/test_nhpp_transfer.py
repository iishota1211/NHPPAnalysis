"""
Synthetic integration test for joint NHPP estimation and Version 34 -> Version 35
parameter transfer.

Run from the project root:
    python test_nhpp_transfer.py

Requirements:
    numpy, scipy
    The project modules:
        estimation/likelihood.py
        estimation/evaluation.py

This test uses a simple exponential mean-value function:
    H(t) = a * (1 - exp(-b*t))

It tests the estimation/evaluation pipeline, not the correctness of any
particular Type-I or Type-II model formula.
"""

import csv
from pathlib import Path

import numpy as np

from estimation.likelihood import estimate_nhpp
from estimation.evaluation import evaluate_nhpp
from estimation.reporting import print_nhpp_report

def exponential_mean_value(t, a, b):
    """Goel-Okumoto-style exponential NHPP mean-value function."""
    t = np.asarray(t, dtype=float)
    return a * (1.0 - np.exp(-b * t))


def generate_version_data(rng, a, b, times):
    """Generate NHPP cumulative counts by sampling independent increments."""
    times = np.asarray(times, dtype=float)
    all_times = np.concatenate(([0.0], times))

    mean_values = exponential_mean_value(all_times, a=a, b=b)
    mean_increments = np.diff(mean_values)

    if np.any(mean_increments < 0):
        raise ValueError("Mean-value function must be non-decreasing.")

    increments = rng.poisson(mean_increments)
    cumulative_counts = np.cumsum(increments)

    return times, cumulative_counts


def main():
    rng = np.random.default_rng(20261207)
    times = np.arange(1.0, 41.0)

    # Versions 30-34 are training data.
    # Version 35 is deliberately generated using Version 34's true parameters,
    # so this is a controlled test of the Version 34 -> Version 35 transfer.
    true_parameters = {
        "Version 30": {"a": 115.0, "b": 0.075},
        "Version 31": {"a": 125.0, "b": 0.080},
        "Version 32": {"a": 135.0, "b": 0.085},
        "Version 33": {"a": 145.0, "b": 0.090},
        "Version 34": {"a": 155.0, "b": 0.095},
        "Version 35": {"a": 155.0, "b": 0.095},
    }

    generated_data = {}
    for version, parameters in true_parameters.items():
        generated_data[version] = generate_version_data(
            rng=rng,
            a=parameters["a"],
            b=parameters["b"],
            times=times,
        )

    train_version_data = {
        version: generated_data[version]
        for version in (
            "Version 30",
            "Version 31",
            "Version 32",
            "Version 33",
            "Version 34",
        )
    }

    test_version_data = {
        "Version 35": generated_data["Version 35"]
    }

    # Save the generated observations for inspection/reuse.
    rows = []
    for version, (version_times, counts) in generated_data.items():
        split = "test" if version == "Version 35" else "train"
        for t, count in zip(version_times, counts):
            rows.append({
                "version": version,
                "split": split,
                "time": t,
                "cumulative_count": int(count),
            })

    output_csv = Path(__file__).with_name("synthetic_nhpp_test_data.csv")
    with output_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["version", "split", "time", "cumulative_count"],
        )
        writer.writeheader()
        writer.writerows(rows)

    version_parameter_names = ["a"]
    shared_parameter_names = ["b"]

    # Parameter order:
    # [a30, a31, a32, a33, a34, b]
    initial_params = [370.0] * len(train_version_data) + [0.45]

    bounds = (
        [(1.0, 500.0)] * len(train_version_data)
        + [(0.001, 1.0)]
    )

    # Joint MLE uses Versions 30-34 only.
    result = estimate_nhpp(
        version_data=train_version_data,
        mean_value_function=exponential_mean_value,
        initial_params=initial_params,
        bounds=bounds,
        version_parameter_names=version_parameter_names,
        shared_parameter_names=shared_parameter_names,
    )

    if not result.success:
        raise RuntimeError(
            f"MLE optimization failed: {result.message}"
        )

    # Evaluate Version 35 using Version 34's fitted parameters.
    evaluation = evaluate_nhpp(
        estimation_result=result,
        train_version_data=train_version_data,
        mean_value_function=exponential_mean_value,
        version_parameter_names=version_parameter_names,
        shared_parameter_names=shared_parameter_names,
        future_version_data=test_version_data,
        future_parameter_sources={
            "Version 35": "Version 34"
        },
    )

    print_nhpp_report(
        estimation_result=result,
        evaluation=evaluation,
        train_version_data=train_version_data,
        version_parameter_names=version_parameter_names,
        shared_parameter_names=shared_parameter_names,
        future_parameter_sources={
            "Version 35": "Version 34"
        },
        output_path=output_csv,
    )

if __name__ == "__main__":
    main()
