"""Example entry point for joint multi-version NHPP estimation.

Run from the repository root with: python scripts/main.py
Change MODEL_KIND and MODEL_NAME to select any registered model.
"""

from estimation.likelihood import estimate_nhpp
from estimation.evaluation import evaluate_nhpp
from estimation.initialization import initialize_nhpp_parameters
from models.registry import get_model, list_models

import argparse
import json
from pathlib import Path

import numpy as np


MODEL_KIND = "type1"
MODEL_NAME = "pareto"


def main():

    DATA_PATH = Path(__file__).parent / "data" / "data.json"

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        filtered_data = json.load(f)

    # Training versions: 30–34
    train_version_data = filtered_data["training_data"]

    # Test version: 35
    test_version_data = filtered_data["test_data"]

    spec = get_model(MODEL_KIND, MODEL_NAME)

    mean_value_function = spec.function

    if spec.kind == "type1":
        version_parameter_names = [spec.parameter_names[0]]
        shared_parameter_names = list(spec.parameter_names[1:])
        n_versions = len(train_version_data)
        bounds = [spec.bounds[0]] * n_versions + list(spec.bounds[1:])
    else:
        version_parameter_names = []
        shared_parameter_names = list(spec.parameter_names)
        bounds = list(spec.bounds)

    initial_params, initial_llf = initialize_nhpp_parameters(
        version_data=train_version_data,
        mean_value_function=mean_value_function,
        bounds=bounds,
        version_parameter_names=version_parameter_names,
        shared_parameter_names=shared_parameter_names,
    )

    print("Automatically generated initial parameters:")
    print(initial_params)

    print("Initial log-likelihood:", initial_llf)

    result = estimate_nhpp(
        version_data=train_version_data,
        mean_value_function=mean_value_function,
        initial_params=initial_params,
        bounds=bounds,
        version_parameter_names=version_parameter_names,
        shared_parameter_names=shared_parameter_names,
    )

    # Evaluate prediction using Version 35
    evaluation = evaluate_nhpp(
        estimation_result=result,
        train_version_data=train_version_data,
        mean_value_function=mean_value_function,
        version_parameter_names=version_parameter_names,
        shared_parameter_names=shared_parameter_names,
        future_version_data=test_version_data,
        future_parameter_sources={"version_35": "version_34"},
        normal_support_length=1,
    )

    print(f"Model: {spec.kind}/{spec.name} ({spec.description})")

    print("Number of training versions:", len(train_version_data))
    print("Optimization success:", result.success, result.message)

    print("Estimated parameters:", result.parameters)
    print("Joint log-likelihood:", result.log_likelihood)

    print("AIC:", evaluation["AIC"])
    print("MSE:", evaluation["MSE"])
    print("PMSE:", evaluation["PMSE"])


if __name__ == "__main__":
    main()
