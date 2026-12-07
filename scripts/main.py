
"""Run joint multi-version NHPP estimation for all Type-I and Type-II models.

Run from the repository root:
    python scripts/main.py

Results are saved as JSON.
"""

from estimation.likelihood import estimate_nhpp
from estimation.evaluation import evaluate_nhpp
from estimation.initialization import initialize_nhpp_parameters
from models.registry import get_model

import json
import numpy as np

from pathlib import Path
from datetime import datetime


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

TYPE1_MODELS = [
    "gamma",
    "pareto",
    "tnorm",
    "tlogist",
    "txvmax",
    "txvmin",
    "lnorm",
    "llogist",
    "lxvmax",
    "lxvmin",
]

TYPE2_MODELS = [
    "exp",
    "gamma",
    "pareto",
    "tnorm",
    "tlogist",
    "txvmax",
    "txvmin",
    "lnorm",
    "llogist",
    "lxvmax",
    "lxvmin",
]

MODEL_GROUPS = {
    "type1": TYPE1_MODELS,
    "type2": TYPE2_MODELS,
}

# Prediction configuration
FUTURE_PARAMETER_SOURCES = {
    "version_35": "version_34"
}

NORMAL_SUPPORT_LENGTH = 1


# ---------------------------------------------------------
# JSON serialization
# ---------------------------------------------------------

def convert_to_json_serializable(obj):
    """Convert NumPy and other common numerical objects to JSON types."""

    if isinstance(obj, dict):
        return {
            str(k): convert_to_json_serializable(v)
            for k, v in obj.items()
        }

    if isinstance(obj, (list, tuple)):
        return [
            convert_to_json_serializable(v)
            for v in obj
        ]

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, np.integer):
        return int(obj)

    if isinstance(obj, np.floating):
        return float(obj)

    if isinstance(obj, np.bool_):
        return bool(obj)

    if isinstance(obj, np.generic):
        return obj.item()

    if isinstance(obj, float) and not np.isfinite(obj):
        return None

    if isinstance(obj, dict):
        return {
            str(k): convert_to_json_serializable(v)
            for k, v in obj.items()
        }

    return obj


# ---------------------------------------------------------
# Parameter configuration
# ---------------------------------------------------------

def configure_model(spec, n_versions):

    if spec.kind == "type1":

        # Type-I: first parameter is version-specific.
        version_parameter_names = [spec.parameter_names[0]]

        shared_parameter_names = list(
            spec.parameter_names[1:]
        )

        bounds = (
            [spec.bounds[0]] * n_versions
            + list(spec.bounds[1:])
        )

    else:

        # Type-II: all parameters are shared,
        # following the original main.py implementation.
        version_parameter_names = []

        shared_parameter_names = list(
            spec.parameter_names
        )

        bounds = list(spec.bounds)

    return (
        version_parameter_names,
        shared_parameter_names,
        bounds,
    )


# ---------------------------------------------------------
# Estimate and evaluate one model
# ---------------------------------------------------------

def run_model(kind, model_name, train_data, test_data):

    print("\n" + "=" * 70)
    print(f"Running {kind.upper()} / {model_name}")
    print("=" * 70)

    try:

        # Get model specification
        spec = get_model(kind, model_name)

        mean_value_function = spec.function

        # Configure parameters
        (
            version_parameter_names,
            shared_parameter_names,
            bounds,
        ) = configure_model(
            spec,
            len(train_data)
        )

        # -------------------------------------------------
        # Initialization
        # -------------------------------------------------

        initial_params, initial_llf = initialize_nhpp_parameters(
            version_data=train_data,
            mean_value_function=mean_value_function,
            bounds=bounds,
            version_parameter_names=version_parameter_names,
            shared_parameter_names=shared_parameter_names,
        )

        print("Initial parameters:", initial_params)
        print("Initial log-likelihood:", initial_llf)

        # -------------------------------------------------
        # Maximum likelihood estimation
        # -------------------------------------------------

        result = estimate_nhpp(
            version_data=train_data,
            mean_value_function=mean_value_function,
            initial_params=initial_params,
            bounds=bounds,
            version_parameter_names=version_parameter_names,
            shared_parameter_names=shared_parameter_names,
        )

        print("Optimization success:", result.success)
        print("Estimated parameters:", result.parameters)
        print("Joint log-likelihood:", result.log_likelihood)

        # -------------------------------------------------
        # Evaluation
        # -------------------------------------------------

        evaluation = evaluate_nhpp(
            estimation_result=result,
            train_version_data=train_data,
            mean_value_function=mean_value_function,
            version_parameter_names=version_parameter_names,
            shared_parameter_names=shared_parameter_names,
            future_version_data=test_data,
            future_parameter_sources=FUTURE_PARAMETER_SOURCES,
            normal_support_length=NORMAL_SUPPORT_LENGTH,
        )

        print("AIC:", evaluation["AIC"])
        print("MSE:", evaluation["MSE"])
        print("PMSE:", evaluation["PMSE"])

        # -------------------------------------------------
        # Save model results
        # -------------------------------------------------

        model_result = {
            "kind": kind,
            "model": model_name,
            "description": spec.description,

            "optimization": {
                "success": result.success,
                "message": str(result.message),
            },

            "initialization": {
                "parameters": initial_params,
                "log_likelihood": initial_llf,
            },

            "estimation": {
                "parameters": result.parameters,
                "joint_log_likelihood": result.log_likelihood,
            },

            "evaluation": evaluation,

            "error": None,
        }

        print(f"{kind}/{model_name} completed.")

        return convert_to_json_serializable(model_result)

    except Exception as e:

        print(f"ERROR: {kind}/{model_name}")
        print(f"Reason: {str(e)}")

        return {
            "kind": kind,
            "model": model_name,
            "optimization": {
                "success": False,
            },
            "error": str(e),
        }


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    # Data paths
    base_path = Path(__file__).parent

    data_path = base_path / "data" / "data.json"

    output_dir = base_path / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "nhpp_all_models_results.json"

    # Load data
    with open(data_path, "r", encoding="utf-8") as f:
        filtered_data = json.load(f)

    train_data = filtered_data["training_data"]
    test_data = filtered_data["test_data"]

    print("Training versions:", len(train_data))
    print("Testing versions:", len(test_data))

    # Store all results
    all_results = {
        "metadata": {
            "date": datetime.now().isoformat(),
            "training_versions": len(train_data),
            "testing_versions": len(test_data),
            "total_models": sum(
                len(models)
                for models in MODEL_GROUPS.values()
            ),
        },
        "results": {
            "type1": {},
            "type2": {},
        },
    }

    # -----------------------------------------------------
    # Iterate through all models
    # -----------------------------------------------------

    for kind, model_names in MODEL_GROUPS.items():

        print("\n\n")
        print("#" * 70)
        print(f"STARTING {kind.upper()} MODELS")
        print("#" * 70)

        for model_name in model_names:

            model_result = run_model(
                kind=kind,
                model_name=model_name,
                train_data=train_data,
                test_data=test_data,
            )

            all_results["results"][kind][model_name] = model_result

            # Save after every model.
            # This protects completed results if a later model fails.
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(
                    convert_to_json_serializable(all_results),
                    f,
                    indent=4,
                    ensure_ascii=False,
                    allow_nan=False,
                )

    # -----------------------------------------------------
    # Summary
    # -----------------------------------------------------

    print("\n\n")
    print("=" * 70)
    print("ALL MODELS COMPLETED")
    print("=" * 70)

    for kind, models in all_results["results"].items():

        successful = sum(
            1
            for model in models.values()
            if model.get("optimization", {}).get("success", False)
            and model.get("error") is None
        )

        print(
            f"{kind.upper()}: "
            f"{successful}/{len(models)} successful"
        )

    print("\nResults saved to:")
    print(output_path)


if __name__ == "__main__":
    main()
