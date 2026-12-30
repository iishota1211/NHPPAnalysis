
"""Run joint multi-version NHPP estimation for all Type-I and Type-II models.

Run from the repository root:
    python scripts/main.py

Select versions in the configuration below. Results are saved as JSON.
"""

from bisect import bisect_right
from datetime import datetime
import calendar
import json
from pathlib import Path

import numpy as np

from estimation.likelihood import estimate_nhpp
from estimation.evaluation import evaluate_nhpp
from estimation.initialization import initialize_nhpp_parameters
from models.registry import get_model

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

# Sweep suffixes of the selected training version range.
FIRST_TRAINING_VERSION = 29
TEST_VERSION = 35

TYPE1_MODELS = [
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


def make_result_path(output_dir, timestamp):
    timestamp_label = timestamp.strftime("%Y-%m-%d_%H-%M-%S-%f")
    filename = f"nhpp_all_models_results_{timestamp_label}.json"
    output_path = output_dir / filename

    suffix = 1
    while output_path.exists():
        output_path = output_dir / (
            f"nhpp_all_models_results_{timestamp_label}_{suffix}.json"
        )
        suffix += 1

    return output_path


def _add_months(value, months):
    month_index = value.month - 1 + months
    year = value.year + month_index // 12
    month = month_index % 12 + 1
    day = min(value.day, calendar.monthrange(year, month)[1])
    return value.replace(year=year, month=month, day=day)


def prepare_selected_version_data(source_data, training_versions, test_version):
    if not training_versions:
        raise ValueError("At least one training version must be selected.")
    if len(set(training_versions)) != len(training_versions):
        raise ValueError("Training version selections must be unique.")
    if test_version in training_versions:
        raise ValueError("The test version cannot also be a training version.")

    selected_versions = [*training_versions, test_version]
    timestamps_by_version = {}
    for version in selected_versions:
        if version not in source_data:
            raise KeyError(f"Version {version!r} is not present in the source data.")

        try:
            timestamps = [
                datetime.fromisoformat(value)
                for value in source_data[version]
            ]
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Version {version!r} contains an invalid ISO timestamp."
            ) from error

        if not timestamps:
            raise ValueError(f"Version {version!r} has no timestamps.")
        if any(
            current < previous
            for previous, current in zip(timestamps, timestamps[1:])
        ):
            raise ValueError(f"Version {version!r} timestamps are not sorted.")
        timestamps_by_version[version] = timestamps

    time_origin = min(
        timestamps_by_version[version][0]
        for version in selected_versions
    )

    def convert_version(version):
        timestamps = timestamps_by_version[version]
        first_timestamp = timestamps[0]
        last_timestamp = timestamps[-1]
        sample_timestamps = [first_timestamp]

        month_offset = 1
        while True:
            sample_timestamp = _add_months(first_timestamp, month_offset)
            if sample_timestamp > last_timestamp:
                break
            sample_timestamps.append(sample_timestamp)
            month_offset += 1

        if sample_timestamps[-1] < last_timestamp:
            sample_timestamps.append(last_timestamp)

        first_event_index = bisect_right(timestamps, first_timestamp)
        return {
            "times": [
                (sample - time_origin).total_seconds() / 86400
                for sample in sample_timestamps
            ],
            "counts": [
                bisect_right(timestamps, sample) - first_event_index
                for sample in sample_timestamps
            ],
        }

    training_data = {
        version: convert_version(version)
        for version in training_versions
    }
    test_data = {test_version: convert_version(test_version)}
    return training_data, test_data, time_origin


def make_training_version_cases(source_data, first_training_version, test_version):
    if first_training_version >= test_version:
        raise ValueError(
            "The first training version must be older than the test version."
        )

    version_numbers = {}
    for version_name in source_data:
        prefix, separator, number = version_name.partition("_")
        if prefix != "version" or not separator:
            continue
        try:
            version_number = int(number)
        except ValueError as error:
            raise ValueError(
                f"Invalid version key {version_name!r}; expected 'version_<number>'."
            ) from error
        if version_number in version_numbers:
            raise ValueError(f"Duplicate version number {version_number} in source data.")
        version_numbers[version_number] = version_name

    if test_version not in version_numbers:
        raise KeyError(f"Test version {test_version} is not present in the source data.")
    if first_training_version not in version_numbers:
        raise KeyError(
            f"First training version {first_training_version} "
            "is not present in the source data."
        )

    available_training_versions = [
        version_numbers[number]
        for number in sorted(version_numbers)
        if first_training_version <= number < test_version
    ]
    return [
        available_training_versions[start:]
        for start in range(len(available_training_versions))
    ]


def _update_combination_best_model(combination):
    candidates = []
    for kind, models in combination["results"].items():
        for model_name, model_result in models.items():
            aic = model_result.get("evaluation", {}).get("AIC")
            optimization = model_result.get("optimization", {})
            if (
                model_result.get("error") is None
                and optimization.get("success", False)
                and aic is not None
                and np.isfinite(aic)
            ):
                candidates.append({
                    "kind": kind,
                    "model": model_name,
                    "AIC": float(aic),
                })

    best_model = (
        min(candidates, key=lambda candidate: candidate["AIC"])
        if candidates
        else None
    )
    combination["best_model"] = best_model
    combination["best_aic"] = best_model["AIC"] if best_model else None


def _ranked_combinations(combinations):
    return sorted(
        combinations,
        key=lambda combination: (
            combination["best_aic"] is None,
            (
                combination["best_aic"]
                if combination["best_aic"] is not None
                else float("inf")
            ),
            combination["training_versions"],
        ),
    )


def _sweep_output(metadata, combinations):
    ranked_combinations = _ranked_combinations(combinations)
    best_combination = next(
        (
            combination
            for combination in ranked_combinations
            if combination["best_aic"] is not None
        ),
        None,
    )
    minimum_aic_dataset = None
    if best_combination is not None:
        minimum_aic_dataset = {
            "training_versions": best_combination["training_versions"],
            "test_version": best_combination["test_version"],
            "time_origin": best_combination["time_origin"],
            **best_combination["best_model"],
        }

    return {
        "metadata": metadata,
        "dataset_combinations": ranked_combinations,
        "minimum_aic_dataset": minimum_aic_dataset,
    }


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

def run_model(
    kind,
    model_name,
    train_data,
    test_data,
    future_parameter_sources,
):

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
            future_parameter_sources=future_parameter_sources,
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

    data_path = base_path / "data" / "filtered_data_sorted.json"

    output_dir = base_path / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    run_started_at = datetime.now()
    output_path = make_result_path(output_dir, run_started_at)

    # Load data
    with open(data_path, "r", encoding="utf-8") as f:
        filtered_data = json.load(f)

    training_cases = make_training_version_cases(
        filtered_data,
        FIRST_TRAINING_VERSION,
        TEST_VERSION,
    )
    test_version_name = f"version_{TEST_VERSION}"
    combinations = []
    prepared_cases = []
    for training_versions in training_cases:
        train_data, test_data, time_origin = prepare_selected_version_data(
            source_data=filtered_data,
            training_versions=training_versions,
            test_version=test_version_name,
        )
        prepared_cases.append((train_data, test_data, time_origin))
        combinations.append({
            "training_versions": training_versions,
            "test_version": test_version_name,
            "time_origin": time_origin.isoformat(),
            "best_aic": None,
            "best_model": None,
            "results": {
                "type1": {},
                "type2": {},
            },
        })

    metadata = {
        "date": run_started_at.isoformat(),
        "first_training_version": FIRST_TRAINING_VERSION,
        "test_version": test_version_name,
        "training_combinations": len(combinations),
        "models_per_combination": sum(
            len(models) for models in MODEL_GROUPS.values()
        ),
        "total_model_runs": len(combinations) * sum(
            len(models) for models in MODEL_GROUPS.values()
        ),
        "aic_comparison_note": (
            "AIC values are sorted as requested; comparisons across training "
            "sets with different observations are not directly equivalent."
        ),
    }

    def save_results():
        results = _sweep_output(metadata, combinations)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(
                convert_to_json_serializable(results),
                f,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
            )

    save_results()

    for combination, (train_data, test_data, time_origin) in zip(
        combinations, prepared_cases
    ):
        training_versions = combination["training_versions"]
        combination["time_origin"] = time_origin.isoformat()
        future_parameter_sources = {
            test_version_name: training_versions[-1],
        }

        print("\n" + "=" * 70)
        print(
            "Training versions:",
            ", ".join(training_versions),
            "| Test version:",
            test_version_name,
        )
        print("=" * 70)

        for kind, model_names in MODEL_GROUPS.items():
            for model_name in model_names:
                model_result = run_model(
                    kind=kind,
                    model_name=model_name,
                    train_data=train_data,
                    test_data=test_data,
                    future_parameter_sources=future_parameter_sources,
                )
                combination["results"][kind][model_name] = model_result
                _update_combination_best_model(combination)
                save_results()

        print("Best model for this combination:", combination["best_model"])

    print("\nResults saved to:")
    print(output_path)
    print("Minimum AIC dataset:", _sweep_output(metadata, combinations)["minimum_aic_dataset"])


if __name__ == "__main__":
    main()
