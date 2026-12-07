from estimation.likelihood import estimate_nhpp
from estimation.evaluation import evaluate_nhpp
from models.type1.meanValueFunctions import exp
import numpy as np

def main():
    # Each value must be (observation_times, cumulative_failure_counts).
    train_version_data = {
        "Version 1": (
            [0, 10, 20, 30, 40],
            [0, 5, 12, 18, 22]
        ),
        "Version 2": (
            [0, 10, 20, 30, 40],
            [0, 8, 15, 23, 29]
        )
    }

    future_version_data = {
        "Version 1": (
            [50, 60],
            [14, 15]
        ),
        "Version 2": (
            [50, 60],
            [19, 20]
        )
    }

    mean_value_function = exp

    initial_params = [
        20.0, 0.1,  # Version 1: loc, scale
        30.0, 0.1,  # Version 2: loc, scale
        0.8         # Shared: shape (accepted by exp, if not used)
    ]

    version_parameter_names = ["loc", "scale"]
    shared_parameter_names = ["shape"]

    bounds = [
        (1e-8, None),
        (1e-8, None),
        (1e-8, None),
        (1e-8, None),
        (1e-8, None)
    ]

    result = estimate_nhpp(
        train_version_data,
        mean_value_function,
        initial_params,
        bounds,
        version_parameter_names,
        shared_parameter_names
    )

    print("Estimated Parameters:")
    print(result["parameters"])

    evaluation = evaluate_nhpp(
        estimation_result=result,
        train_version_data=train_version_data,
        mean_value_function=mean_value_function,
        version_parameter_names=version_parameter_names,
        shared_parameter_names=shared_parameter_names,
        future_version_data=future_version_data,
        normal_support_length=1
    )

    # Joint AIC
    aic = evaluation["AIC"]

    # In-sample MSE
    mse = evaluation["MSE"]

    # PMSE for Version 3
    pmse1 = evaluation["PMSE"]["Version 1"]["PMSE1"]
    pmse2 = evaluation["PMSE"]["Version 1"]["PMSE2"]

    print("AIC:", aic)
    print("MSE:", mse)
    print("PMSE1:", pmse1)
    print("PMSE2:", pmse2)


if __name__ == "__main__":
    main()