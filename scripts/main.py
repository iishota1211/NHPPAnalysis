from estimation.likelihood import estimate_nhpp
from models.type1.meanValueFunctions import exp
import numpy as np

def main():
    # Example usage of the estimate_nhpp function
    train_version_data = {
        "Version 1": (
            [0, 10, 20, 30, 40],
            [0, 5, 12, 18, 22]
        ),

        "Version 2": (
            [10, 20, 30, 40, 50],
            [0, 8, 15, 23, 29]
        ),

        "Version 3": (
            [20, 30, 40, 50, 60],
            [0, 6, 14, 20, 27]
        )
    }

    test_version_data = {
        "version 5": (
            [30, 40, 50, 60, 70],
            [0, 7, 16, 24, 31]
        )
    }

    mean_value_function = exp

    initial_params = [
        100,  # a1
        120,  # a2
        150,  # a3
        0.5   # shared b
    ]

    bounds = [
        (1e-8, None),  # a1
        (1e-8, None),  # a2
        (1e-8, None),  # a3
        (1e-8, None)   # b
    ]
    result = estimate_nhpp(train_version_data, mean_value_function, initial_params, bounds)

    print("Estimated parameters:", result)
    estimated_llf = result["fun"]



if __name__ == "__main__":
    main()