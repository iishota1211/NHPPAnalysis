
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln


def joint_log_likelihood(params, version_data, mean_value_function):
    """
    params:
        [a1, a2, ..., am, shared parameters...]

    version_data:
        {
            "version1": (times, cumulative_counts),
            "version2": (times, cumulative_counts),
            ...
        }

    mean_value_function:
        H(t, a_j, shared_parameters)
    """

    m = len(version_data)

    # Version-specific parameters
    a_values = params[:m]

    # Shared parameters
    shared_params = params[m:]

    total_llf = 0.0

    for j, (times, counts) in enumerate(version_data.values()):

        a = a_values[j]

        H = mean_value_function(
            times, a, *shared_params
        )

        delta_H = np.diff(H)
        delta_y = np.diff(counts)
        print(f"Version {j+1}: delta_H = {delta_H}, delta_y = {delta_y}")

        if np.any(delta_H <= 0):
            return -np.inf

        if not np.all(np.isfinite(H)):
            return -np.inf

        llf = np.sum(
            delta_y * np.log(delta_H)
            - gammaln(delta_y + 1)
        ) - H[-1]

        total_llf += llf

    return total_llf


def estimate_nhpp(version_data, mean_value_function,
                  initial_params, bounds):

    result = minimize(
        fun=lambda p: -joint_log_likelihood(
            p, version_data, mean_value_function
        ),
        x0=initial_params,
        method="L-BFGS-B",
        bounds=bounds
    )

    return {
        "parameters": result.x,
        "log_likelihood": -result.fun,
        "success": result.success,
        "message": result.message
    }