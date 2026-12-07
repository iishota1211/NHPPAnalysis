"""Registry for all 11 Type-I and 11 Type-II NHPP models.

Use ``get_model(kind, name)`` to obtain a mean-value function and its
parameter metadata. Parameter order is the order in ``parameter_names``.
"""

from dataclasses import dataclass
from typing import Callable

try:
    from models.type1 import meanValueFunctions as type1
    from models.type2 import meanValueFunctions as type2
except ImportError:  # supports imports as scripts.models.registry from repo root
    from .type1 import meanValueFunctions as type1
    from .type2 import meanValueFunctions as type2


@dataclass(frozen=True)
class ModelSpec:
    name: str
    kind: str
    function: Callable
    parameter_names: tuple[str, ...]
    bounds: tuple[tuple[float | None, float | None], ...]
    description: str


# Bounds use (lower, upper); None means unbounded.
_TYPE1 = {
    "exp": (type1.exp, ("a", "b"), ((1e-10, None), (1e-10, None)), "Exponential / Goel-Okumoto"),
    "gamma": (type1.gamma, ("a", "b", "c"), ((1e-10, None), (1e-8, None), (1e-10, None)), "Gamma"),
    "pareto": (type1.pareto, ("a", "b", "c"), ((1e-10, None), (1e-8, None), (1e-10, None)), "Pareto / Lomax"),
    "tnorm": (type1.tnorm, ("a", "b", "c"), ((1e-10, None), (None, None), (1e-8, None)), "Truncated normal"),
    "tlogist": (type1.tlogist, ("a", "b", "c"), ((1e-10, None), (None, None), (1e-8, None)), "Truncated logistic"),
    "txvmax": (type1.txvmax, ("a", "b", "c"), ((1e-10, None), (None, None), (1e-8, None)), "Truncated extreme-value maximum"),
    "txvmin": (type1.txvmin, ("a", "b", "c"), ((1e-10, None), (None, None), (1e-8, None)), "Truncated extreme-value minimum"),
    "lnorm": (type1.lnorm, ("a", "b", "c"), ((1e-10, None), (None, None), (1e-8, None)), "Log-normal"),
    "llogist": (type1.llogist, ("a", "b", "c"), ((1e-10, None), (None, None), (1e-8, None)), "Log-logistic"),
    "lxvmax": (type1.lxvmax, ("a", "b", "c"), ((1e-10, None), (None, None), (1e-8, None)), "Log-extreme-value maximum"),
    "lxvmin": (type1.lxvmin, ("a", "b", "c"), ((1e-10, None), (None, None), (1e-8, None)), "Log-extreme-value minimum"),
}

_TYPE2 = {
    "exp": (type2.exp, ("a",), ((1e-10, None),), "Exponential / homogeneous Poisson process"),
    "gamma": (type2.gamma, ("b", "c"), ((1e-8, None), (1e-10, None)), "Gamma"),
    "pareto": (type2.pareto, ("b", "c"), ((1e-8, None), (1e-10, None)), "Pareto / Musa-Okumoto"),
    "tnorm": (type2.tnorm, ("b", "c"), ((None, None), (1e-8, None)), "Truncated normal"),
    "tlogist": (type2.tlogist, ("b", "c"), ((None, None), (1e-8, None)), "Truncated logistic"),
    "txvmax": (type2.txvmax, ("b", "c"), ((None, None), (1e-8, None)), "Truncated extreme-value maximum"),
    "txvmin": (type2.txvmin, ("b", "c"), ((None, None), (1e-8, None)), "Cox-Lewis / truncated extreme-value minimum"),
    "lnorm": (type2.lnorm, ("b", "c"), ((None, None), (1e-8, None)), "Log-normal"),
    "llogist": (type2.llogist, ("b", "c"), ((None, None), (1e-8, None)), "Log-logistic"),
    "lxvmax": (type2.lxvmax, ("b", "c"), ((None, None), (1e-8, None)), "Log-extreme-value maximum"),
    "lxvmin": (type2.lxvmin, ("b", "c"), ((None, None), (1e-8, None)), "Power-law / log-extreme-value minimum"),
}


def get_model(kind: str, name: str) -> ModelSpec:
    """Return model function, parameter names, bounds, and description."""
    normalized_kind = str(kind).lower().replace("type-", "type").replace("type", "")
    if normalized_kind in {"1", "i"}:
        table, label = _TYPE1, "type1"
    elif normalized_kind in {"2", "ii"}:
        table, label = _TYPE2, "type2"
    else:
        raise ValueError("kind must be 'type1'/'type2' (or 1/2)")
    key = str(name).lower().replace("-", "").replace("_", "")
    aliases = {
        "exponential": "exp", "goelokumoto": "exp", "homogeneouspoisson": "exp",
        "truncatednormal": "tnorm", "normal": "tnorm",
        "truncatedlogistic": "tlogist", "logistic": "tlogist",
        "truncatedextremevaluemaximum": "txvmax", "xvmax": "txvmax",
        "truncatedextremevalueminimum": "txvmin", "xvmin": "txvmin",
        "lognormal": "lnorm", "loglogistic": "llogist",
        "logextremevaluemaximum": "lxvmax", "lxvmaximum": "lxvmax",
        "logextremevalueminimum": "lxvmin", "lxvminimum": "lxvmin",
        "musaokumoto": "pareto", "powerlaw": "lxvmin", "coxlewis": "txvmin",
    }
    key = aliases.get(key, key)
    if key not in table:
        raise KeyError(f"Unknown {label} model {name!r}. Available: {', '.join(table)}")
    function, parameter_names, bounds, description = table[key]
    return ModelSpec(key, label, function, parameter_names, bounds, description)


def list_models(kind: str | None = None) -> tuple[str, ...]:
    """List model keys; pass kind='type1' or 'type2' to filter."""
    if kind is None:
        return tuple(_TYPE1) + tuple(_TYPE2)
    return tuple(_TYPE1 if get_model(kind, "exp").kind == "type1" else _TYPE2)
