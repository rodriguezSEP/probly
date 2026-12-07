"""Create TabICL / TabPFN with the shared settings and read their predictive distributions.

Everyone calls the models only through these functions, so both models are treated the same.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from tabicl import TabICLClassifier, TabICLRegressor
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.constants import ModelVersion

from pfn_uq.config import CONFIG
from probly.integrations.tabicl import tabicl_quantile_moments

MODELS = ("tabicl", "tabpfn")


def make_model(model: str, task: str) -> Any:  # noqa: ANN401
    """Create an unfitted model with the shared settings.

    Args:
        model: "tabicl" or "tabpfn".
        task: "regression" or "classification".

    Returns:
        An unfitted sklearn-style estimator with n_estimators, random_state and device from CONFIG.
        TabPFN uses the model version CONFIG["tabpfn_version"].
    """
    settings = {
        "n_estimators": CONFIG["n_estimators"],
        "random_state": CONFIG["member_random_state"],
        "device": CONFIG["device"],
    }
    if model == "tabicl":
        return TabICLRegressor(**settings) if task == "regression" else TabICLClassifier(**settings)
    if model == "tabpfn":
        version = ModelVersion[CONFIG["tabpfn_version"]]
        cls = TabPFNRegressor if task == "regression" else TabPFNClassifier
        return cls.create_default_for_version(version, **settings)
    msg = f"unknown model {model!r}, expected one of {MODELS}"
    raise ValueError(msg)


def _to_numpy(array: Any) -> np.ndarray:  # noqa: ANN401
    """Convert a torch tensor or array-like to a float numpy array."""
    detach = getattr(array, "detach", None)
    if detach is not None:
        array = detach().cpu().numpy()
    return np.asarray(array, dtype=float)


def predict_regression(model: str, fitted: Any, x: np.ndarray) -> dict[str, np.ndarray]:  # noqa: ANN401
    """Mean, variance and coverage quantiles from the model's full predictive distribution.

    Args:
        model: "tabicl" or "tabpfn".
        fitted: A fitted regressor from make_model.
        x: Features, shape (n, d).

    Returns:
        Dict with "mean", "var", "q_low" and "q_high", each of shape (n,).
        q_low / q_high are the CONFIG["coverage_quantiles"] of the full distribution.
    """
    low, high = CONFIG["coverage_quantiles"]
    if model == "tabicl":
        out = fitted.predict(x, output_type=["raw_quantiles", "quantiles"], alphas=[low, high])
        mean, var = tabicl_quantile_moments(out["raw_quantiles"])
        quantiles = np.asarray(out["quantiles"], dtype=float)
        return {"mean": mean, "var": var, "q_low": quantiles[:, 0], "q_high": quantiles[:, 1]}
    if model == "tabpfn":
        # One forward pass; mean and variance as in probly.integrations.tabpfn (full bar distribution).
        out = fitted.predict(x, output_type="full", quantiles=[low, high])
        mean = _to_numpy(out["mean"])
        var = np.maximum(_to_numpy(out["criterion"].variance(out["logits"])), np.finfo(float).tiny)
        return {
            "mean": mean,
            "var": var,
            "q_low": _to_numpy(out["quantiles"][0]),
            "q_high": _to_numpy(out["quantiles"][1]),
        }
    msg = f"unknown model {model!r}"
    raise ValueError(msg)


def predict_classification(fitted: Any, x: np.ndarray, classes: np.ndarray) -> np.ndarray:  # noqa: ANN401
    """Class probabilities aligned to a fixed list of classes.

    A model trained on a small or bootstrapped set may not have seen every class. Missing
    classes get probability 0, so all members return the same columns.

    Args:
        fitted: A fitted classifier from make_model (TabICL or TabPFN).
        x: Features, shape (n, d).
        classes: All classes of the dataset, sorted.

    Returns:
        Probabilities of shape (n, len(classes)).
    """
    proba = np.asarray(fitted.predict_proba(x), dtype=float)
    aligned = np.zeros((len(x), len(classes)))
    columns = np.searchsorted(classes, fitted.classes_)
    aligned[:, columns] = proba
    return aligned
