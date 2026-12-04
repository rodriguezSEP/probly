"""Phase 2: bootstrap ensemble of one PFN and its uncertainty decomposition.

Members are created with probly's ensemble (reset_params=False). The decomposition uses the
same formulas as probly's SecondOrderVarianceDecomposition / SecondOrderEntropyDecomposition.
They are computed here directly because probly's dispatch currently fails on the ensemble
output ("Ambiguous dispatch: NumpySample or GaussianDistributionSample").
"""

from __future__ import annotations

from typing import Any

import numpy as np
from probly.method.ensemble import ensemble

from pfn_uq.config import CONFIG
from pfn_uq.models import make_model, predict_classification, predict_regression


def bootstrap_rows(y: np.ndarray, rng: np.random.Generator, *, stratify: bool) -> np.ndarray:
    """Draw row indices with replacement; stratified by class for classification.

    Args:
        y: Training targets.
        rng: Random generator.
        stratify: Draw within each class separately, so every member sees every class.

    Returns:
        Row indices of the bootstrap sample.
    """
    n = round(CONFIG["bootstrap_frac"] * len(y))
    if not stratify:
        return rng.integers(0, len(y), size=n)
    rows = []
    for label in np.unique(y):
        same = np.flatnonzero(y == label)
        k = max(1, round(n * len(same) / len(y)))
        rows.append(rng.choice(same, size=k, replace=True))
    return np.concatenate(rows)


def fit_bootstrap_ensemble(model: str, task: str, x: np.ndarray, y: np.ndarray, seed: int) -> list[Any]:
    """Fit CONFIG["n_members"] copies of one model, each on its own bootstrap sample.

    All members share the same settings and random_state, so they differ only in their data.

    Args:
        model: "tabicl" or "tabpfn".
        task: "regression" or "classification".
        x: Training features.
        y: Training targets.
        seed: Seed of the run.

    Returns:
        The fitted members.
    """
    rng = np.random.default_rng([seed, 2])
    members = list(ensemble(make_model(model, task), num_members=CONFIG["n_members"], reset_params=False))
    for member in members:
        rows = bootstrap_rows(y, rng, stratify=task == "classification")
        member.fit(x[rows], y[rows])
    return members


def _entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=-1)


def regression_uncertainty(model: str, members: list[Any], x: np.ndarray) -> dict[str, np.ndarray]:
    """Law of total variance over the members, plus ensemble coverage quantiles.

    Args:
        model: "tabicl" or "tabpfn".
        members: Fitted members from fit_bootstrap_ensemble.
        x: Evaluation features.

    Returns:
        Dict with "total", "aleatoric", "epistemic", "mean", "q_low", "q_high", each of shape (n,).
        q_low / q_high are the members' quantiles averaged over the ensemble.
    """
    preds = [predict_regression(model, member, x) for member in members]
    means = np.stack([p["mean"] for p in preds])
    variances = np.stack([p["var"] for p in preds])
    aleatoric = variances.mean(axis=0)
    epistemic = means.var(axis=0)
    return {
        "total": aleatoric + epistemic,
        "aleatoric": aleatoric,
        "epistemic": epistemic,
        "mean": means.mean(axis=0),
        "q_low": np.stack([p["q_low"] for p in preds]).mean(axis=0),
        "q_high": np.stack([p["q_high"] for p in preds]).mean(axis=0),
    }


def classification_uncertainty(members: list[Any], x: np.ndarray, classes: np.ndarray) -> dict[str, np.ndarray]:
    """Entropy decomposition over the members.

    Args:
        members: Fitted members from fit_bootstrap_ensemble.
        x: Evaluation features.
        classes: All classes of the dataset, sorted.

    Returns:
        Dict with "total" (entropy of the mean), "aleatoric" (mean entropy) and
        "epistemic" (mutual information), each of shape (n,).
    """
    probs = np.stack([predict_classification(member, x, classes) for member in members])
    total = _entropy(probs.mean(axis=0))
    aleatoric = _entropy(probs).mean(axis=0)
    return {"total": total, "aleatoric": aleatoric, "epistemic": total - aleatoric}
