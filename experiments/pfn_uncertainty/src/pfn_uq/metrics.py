"""Shared metrics: AUROC, coverage, mean uncertainty and correlation."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def auroc(scores: np.ndarray, is_positive: np.ndarray) -> float:
    """How well an uncertainty separates the rows that should be uncertain from the rest.

    Args:
        scores: Uncertainty per row (higher = more uncertain).
        is_positive: True for rows that should be more uncertain (noisy, gap, OOD).

    Returns:
        AUROC in [0, 1]; 0.5 means no separation. NaN if only one group is present.
    """
    if is_positive.all() or not is_positive.any():
        return float("nan")
    return float(roc_auc_score(is_positive, scores))


def coverage(y: np.ndarray, q_low: np.ndarray, q_high: np.ndarray) -> float:
    """Share of rows whose true value lies between the low and high quantile.

    Rows without a target (NaN, e.g. OOD) are skipped. With the 10 % and 90 % quantiles
    a well-calibrated model reaches about 0.8.

    Args:
        y: True targets.
        q_low: Lower quantile per row.
        q_high: Upper quantile per row.

    Returns:
        Coverage in [0, 1].
    """
    known = np.isfinite(y)
    inside = (y[known] >= q_low[known]) & (y[known] <= q_high[known])
    return float(inside.mean())


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation between two uncertainties (e.g. epistemic and aleatoric).

    Close to 1 means both rise and fall together, so the ensemble does not separate them.

    Args:
        a: First uncertainty per row.
        b: Second uncertainty per row.

    Returns:
        Correlation in [-1, 1].
    """
    return float(spearmanr(a, b).statistic)
