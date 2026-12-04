"""TabICL-specific predictor dispatch.

TabICL's regression head predicts a fixed grid of raw quantiles for every test point (999 levels by
default). TabICL derives all of its public statistics from these quantiles; its own ``"mean"`` and
``"variance"`` are the mean and variance of the raw quantile values.

probly represents regression outputs as Gaussian distributions. For the variance-based decomposition
(``SecondOrderVarianceDecomposition``) the Gaussian only serves as a container for the first two moments,
so no further approximation is added there. Measures that depend on the shape of the distribution
(quantiles, entropy) do see the Gaussian approximation, which discards skewness, heavy tails and
multimodality of TabICL's predictive distribution.

Classification needs no extra code: ``TabICLClassifier`` exposes ``predict_proba`` and is picked up as a
categorical distribution predictor automatically.
"""

from __future__ import annotations

from typing import cast

import numpy as np
from tabicl import TabICLRegressor

from probly.predictor import GaussianDistributionPredictor, predict_raw

GaussianDistributionPredictor.register(TabICLRegressor)


def tabicl_quantile_moments(raw_quantiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean and variance from TabICL's raw quantile predictions.

    This mirrors how TabICL computes its own ``"mean"`` and ``"variance"`` statistics (``predict_stats``
    in ``tabicl/_model/tabicl.py``): mean and unbiased variance of the predicted quantile values. Tail
    mass outside the outermost quantile levels is not modeled.

    Args:
        raw_quantiles: Raw quantile predictions in the original target scale, of shape
            ``(n_samples, n_quantiles)``.

    Returns:
        A tuple ``(mean, var)`` of arrays of shape ``(n_samples,)`` in the original target scale. The
        variance is clipped to the smallest positive float, because probly requires strictly positive
        variances.
    """
    quantiles = np.asarray(raw_quantiles, dtype=float)
    mean = quantiles.mean(axis=-1)
    var = quantiles.var(axis=-1, ddof=1)
    return mean, np.maximum(var, np.finfo(float).tiny)


@predict_raw.register(TabICLRegressor)
def tabicl_regressor_predict_raw(predictor: TabICLRegressor, x: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    """Return mean and variance of a fitted TabICL regressor.

    The raw quantiles are requested in a single forward pass, so mean and variance always come from the
    same prediction. ``output_type="variance"`` is not used: in TabICL 2.2.0 it is mapped back to the
    original scale like a mean (shifted and scaled linearly), which is wrong for a variance. Quantile
    values are mapped back correctly.

    Args:
        predictor: A fitted TabICL regressor.
        x: Test inputs of shape ``(n_samples, n_features)``.

    Returns:
        A tuple ``(mean, var)`` of arrays of shape ``(n_samples,)`` in the original target scale. The
        variance approximates the spread of TabICL's predictive distribution; see
        :func:`tabicl_quantile_moments`.
    """
    # A single output_type returns an array; a dict is only returned for a list of output types.
    raw_quantiles = cast("np.ndarray", predictor.predict(x, output_type="raw_quantiles"))
    return tabicl_quantile_moments(raw_quantiles)
