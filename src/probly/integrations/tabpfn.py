"""TabPFN-specific predictor dispatch.

TabPFN's regression head predicts a bar distribution (a histogram over a fixed grid of bins) for every
test point. Mean and variance of this full distribution are available from the criterion and the logits
of ``predict(..., output_type="full")``.

probly represents regression outputs as Gaussian distributions. For the variance-based decomposition
(``SecondOrderVarianceDecomposition``) the Gaussian only serves as a container for the first two moments,
so no further approximation is added there. Measures that depend on the shape of the distribution
(quantiles, entropy) do see the Gaussian approximation, which discards skewness, heavy tails and
multimodality of TabPFN's predictive distribution.

Classification needs no extra code: ``TabPFNClassifier`` exposes ``predict_proba`` and is picked up as a
categorical distribution predictor automatically.
"""

from __future__ import annotations

import numpy as np
from tabpfn import TabPFNRegressor

from probly.predictor import GaussianDistributionPredictor, predict_raw

GaussianDistributionPredictor.register(TabPFNRegressor)


def _to_numpy(array: object) -> np.ndarray:
    """Convert a torch tensor or array-like to a float numpy array."""
    detach = getattr(array, "detach", None)
    if detach is not None:
        array = detach().cpu().numpy()
    return np.asarray(array, dtype=float)


@predict_raw.register(TabPFNRegressor)
def tabpfn_regressor_predict_raw(predictor: TabPFNRegressor, x: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    """Return mean and variance of a fitted TabPFN regressor.

    Mean and variance come from a single ``output_type="full"`` forward pass, so they always belong to
    the same prediction. The variance is the variance of the full bar distribution, not only of the
    point prediction.

    Args:
        predictor: A fitted TabPFN regressor.
        x: Test inputs of shape ``(n_samples, n_features)``.

    Returns:
        A tuple ``(mean, var)`` of arrays of shape ``(n_samples,)`` in the original target scale. The
        variance is clipped to the smallest positive float, because probly requires strictly positive
        variances.
    """
    out = predictor.predict(x, output_type="full")
    mean = _to_numpy(out["mean"])
    var = _to_numpy(out["criterion"].variance(out["logits"]))
    return mean, np.maximum(var, np.finfo(float).tiny)
