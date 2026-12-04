"""The four datasets. Everyone loads the data only through these functions."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from sklearn.datasets import fetch_covtype, make_moons
from ucimlrepo import fetch_ucirepo

N_POOL_SYNTHETIC = 5000


@dataclass(frozen=True)
class Dataset:
    """In-distribution pool plus out-of-distribution points of one dataset.

    Attributes:
        name: Dataset name used in the result CSV.
        task: Either "regression" or "classification".
        x: In-distribution features, shape (n, d).
        y: In-distribution targets, shape (n,).
        x_ood: Out-of-distribution features, shape (m, d).
        gap_feature: Column index of the feature used for the gap test.
    """

    name: str
    task: str
    x: np.ndarray
    y: np.ndarray
    x_ood: np.ndarray
    gap_feature: int


def synthetic_regression(seed: int) -> Dataset:
    """y = sin(x) + small noise, x in [-4, 4]; OOD x in [5, 8] (as in Anna's TabPFN test)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-4.0, 4.0, size=(N_POOL_SYNTHETIC, 1))
    y = np.sin(x[:, 0]) + rng.normal(0.0, 0.05, size=N_POOL_SYNTHETIC)
    x_ood = rng.uniform(5.0, 8.0, size=(N_POOL_SYNTHETIC, 1))
    return Dataset("synthetic", "regression", x, y, x_ood, gap_feature=0)


@lru_cache(maxsize=1)
def _wine_frame():  # noqa: ANN202
    return fetch_ucirepo(id=186).data.original


def wine(seed: int) -> Dataset:  # noqa: ARG001
    """Wine quality (UCI 186): white wine is in-distribution, red wine is OOD."""
    frame = _wine_frame()
    features = frame.drop(columns=["quality", "color"])
    white = (frame["color"] == "white").to_numpy()
    x = features.to_numpy(dtype=float)
    y = frame["quality"].to_numpy(dtype=float)
    gap_feature = list(features.columns).index("alcohol")
    return Dataset("wine", "regression", x[white], y[white], x[~white], gap_feature)


def synthetic_classification(seed: int) -> Dataset:
    """Two moons (as in the earlier two-moons test); OOD points far to the right."""
    rng = np.random.default_rng(seed)
    x, y = make_moons(n_samples=N_POOL_SYNTHETIC, noise=0.1, random_state=seed)
    x_ood = np.column_stack(
        [rng.uniform(4.0, 6.0, N_POOL_SYNTHETIC), rng.uniform(-0.5, 1.0, N_POOL_SYNTHETIC)]
    )
    return Dataset("synthetic", "classification", x, y, x_ood, gap_feature=0)


@lru_cache(maxsize=1)
def _covtype_arrays() -> tuple[np.ndarray, np.ndarray]:
    data = fetch_covtype()
    return data.data, data.target


def covertype(seed: int) -> Dataset:  # noqa: ARG001
    """Covertype: classes 1-6 are in-distribution, class 7 is OOD; gap on Elevation (column 0)."""
    x, y = _covtype_arrays()
    is_ood = y == 7
    return Dataset("covertype", "classification", x[~is_ood], y[~is_ood], x[is_ood], gap_feature=0)


DATASETS = {
    "regression": {"synthetic": synthetic_regression, "wine": wine},
    "classification": {"synthetic": synthetic_classification, "covertype": covertype},
}
