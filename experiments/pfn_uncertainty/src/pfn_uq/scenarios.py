"""The four tests. Training and evaluation rows never overlap."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from pfn_uq.config import CONFIG
from pfn_uq.data import Dataset


@dataclass(frozen=True)
class Split:
    """One train/evaluation split of a test.

    Attributes:
        test: Name of the test: "noise", "gap", "ood" or "data_size".
        level: Noise level or training size; NaN for tests without levels.
        x_train: Training features.
        y_train: Training targets.
        x_eval: Evaluation features.
        y_eval: Evaluation targets as float; NaN for OOD rows.
        is_positive: True where the uncertainty should be higher (noisy, gap, OOD).
    """

    test: str
    level: float
    x_train: np.ndarray
    y_train: np.ndarray
    x_eval: np.ndarray
    y_eval: np.ndarray
    is_positive: np.ndarray


def _take(rng: np.random.Generator, rows: np.ndarray, n: int) -> np.ndarray:
    if len(rows) < n:
        msg = f"need {n} rows, only {len(rows)} available"
        raise ValueError(msg)
    return rng.choice(rows, size=n, replace=False)


def _add_noise(ds: Dataset, y: np.ndarray, mask: np.ndarray, level: float, seed: int) -> np.ndarray:
    """Add Gaussian noise (regression) or flip labels (classification) where mask is True."""
    rng = np.random.default_rng([seed, 1])
    y = y.copy()
    if ds.task == "regression":
        eps = rng.standard_normal(len(y)) * level * np.std(ds.y)
        y[mask] += eps[mask]
        return y
    classes = np.unique(ds.y)
    flip = mask & (rng.random(len(y)) < level)
    shift = rng.integers(1, len(classes), size=len(y))
    position = np.searchsorted(classes, y)
    y[flip] = classes[(position + shift)[flip] % len(classes)]
    return y


def noise_splits(ds: Dataset, seed: int) -> Iterator[Split]:
    """Noise only in the half with a high value of the gap feature, for every noise level."""
    n_train, n_test = CONFIG["n_train"], CONFIG["n_test"]
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(ds.y), size=n_train + n_test, replace=False)
    x, y = ds.x[rows], ds.y[rows]
    noisy = x[:, ds.gap_feature] > np.median(ds.x[:, ds.gap_feature])
    levels = CONFIG["noise_levels_reg"] if ds.task == "regression" else CONFIG["noise_levels_clf"]
    for level in levels:
        y_level = _add_noise(ds, y, noisy, level, seed)
        yield Split(
            "noise",
            float(level),
            x[:n_train],
            y_level[:n_train],
            x[n_train:],
            y_level[n_train:].astype(float),
            noisy[n_train:],
        )


def gap_split(ds: Dataset, seed: int) -> Split:
    """Train without the 40-60 % quantile band of the gap feature; evaluate half inside, half outside."""
    n_train, n_test = CONFIG["n_train"], CONFIG["n_test"]
    rng = np.random.default_rng(seed)
    feature = ds.x[:, ds.gap_feature]
    low, high = np.quantile(feature, CONFIG["gap_quantiles"])
    in_gap = (feature >= low) & (feature <= high)
    outside = np.flatnonzero(~in_gap)
    train = _take(rng, outside, n_train)
    normal = _take(rng, np.setdiff1d(outside, train), n_test // 2)
    gap = _take(rng, np.flatnonzero(in_gap), n_test - n_test // 2)
    evaluation = np.concatenate([normal, gap])
    return Split(
        "gap",
        float("nan"),
        ds.x[train],
        ds.y[train],
        ds.x[evaluation],
        ds.y[evaluation].astype(float),
        in_gap[evaluation],
    )


def ood_split(ds: Dataset, seed: int) -> Split:
    """Train on in-distribution rows; evaluate on unseen in-distribution rows plus OOD rows."""
    n_train, n_test, n_ood = CONFIG["n_train"], CONFIG["n_test"], CONFIG["n_ood"]
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(ds.y), size=n_train + n_test, replace=False)
    ood = _take(rng, np.arange(len(ds.x_ood)), n_ood)
    train, test = rows[:n_train], rows[n_train:]
    return Split(
        "ood",
        float("nan"),
        ds.x[train],
        ds.y[train],
        np.concatenate([ds.x[test], ds.x_ood[ood]]),
        np.concatenate([ds.y[test].astype(float), np.full(n_ood, np.nan)]),
        np.concatenate([np.zeros(n_test, dtype=bool), np.ones(n_ood, dtype=bool)]),
    )


def data_size_splits(ds: Dataset, seed: int) -> Iterator[Split]:
    """Growing training sets (nested), always evaluated on the same test rows."""
    n_test = CONFIG["n_test"]
    sizes = CONFIG["train_sizes"]
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(ds.y), size=max(sizes) + n_test, replace=False)
    test = rows[max(sizes) :]
    for size in sizes:
        train = rows[:size]
        yield Split(
            "data_size",
            float(size),
            ds.x[train],
            ds.y[train],
            ds.x[test],
            ds.y[test].astype(float),
            np.zeros(n_test, dtype=bool),
        )


def all_splits(ds: Dataset, seed: int) -> Iterator[Split]:
    """All splits of the four tests for one dataset and seed."""
    yield from noise_splits(ds, seed)
    yield gap_split(ds, seed)
    yield ood_split(ds, seed)
    yield from data_size_splits(ds, seed)
