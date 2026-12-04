"""Checks for the shared splits: sizes, no leakage, reproducibility."""

from __future__ import annotations

import numpy as np
import pytest

from pfn_uq.config import CONFIG
from pfn_uq.data import synthetic_classification, synthetic_regression
from pfn_uq.scenarios import all_splits

SYNTHETIC = [synthetic_regression, synthetic_classification]


def _rows(x: np.ndarray) -> set[bytes]:
    return {row.tobytes() for row in x}


@pytest.mark.parametrize("make", SYNTHETIC)
def test_no_eval_row_in_training(make) -> None:  # noqa: ANN001
    for split in all_splits(make(0), 0):
        assert not _rows(split.x_train) & _rows(split.x_eval), split.test


@pytest.mark.parametrize("make", SYNTHETIC)
def test_sizes(make) -> None:  # noqa: ANN001
    for split in all_splits(make(0), 0):
        assert len(split.x_train) == len(split.y_train)
        assert len(split.x_eval) == len(split.y_eval) == len(split.is_positive)
        if split.test != "data_size":
            assert len(split.x_train) == CONFIG["n_train"]


@pytest.mark.parametrize("make", SYNTHETIC)
def test_same_seed_same_splits(make) -> None:  # noqa: ANN001
    first = list(all_splits(make(0), 0))
    second = list(all_splits(make(0), 0))
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a.x_train, b.x_train)
        np.testing.assert_array_equal(a.y_train, b.y_train)


def test_gap_rows_lie_in_the_gap() -> None:
    ds = synthetic_regression(0)
    split = next(s for s in all_splits(ds, 0) if s.test == "gap")
    low, high = np.quantile(ds.x[:, 0], CONFIG["gap_quantiles"])
    train_feature = split.x_train[:, 0]
    assert not np.any((train_feature >= low) & (train_feature <= high))


def test_label_flips_only_in_noisy_half() -> None:
    ds = synthetic_classification(0)
    splits = [s for s in all_splits(ds, 0) if s.test == "noise"]
    clean, strongest = splits[0], splits[-1]
    changed = clean.y_train != strongest.y_train
    noisy_half = clean.x_train[:, ds.gap_feature] > np.median(ds.x[:, ds.gap_feature])
    assert changed.any()
    assert not np.any(changed & ~noisy_half)
