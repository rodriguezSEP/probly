"""Tests for the TabICL integration."""

from __future__ import annotations

import numpy as np
import pytest

tabicl = pytest.importorskip("tabicl")

from probly.integrations import _TABICL_MODELS  # noqa: E402
from probly.integrations.tabicl import tabicl_quantile_moments  # noqa: E402
from probly.predictor import predict  # noqa: E402
from probly.representation.distribution import GaussianDistribution  # noqa: E402

_RAW_QUANTILES = np.array([[-1.0, 0.0, 1.0], [0.0, 2.0, 7.0]])


class _FakePredict:
    """Stand-in for TabICLRegressor.predict that records its calls, so no model weights are needed."""

    def __init__(self, raw_quantiles: np.ndarray) -> None:
        self.raw_quantiles = raw_quantiles
        self.calls: list[object] = []

    def __call__(
        self,
        x: np.ndarray,
        /,
        output_type: str | list[str] = "mean",
        alphas: list[float] | None = None,  # noqa: ARG002
    ) -> np.ndarray:
        self.calls.append(output_type)
        return self.raw_quantiles[: len(x)]


def test_quantile_moments_match_numpy() -> None:
    mean, var = tabicl_quantile_moments(_RAW_QUANTILES)
    np.testing.assert_allclose(mean, _RAW_QUANTILES.mean(axis=-1))
    np.testing.assert_allclose(var, _RAW_QUANTILES.var(axis=-1, ddof=1))


def test_regressor_returns_gaussian_from_single_call() -> None:
    model = tabicl.TabICLRegressor()
    fake = _FakePredict(_RAW_QUANTILES)
    model.predict = fake

    dist = predict(model, np.zeros((2, 1)))

    expected_mean, expected_var = tabicl_quantile_moments(_RAW_QUANTILES)
    assert fake.calls == ["raw_quantiles"]
    assert isinstance(dist, GaussianDistribution)
    np.testing.assert_allclose(dist.mean, expected_mean)
    np.testing.assert_allclose(dist.var, expected_var)


def test_zero_width_quantiles_give_positive_variance() -> None:
    model = tabicl.TabICLRegressor()
    model.predict = _FakePredict(np.zeros((3, 5)))

    dist = predict(model, np.zeros((3, 1)))

    assert np.all(dist.var > 0)


def test_registered_type_path_matches_tabicl_class() -> None:
    """The lazy dispatch string must match where TabICL defines the regressor class."""
    regressor = tabicl.TabICLRegressor
    real_path = f"{regressor.__module__}.{regressor.__qualname__}"
    assert real_path in _TABICL_MODELS


def _make_data(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3, 3, size=n)
    true_std = 0.07 * np.exp(-((x - 0.5) ** 2) / 0.9)
    y = rng.normal(loc=np.sin(x), scale=true_std)
    return x.reshape(-1, 1), y, true_std


@pytest.mark.integration
def test_real_regressor_tracks_true_noise() -> None:
    """Fits the real model (downloads weights on first use), so it is excluded from the default CI run."""
    n_train = 300
    features, y, true_std = _make_data(n_train + 300)
    model = tabicl.TabICLRegressor(n_estimators=1, random_state=0)
    model.fit(features[:n_train], y[:n_train])

    dist = predict(model, features[n_train:])
    y_test = y[n_train:]

    corr = np.corrcoef(dist.std, true_std[n_train:])[0, 1]
    coverage = np.mean((y_test >= dist.quantile(0.1)) & (y_test <= dist.quantile(0.9)))
    assert corr > 0.5
    assert 0.6 <= coverage <= 0.95


@pytest.mark.integration
def test_real_classifier_returns_probabilities() -> None:
    """Fits the real model (downloads weights on first use), so it is excluded from the default CI run."""
    from sklearn.datasets import load_breast_cancer  # noqa: PLC0415
    from sklearn.model_selection import train_test_split  # noqa: PLC0415

    features, y = load_breast_cancer(return_X_y=True)
    x_train, x_test, y_train, y_test = train_test_split(features, y, test_size=0.3, random_state=0)
    model = tabicl.TabICLClassifier(n_estimators=1, random_state=0)
    model.fit(x_train, y_train)

    probs = predict(model, x_test).probabilities

    assert probs.shape == (len(x_test), 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert np.mean(np.argmax(probs, axis=1) == y_test) > 0.8
