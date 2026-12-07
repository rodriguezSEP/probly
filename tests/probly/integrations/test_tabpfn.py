"""Tests for the TabPFN integration."""

from __future__ import annotations

import numpy as np
import pytest

tabpfn = pytest.importorskip("tabpfn")
torch = pytest.importorskip("torch")

from tabpfn.constants import ModelVersion  # noqa: E402

from probly.integrations import _TABPFN_MODELS  # noqa: E402
from probly.predictor import predict, predict_raw  # noqa: E402
from probly.representation.distribution import GaussianDistribution  # noqa: E402


class _FakeCriterion:
    """Stand-in for TabPFN's bar distribution criterion."""

    def __init__(self, variance: np.ndarray) -> None:
        self._variance = variance

    def variance(self, logits: object) -> object:  # noqa: ARG002
        return self._variance


class _FakePredict:
    """Stand-in for TabPFNRegressor.predict that records its calls, so no model weights are needed."""

    def __init__(self, mean: np.ndarray, variance: np.ndarray) -> None:
        self.mean = mean
        self.var = variance
        self.calls: list[object] = []

    def __call__(self, x: np.ndarray, /, output_type: str = "mean") -> dict[str, object]:
        self.calls.append(output_type)
        n = len(x)
        return {
            "mean": self.mean[:n],
            "criterion": _FakeCriterion(self.var[:n]),
            "logits": np.zeros((n, 1)),
        }


_MEAN = np.array([0.0, 2.0, -1.0])
_VAR = np.array([0.5, 1.0, 4.0])


def test_regressor_returns_gaussian_from_single_call() -> None:
    model = tabpfn.TabPFNRegressor()
    fake = _FakePredict(_MEAN, _VAR)
    model.predict = fake

    dist = predict(model, np.zeros((3, 1)))

    assert fake.calls == ["full"]
    assert isinstance(dist, GaussianDistribution)
    np.testing.assert_allclose(dist.mean, _MEAN)
    np.testing.assert_allclose(dist.var, _VAR)


def test_torch_outputs_are_converted_to_numpy() -> None:
    model = tabpfn.TabPFNRegressor()
    model.predict = _FakePredict(torch.tensor(_MEAN), torch.tensor(_VAR))

    mean, var = predict_raw(model, np.zeros((3, 1)))

    assert isinstance(mean, np.ndarray)
    assert isinstance(var, np.ndarray)
    np.testing.assert_allclose(mean, _MEAN)
    np.testing.assert_allclose(var, _VAR)


def test_zero_variance_is_clipped_to_positive() -> None:
    model = tabpfn.TabPFNRegressor()
    model.predict = _FakePredict(np.zeros(3), np.zeros(3))

    _, var = predict_raw(model, np.zeros((3, 1)))

    assert np.all(var > 0)


def test_registered_type_path_matches_tabpfn_class() -> None:
    """The lazy dispatch string must match where TabPFN defines the regressor class."""
    regressor = tabpfn.TabPFNRegressor
    real_path = f"{regressor.__module__}.{regressor.__qualname__}"
    assert real_path in _TABPFN_MODELS


@pytest.mark.integration
def test_real_regressor_variance_scales_with_target() -> None:
    """Fits the real model (downloads weights on first use), so it is excluded from the default CI run.

    Guards against returning the variance in TabPFN's normalized target space instead of the original scale.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 3))
    y = x[:, 0] + 0.1 * rng.normal(size=40)

    def fit_predict(target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        model = tabpfn.TabPFNRegressor.create_default_for_version(
            ModelVersion.V3, n_estimators=1, device="cpu", random_state=0
        )
        model.fit(x, target)
        return predict_raw(model, x[:5])

    mean_1, var_1 = fit_predict(y)
    mean_10, var_10 = fit_predict(10 * y)

    np.testing.assert_allclose(mean_10, 10 * mean_1, rtol=1e-2)
    np.testing.assert_allclose(var_10, 100 * var_1, rtol=1e-2)


@pytest.mark.integration
def test_real_classifier_returns_probabilities() -> None:
    """Fits the real model (downloads weights on first use), so it is excluded from the default CI run."""
    from sklearn.datasets import load_breast_cancer  # noqa: PLC0415
    from sklearn.model_selection import train_test_split  # noqa: PLC0415

    features, y = load_breast_cancer(return_X_y=True)
    x_train, x_test, y_train, y_test = train_test_split(features, y, test_size=0.3, random_state=0)
    model = tabpfn.TabPFNClassifier.create_default_for_version(
        ModelVersion.V3, n_estimators=1, device="cpu", random_state=0
    )
    model.fit(x_train, y_train)

    probs = predict(model, x_test).probabilities

    assert probs.shape == (len(x_test), 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert np.mean(np.argmax(probs, axis=1) == y_test) > 0.8
