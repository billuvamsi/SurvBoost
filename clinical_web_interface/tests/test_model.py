"""tests/test_model.py — Unit tests for the SurvBoost model."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model import SurvBoost
from sksurv.util import Surv


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def tiny_dataset():
    """Generate a tiny synthetic survival dataset for fast testing."""
    rng = np.random.RandomState(0)
    n   = 60
    X   = rng.rand(n, 5).astype(np.float32)
    events = rng.randint(0, 2, n).astype(bool)
    times  = rng.exponential(scale=20, size=n).astype(float) + 1.0
    y = Surv.from_arrays(event=events, time=times)
    return X, y


@pytest.fixture(scope="module")
def fitted_model(tiny_dataset):
    X, y = tiny_dataset
    model = SurvBoost(
        weibull_heads=1, loglogistic_heads=0,
        lognormal_heads=0, gengamma_heads=0,
        n_estimators=5, max_depth=1, random_state=0,
    )
    model.fit(X, y)
    return model, X


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestSurvBoostInit:
    def test_default_params(self):
        m = SurvBoost()
        assert m.weibull_heads == 2
        assert m.n_estimators  == 100

    def test_zero_heads_defaults_to_weibull(self):
        m = SurvBoost(weibull_heads=0, loglogistic_heads=0,
                      lognormal_heads=0, gengamma_heads=0)
        # Constructor should default to at least 1 head
        assert m.heads >= 1

    def test_head_counts(self):
        m = SurvBoost(weibull_heads=2, loglogistic_heads=1,
                      lognormal_heads=1, gengamma_heads=2)
        assert m.heads == 6

    def test_get_head_info(self):
        m = SurvBoost(weibull_heads=3, gengamma_heads=2)
        info = m.get_head_info()
        assert info["weibull"]   == 3
        assert info["gengamma"]  == 2
        assert info["total"]     == 5


class TestSurvBoostFit:
    def test_fit_returns_self(self, tiny_dataset):
        X, y = tiny_dataset
        m = SurvBoost(n_estimators=3, random_state=42,
                      weibull_heads=1, loglogistic_heads=0,
                      lognormal_heads=0, gengamma_heads=0)
        result = m.fit(X, y)
        assert result is m

    def test_fit_sets_max_time(self, fitted_model):
        model, _ = fitted_model
        assert hasattr(model, "max_time_")
        assert model.max_time_ > 0

    def test_fit_sets_unique_times(self, fitted_model):
        model, _ = fitted_model
        assert hasattr(model, "unique_times_")
        assert len(model.unique_times_) > 0


class TestSurvBoostPredict:
    def test_predict_shape(self, fitted_model):
        model, X = fitted_model
        preds = model.predict(X[:5])
        assert preds.shape == (5,)

    def test_predict_returns_numeric(self, fitted_model):
        model, X = fitted_model
        preds = model.predict(X[:3])
        assert np.all(np.isfinite(preds))

    def test_survival_function_shape(self, fitted_model):
        model, X = fitted_model
        fns = model.predict_survival_function(X[:3])
        assert len(fns) == 3

    def test_survival_function_values_in_range(self, fitted_model):
        model, X = fitted_model
        fns = model.predict_survival_function(X[:5])
        for fn in fns:
            # Evaluate at a specific time point
            val = fn(10.0)
            assert 0.0 <= val <= 1.0, f"Survival probability {val} out of [0, 1]"

    def test_survival_function_at_zero(self, fitted_model):
        """S(t) at very small t should be close to 1."""
        model, X = fitted_model
        fns = model.predict_survival_function(X[:3])
        for fn in fns:
            val = fn(0.01)
            assert val > 0.5, f"S(0.01) = {val} unexpectedly low"

    def test_cumulative_hazard_non_negative(self, fitted_model):
        model, X = fitted_model
        fns = model.predict_cumulative_hazard_function(X[:5])
        for fn in fns:
            val = fn(10.0)
            assert val >= 0.0

    def test_single_patient_prediction(self, fitted_model):
        model, X = fitted_model
        X_single = X[[0]]
        fn  = model.predict_survival_function(X_single)[0]
        p24 = fn(24.0)
        assert isinstance(float(p24), float)
        assert 0.0 <= p24 <= 1.0


class TestSurvBoostReproducibility:
    def test_same_seed_same_predictions(self, tiny_dataset):
        X, y = tiny_dataset
        params = dict(n_estimators=5, weibull_heads=1,
                      loglogistic_heads=0, lognormal_heads=0,
                      gengamma_heads=0, random_state=7)
        m1 = SurvBoost(**params).fit(X, y)
        m2 = SurvBoost(**params).fit(X, y)
        p1 = m1.predict(X[:10])
        p2 = m2.predict(X[:10])
        np.testing.assert_array_almost_equal(p1, p2, decimal=5)
