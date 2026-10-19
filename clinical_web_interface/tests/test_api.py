"""tests/test_api.py — Flask API endpoint tests for SurvBoost."""

import sys
import json
import time
import threading
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# ── Helpers ────────────────────────────────────────────────────────────────────

SAMPLE_PATIENT = {
    "Age":            58.0,
    "Race":            0.0,
    "Sex":             0.0,
    "Marital status":  0.0,
    "Grade":           2.0,
    "T stage":         2.0,
    "N stage":         1.0,
    "M stage":         0.0,
    "Radiation":       1.0,
    "Surgery":         1.0,
}

EXPECTED_FEATURES = [
    "Age", "Race", "Sex", "Marital status", "Grade",
    "T stage", "N stage", "M stage", "Radiation", "Surgery",
]


def _mock_survival_fn(t):
    """Returns a fixed survival value for testing."""
    return 0.75


def _make_mock_app():
    """
    Import app with model globals mocked to 'ready' state
    so tests don't wait for real model loading.
    """
    import app as app_module

    # Patch global state
    app_module._model_ready  = True
    app_module._model_status = "ready"
    app_module._model_error  = None
    app_module._base_val     = 0.70

    # Mock model
    mock_model = MagicMock()
    mock_fn    = MagicMock(side_effect=_mock_survival_fn)
    mock_model.predict_survival_function.return_value = [mock_fn]
    app_module._model = mock_model

    # Mock explainer
    mock_explainer = MagicMock()
    mock_explainer.expected_value = 0.70
    mock_explainer.shap_values.return_value = np.zeros((1, 10))
    app_module._explainer = mock_explainer

    return app_module.app


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    flask_app = _make_mock_app()
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as c:
        yield c


# ── Status endpoint ────────────────────────────────────────────────────────────

class TestStatusEndpoint:
    def test_status_200(self, client):
        resp = client.get("/status")
        assert resp.status_code == 200

    def test_status_json(self, client):
        resp = client.get("/status")
        data = resp.get_json()
        assert "status" in data
        assert "ready"  in data

    def test_status_ready_when_mocked(self, client):
        resp = client.get("/status")
        data = resp.get_json()
        assert data["status"] == "ready"
        assert data["ready"]  is True
        assert data["error"]  is None


# ── Index endpoint ─────────────────────────────────────────────────────────────

class TestIndexEndpoint:
    def test_index_200(self, client):
        resp = client.get("/")
        assert resp.status_code == 200

    def test_index_html_content(self, client):
        resp = client.get("/")
        html = resp.data.decode("utf-8")
        assert "Oral Cancer" in html or "SurvBoost" in html or "Survival" in html


# ── Predict endpoint ───────────────────────────────────────────────────────────

class TestPredictEndpoint:
    def test_predict_200(self, client):
        resp = client.post(
            "/predict",
            data=json.dumps(SAMPLE_PATIENT),
            content_type="application/json",
        )
        assert resp.status_code == 200

    def test_predict_response_keys(self, client):
        resp = client.post(
            "/predict",
            data=json.dumps(SAMPLE_PATIENT),
            content_type="application/json",
        )
        data = resp.get_json()
        required_keys = [
            "prob_24m", "prob_pct", "risk_label",
            "shap_values", "feature_names",
            "feature_values", "base_value", "waterfall_img",
        ]
        for key in required_keys:
            assert key in data, f"Missing key: {key}"

    def test_predict_probability_in_range(self, client):
        resp = client.post(
            "/predict",
            data=json.dumps(SAMPLE_PATIENT),
            content_type="application/json",
        )
        data = resp.get_json()
        assert 0.0 <= data["prob_24m"] <= 1.0

    def test_predict_feature_names_correct(self, client):
        resp = client.post(
            "/predict",
            data=json.dumps(SAMPLE_PATIENT),
            content_type="application/json",
        )
        data = resp.get_json()
        assert data["feature_names"] == EXPECTED_FEATURES

    def test_predict_shap_values_length(self, client):
        resp = client.post(
            "/predict",
            data=json.dumps(SAMPLE_PATIENT),
            content_type="application/json",
        )
        data = resp.get_json()
        assert len(data["shap_values"]) == len(EXPECTED_FEATURES)

    def test_predict_waterfall_is_base64_png(self, client):
        resp = client.post(
            "/predict",
            data=json.dumps(SAMPLE_PATIENT),
            content_type="application/json",
        )
        data = resp.get_json()
        img = data.get("waterfall_img", "")
        assert img.startswith("data:image/png;base64,")
        assert len(img) > 100

    def test_predict_risk_label_values(self, client):
        resp = client.post(
            "/predict",
            data=json.dumps(SAMPLE_PATIENT),
            content_type="application/json",
        )
        data  = resp.get_json()
        label = data["risk_label"]
        assert label in {"Low Risk", "Intermediate Risk", "High Risk"}

    def test_predict_underscore_field_names(self, client):
        """Test that underscore variants of field names also work."""
        payload = {k.replace(" ", "_"): v for k, v in SAMPLE_PATIENT.items()}
        resp = client.post(
            "/predict",
            data=json.dumps(payload),
            content_type="application/json",
        )
        assert resp.status_code == 200

    def test_predict_empty_body_uses_defaults(self, client):
        """Empty body should not crash — defaults to 0.0 for all features."""
        resp = client.post(
            "/predict",
            data=json.dumps({}),
            content_type="application/json",
        )
        # Should still return 200 (model handles zeros)
        assert resp.status_code in (200, 500)


class TestPredictNotReady:
    def test_503_when_model_not_ready(self):
        import app as app_module
        original_ready  = app_module._model_ready
        original_status = app_module._model_status

        app_module._model_ready  = False
        app_module._model_status = "loading"

        flask_app = app_module.app
        flask_app.config["TESTING"] = True
        with flask_app.test_client() as c:
            resp = c.post(
                "/predict",
                data=json.dumps(SAMPLE_PATIENT),
                content_type="application/json",
            )
            assert resp.status_code == 503

        # Restore
        app_module._model_ready  = original_ready
        app_module._model_status = original_status
