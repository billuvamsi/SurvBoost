"""
app.py — SurvBoost Flask web application.

Routes:
  GET  /          → Clinical UI (index.html)
  GET  /status    → Model readiness check (JSON)
  POST /predict   → Survival prediction + SHAP waterfall (JSON)

Usage:
  python app.py
"""

import io
import base64
import warnings
import threading
from pathlib import Path

import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from flask import Flask, request, jsonify
from flask_cors import CORS

warnings.filterwarnings("ignore")

# ── Local imports ────────────────────────────────────────────────────────────
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    BASE_DIR, MODEL_PATH, DATA_PATH, ALL_FEATURES,
    PREDICTION_HORIZON_MONTHS, SHAP_BACKGROUND_CLUSTERS, SHAP_NSAMPLES,
    RISK_LOW_THRESHOLD, RISK_INTERMEDIATE_THRESHOLD,
    FLASK_HOST, FLASK_PORT, FLASK_DEBUG,
)
from model import SurvBoost
import shap

# ── Global model state ────────────────────────────────────────────────────────
_model_ready  = False
_model_error  = None
_model        = None
_explainer    = None
_train_matrix = None
_base_val     = 0.50
_model_status = "loading"
_lock         = threading.Lock()


def _init_model() -> None:
    """Load pre-trained artifact and initialise SHAP explainer (background thread)."""
    global _model, _explainer, _train_matrix, _base_val
    global _model_ready, _model_error, _model_status

    try:
        print("[SurvBoost] Loading pre-trained model artifact...")
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {MODEL_PATH}.\n"
                "Run `python scripts/train_and_save.py` first, or download the "
                "artifact from GitHub Releases."
            )

        artifact = joblib.load(MODEL_PATH)

        if isinstance(artifact, dict):
            _model        = artifact["model"]
            _train_matrix = artifact.get("train_matrix")
            _base_val     = artifact.get("baseline_probability", 0.50)
        else:
            # Bare model object (legacy format)
            _model = artifact

        # Fallback: build feature matrix from CSV if not embedded in artifact
        if _train_matrix is None and DATA_PATH.exists():
            import pandas as pd
            print("[SurvBoost] Extracting feature matrix from dataset CSV...")
            df = pd.read_csv(DATA_PATH)
            _train_matrix = df[ALL_FEATURES].values.astype(np.float32)

        print("[SurvBoost] Initialising SHAP KernelExplainer...")

        def _predict_fn(X_arr: np.ndarray) -> np.ndarray:
            X_arr = np.atleast_2d(X_arr).astype(np.float32)
            surv_fns = _model.predict_survival_function(X_arr)
            return np.array([fn(float(PREDICTION_HORIZON_MONTHS)) for fn in surv_fns])

        bg        = shap.kmeans(_train_matrix, SHAP_BACKGROUND_CLUSTERS)
        _explainer = shap.KernelExplainer(_predict_fn, bg)
        _base_val  = float(_explainer.expected_value)

        with _lock:
            _model_ready  = True
            _model_status = "ready"

        print(f"[SurvBoost] Ready. Cohort baseline P(T>{PREDICTION_HORIZON_MONTHS}m) = {_base_val:.4f}")

    except Exception as exc:
        print(f"[SurvBoost ERROR] {exc}")
        with _lock:
            _model_error  = str(exc)
            _model_status = "error"


# Start background initialisation immediately
threading.Thread(target=_init_model, daemon=True).start()

# ── Flask application ─────────────────────────────────────────────────────────
app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)


@app.route("/")
def index():
    """Serve the clinical decision support UI."""
    with open(BASE_DIR / "templates" / "index.html", encoding="utf-8") as f:
        return f.read()


@app.route("/status")
def status():
    """Health-check endpoint polled by the frontend every 1.5 seconds."""
    return jsonify({
        "status": _model_status,
        "ready":  _model_ready,
        "error":  _model_error,
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    Run survival prediction and generate SHAP waterfall for one patient.

    Request body (JSON):
        {
          "Age": 58, "Race": 0, "Sex": 0, "Marital status": 0,
          "Grade": 2, "T stage": 2, "N stage": 1, "M stage": 0,
          "Radiation": 1, "Surgery": 1
        }

    Response (JSON):
        prob_24m        float  — P(survival > 24 months)
        prob_pct        str    — formatted percentage string
        risk_label      str    — "Low Risk" | "Intermediate Risk" | "High Risk"
        shap_values     list   — SHAP values for each feature
        feature_names   list   — feature name labels
        feature_values  list   — input values supplied by the user
        base_value      float  — cohort baseline probability
        waterfall_img   str    — base64-encoded PNG waterfall chart
    """
    if not _model_ready:
        return jsonify({"error": "Model not ready yet. Please wait a moment."}), 503

    try:
        data         = request.get_json(force=True)
        patient_vals = {
            feat: float(data.get(feat, data.get(feat.replace(" ", "_"), 0.0)))
            for feat in ALL_FEATURES
        }
        X = np.array([[patient_vals[f] for f in ALL_FEATURES]], dtype=np.float32)

        # 1. Survival probability at prediction horizon
        surv_fns = _model.predict_survival_function(X)
        prob      = float(surv_fns[0](float(PREDICTION_HORIZON_MONTHS)))

        # 2. SHAP values
        raw = _explainer.shap_values(X, nsamples=SHAP_NSAMPLES)
        shap_vals = np.array(raw[0] if isinstance(raw, list) else raw).flatten()

        # 3. Risk label
        if prob >= RISK_LOW_THRESHOLD:
            risk_label = "Low Risk"
        elif prob >= RISK_INTERMEDIATE_THRESHOLD:
            risk_label = "Intermediate Risk"
        else:
            risk_label = "High Risk"

        # 4. SHAP waterfall chart
        waterfall_b64 = _render_waterfall(
            shap_vals  = shap_vals,
            feat_vals  = [patient_vals[f] for f in ALL_FEATURES],
            base_prob  = _base_val,
            pred_prob  = prob,
        )

        return jsonify({
            "prob_24m":       round(prob, 4),
            "prob_pct":       f"{prob:.1%}",
            "risk_label":     risk_label,
            "shap_values":    shap_vals.tolist(),
            "feature_names":  ALL_FEATURES,
            "feature_values": [patient_vals[f] for f in ALL_FEATURES],
            "base_value":     round(_base_val, 4),
            "waterfall_img":  waterfall_b64,
        })

    except Exception as exc:
        print(f"[SurvBoost ERROR] Prediction failed: {exc}")
        return jsonify({"error": str(exc)}), 500


# ── SHAP waterfall renderer ────────────────────────────────────────────────────

def _render_waterfall(
    shap_vals: np.ndarray,
    feat_vals: list,
    base_prob: float,
    pred_prob: float,
) -> str:
    """Render a clean, medical-themed SHAP waterfall chart and return as base64 PNG."""
    order  = np.argsort(np.abs(shap_vals))
    sv     = shap_vals[order]
    names  = [ALL_FEATURES[i]  for i in order]
    values = [feat_vals[i]     for i in order]
    colors = ["#2E7D32" if v >= 0 else "#C62828" for v in sv]

    fig, ax = plt.subplots(figsize=(9.5, 6.2), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAFCFF")

    ax.barh(range(len(sv)), sv, color=colors, edgecolor="none", height=0.62, alpha=0.92)

    max_abs = max(abs(sv.min()), abs(sv.max()), 1e-6)
    offset  = max_abs * 0.035
    for i, val in enumerate(sv):
        lx  = val + offset if val >= 0 else val - offset
        ha  = "left" if val >= 0 else "right"
        col = "#1B5E20" if val >= 0 else "#B71C1C"
        ax.text(lx, i, f"{val:+.4f}", va="center", ha=ha,
                fontsize=9.5, fontweight="bold", color=col)

    y_labels = [
        f"{n} = {int(v) if float(v) == int(float(v)) else v}"
        for n, v in zip(names, values)
    ]
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels, fontsize=10.5, color="#1A2B3C", fontweight="600")
    ax.tick_params(colors="#4A6280", labelsize=9.5)
    ax.set_xlabel(
        f"SHAP Impact on P(Survival > {PREDICTION_HORIZON_MONTHS} months)",
        fontsize=10.5, color="#334E68", labelpad=8, fontweight="600",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.axvline(x=0, color="#64748B", linewidth=1.1, linestyle="--", alpha=0.8)
    ax.grid(axis="x", linestyle=":", alpha=0.45, color="#94A3B8")
    ax.legend(
        handles=[
            Patch(facecolor="#2E7D32", label=f"Increases {PREDICTION_HORIZON_MONTHS}-month survival"),
            Patch(facecolor="#C62828", label=f"Decreases {PREDICTION_HORIZON_MONTHS}-month survival"),
        ],
        loc="lower right", fontsize=9, framealpha=0.95,
        edgecolor="#CBD5E1", facecolor="#FFFFFF",
    )
    ax.set_title(
        f"Patient-Level SHAP Feature Contributions\n"
        f"Predicted P(T > {PREDICTION_HORIZON_MONTHS}m) = {pred_prob:.2%}   |   "
        f"Cohort Baseline = {base_prob:.2%}",
        fontsize=12, fontweight="bold", color="#0A2342", pad=12,
    )
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=140, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode()


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=FLASK_DEBUG, host=FLASK_HOST, port=FLASK_PORT, use_reloader=False)
