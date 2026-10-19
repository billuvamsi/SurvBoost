"""
config.py — Centralised configuration for SurvBoost.

All constants used across app.py and scripts live here.
Change values in this file only; no need to edit other modules.
"""

from pathlib import Path

# ── Directory layout ─────────────────────────────────────────────────────────
BASE_DIR           = Path(__file__).resolve().parent
TEMPLATES_DIR      = BASE_DIR / "templates"
STATIC_DIR         = BASE_DIR / "static"
MODEL_ARTIFACTS_DIR = BASE_DIR / "model_artifacts"

# ── Data ─────────────────────────────────────────────────────────────────────
DATA_PATH    = BASE_DIR / "Dataset_with_encodings.csv"
TARGET_EVENT = "Vital status"       # Boolean event column (1 = deceased)
TARGET_TIME  = "Survival months"    # Time-to-event column

# ── Model artifact ────────────────────────────────────────────────────────────
MODEL_PATH = MODEL_ARTIFACTS_DIR / "fpboost_survival_model.joblib"

# ── Clinical features (order must match training) ─────────────────────────────
ALL_FEATURES = [
    "Age",
    "Race",
    "Sex",
    "Marital status",
    "Grade",
    "T stage",
    "N stage",
    "M stage",
    "Radiation",
    "Surgery",
]

# ── Feature encoding reference ────────────────────────────────────────────────
FEATURE_ENCODINGS = {
    "Age":           "Continuous (years)",
    "Race":          "0=White, 1=Black, 2=Others",
    "Sex":           "0=Male, 1=Female",
    "Marital status":"0=Married, 1=Single, 2=Divorced, 3=Widowed, 4=Separated",
    "Grade":         "1=Well diff., 2=Moderate, 3=Poorly, 4=Undiff.",
    "T stage":       "1=T1(≤2cm), 2=T2(2-4cm), 3=T3(>4cm), 4=T4a, 5=T4b",
    "N stage":       "0=N0, 1=N1, 2=N2a, 3=N2b, 4=N2c, 5=N3",
    "M stage":       "0=M0 (none), 1=M1 (distant)",
    "Radiation":     "0=No, 1=Yes",
    "Surgery":       "0=No, 1=Yes",
}

# ── Prediction horizon ────────────────────────────────────────────────────────
PREDICTION_HORIZON_MONTHS = 24   # Two-year survival

# ── SurvBoost model hyperparameters ──────────────────────────────────────────
MODEL_PARAMS = {
    "weibull_heads":     5,
    "loglogistic_heads": 1,
    "lognormal_heads":   1,
    "gengamma_heads":    5,
    "n_estimators":      250,
    "learning_rate":     0.1,
    "max_depth":         5,
    "alpha":             0.0,
    "l1_ratio":          0.5,
    "uniform_heads":     False,
    "heads_activation":  "relu",
}

RANDOM_SEED     = 42
TEST_SPLIT_SIZE = 0.20

# ── SHAP explainer settings ───────────────────────────────────────────────────
SHAP_BACKGROUND_CLUSTERS = 10    # k-means clusters for fast background
SHAP_NSAMPLES            = 100   # Kernel SHAP samples (~3 sec per patient)

# ── Risk stratification thresholds ───────────────────────────────────────────
RISK_LOW_THRESHOLD      = 0.60   # >= 60%  → Low Risk
RISK_INTERMEDIATE_THRESHOLD = 0.35  # 35-59% → Intermediate Risk
# < 35% → High Risk

# ── Server ────────────────────────────────────────────────────────────────────
FLASK_HOST  = "0.0.0.0"
FLASK_PORT  = 5000
FLASK_DEBUG = False
