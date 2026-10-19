"""
scripts/train_and_save.py — Train SurvBoost and save the model artifact.

This script:
  1. Loads the dataset from DATA_PATH (config.py)
  2. Trains SurvBoost with the configured hyperparameters
  3. Saves a self-contained artifact dict to model_artifacts/

Usage:
  python scripts/train_and_save.py

The output file (fpboost_survival_model.joblib) should then be uploaded to
GitHub Releases for users who clone the repository.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sksurv.util import Surv

# ── Make sure the project root is on sys.path ──────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model import SurvBoost
from config import (
    DATA_PATH, MODEL_PATH, MODEL_ARTIFACTS_DIR,
    ALL_FEATURES, TARGET_EVENT, TARGET_TIME,
    MODEL_PARAMS, RANDOM_SEED, TEST_SPLIT_SIZE,
)

try:
    import torch
    torch.manual_seed(RANDOM_SEED)
except ImportError:
    pass

np.random.seed(RANDOM_SEED)


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}.\n"
            "The dataset is not included in this repository. "
            "Please contact the authors to request access."
        )
    print(f"[train] Loading dataset from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    X  = df[ALL_FEATURES].values.astype(np.float32)
    y  = Surv.from_arrays(
        event=df[TARGET_EVENT].astype(bool).to_numpy(),
        time =df[TARGET_TIME].astype(float).to_numpy(),
    )
    return X, y, df


def train(X_train, y_train):
    print(f"[train] Training SurvBoost (n_estimators={MODEL_PARAMS['n_estimators']})...")
    t0    = time.time()
    model = SurvBoost(**MODEL_PARAMS, random_state=RANDOM_SEED)
    model.fit(X_train, y_train)
    elapsed = time.time() - t0
    print(f"[train] Training complete in {elapsed:.1f}s")
    return model


def evaluate(model, X_test, y_test):
    """Print basic evaluation metrics to stdout."""
    try:
        from sksurv.metrics import concordance_index_censored, integrated_brier_score

        risk_scores = model.predict(X_test)
        events  = np.array([e for e, _ in y_test])
        times   = np.array([t for _, t in y_test])
        c_index = concordance_index_censored(events, times, risk_scores)[0]

        times_grid = np.linspace(times.min() + 1, times.max() - 1, 100)
        surv_fns   = model.predict_survival_function(X_test)
        surv_mat   = np.row_stack([fn(times_grid) for fn in surv_fns])
        ibs        = integrated_brier_score(y_test, y_test, surv_mat, times_grid)

        print(f"[eval]  C-Index = {c_index:.4f}")
        print(f"[eval]  IBS     = {ibs:.4f}")
        return {"c_index": c_index, "ibs": ibs}
    except Exception as exc:
        print(f"[eval]  Could not compute metrics: {exc}")
        return {}


def save_artifact(model, X_train, baseline_prob, metrics):
    MODEL_ARTIFACTS_DIR.mkdir(exist_ok=True)
    artifact = {
        "artifact_version":   "1.0",
        "model":              model,
        "train_matrix":       X_train,
        "feature_names":      ALL_FEATURES,
        "target_event":       TARGET_EVENT,
        "target_time":        TARGET_TIME,
        "model_params":       MODEL_PARAMS,
        "baseline_probability": baseline_prob,
        "metrics":            metrics,
        "training_rows":      len(X_train),
    }
    joblib.dump(artifact, MODEL_PATH)
    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"[save]  Artifact saved → {MODEL_PATH}  ({size_mb:.1f} MB)")
    print()
    print("=" * 60)
    print("  Next steps:")
    print("  1. Upload the .joblib file to GitHub Releases:")
    print("     Releases → Draft new release → attach artifact")
    print("  2. Users can then download it with:")
    print("     gh release download v1.0.0 --pattern '*.joblib' --dir model_artifacts/")
    print("=" * 60)


def main():
    X, y, df = load_data()

    # Stratified split
    event_col = df[TARGET_EVENT].astype(bool).to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SPLIT_SIZE,
        random_state=RANDOM_SEED, stratify=event_col,
    )
    print(f"[train] Train: {len(X_train)} | Test: {len(X_test)}")

    model = train(X_train, y_train)

    # Approximate baseline (mean cohort probability)
    surv_fns      = model.predict_survival_function(X_train)
    baseline_prob = float(np.mean([fn(24.0) for fn in surv_fns]))
    print(f"[train] Cohort baseline P(T>24m) = {baseline_prob:.4f}")

    metrics = evaluate(model, X_test, y_test)
    save_artifact(model, X_train, baseline_prob, metrics)


if __name__ == "__main__":
    main()
