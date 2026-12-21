"""Post-hoc 24-month recalibration of SurvBoost, fitted on TRAINING data only.

Method (leakage-free):
  1. 5-fold stratified CV on the training split: fit SurvBoost on 4 folds, predict S(24) on the 5th
     -> out-of-fold predictions for all 8,400 training patients.
  2. Fit a two-parameter recalibration on the complementary log-log scale,
        log(-log S'(24)) = a + b * log(-log S(24)),
     by maximising an inverse-probability-of-censoring-weighted (IPCW) Bernoulli likelihood of
     "died by 24 months" on the out-of-fold predictions.
  3. Apply the same transform to the whole curve, H'(t) = exp(a) * H(t)^b, so the recalibrated
     model is still a valid survival model at every time (and, for b > 0, keeps the risk ordering).
  4. Refit SurvBoost on the full training split, apply (a, b), and evaluate ONCE on the held-out test
     set together with all baselines, with 1,000-sample paired bootstrap CIs and tests.

Usage:
  python recalibrate.py --data Dataset_with_encodings.csv --out results_recalibration [--n-boot 1000]
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold, train_test_split
from sksurv.nonparametric import kaplan_meier_estimator

import survboost_revision_experiments as E

REF = "SurvBoost (ReLU, paper)"
RECAL = "SurvBoost + recalibration"


class RecalibratedW(E.Wrapped):
    def __init__(self, base, a, b, name=RECAL):
        self.base, self.a, self.b, self.name = base, a, b, name

    def fit(self, X, y):  # already fitted
        return self

    def surv(self, X, times):
        S = np.clip(self.base.surv(X, times), 1e-12, 1.0)
        H = -np.log(S)
        return np.exp(-np.exp(self.a) * np.power(H, self.b))


def ipcw_targets(y, horizon=E.HORIZON):
    """Died-by-horizon label and IPCW weight (censored-before-horizon patients get weight 0)."""
    t, e = y["time"].astype(float), y["event"].astype(bool)
    ct, cs = kaplan_meier_estimator(~e, t)  # censoring survival G(t)

    def G(u):
        i = np.searchsorted(ct, u, side="left") - 1  # G(u-)
        return np.where(i >= 0, cs[np.clip(i, 0, None)], 1.0)

    died = e & (t <= horizon)
    alive = t > horizon
    w = np.zeros(len(t))
    w[died] = 1.0 / np.maximum(G(t[died]), 1e-3)
    w[alive] = 1.0 / max(float(G(np.array([horizon]))[0]), 1e-3)
    return died.astype(float), w


def fit_recalibration(s24, y):
    lab, w = ipcw_targets(y)
    m = w > 0
    x = np.log(-np.log(np.clip(s24[m], 1e-12, 1 - 1e-12)))
    lab, w = lab[m], w[m]

    def nll(p):
        a, b = p
        s = np.exp(-np.exp(a + b * x))            # recalibrated S(24)
        s = np.clip(s, 1e-12, 1 - 1e-12)
        return -np.sum(w * (lab * np.log(1 - s) + (1 - lab) * np.log(s))) / w.sum()

    res = minimize(nll, x0=[0.0, 1.0], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-9, maxiter=2000))
    a, b = res.x
    return float(a), float(b), float(res.fun), float(nll([0.0, 1.0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--baselines", default="all", help="'all' or 'none' (SurvBoost only)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.data).dropna(subset=E.FEATURES + [E.EVENT, E.TIME]).reset_index(drop=True)
    X_df, y_df = df[E.FEATURES], df[[E.EVENT, E.TIME]]
    X_tr_df, X_te_df, y_tr_df, y_te_df = train_test_split(
        X_df, y_df, test_size=0.20, random_state=E.SEED, stratify=y_df[E.EVENT])
    X_tr, X_te = X_tr_df.to_numpy(np.float32), X_te_df.to_numpy(np.float32)
    y_tr, y_te = E.to_surv(y_tr_df), E.to_surv(y_te_df)
    strat = (pd.qcut(y_tr_df[E.TIME], 5, duplicates="drop").astype(str) + "_" + y_tr_df[E.EVENT].astype(str)).to_numpy()

    print("== 1. Out-of-fold S(24) on the training split ==", flush=True)
    oof = np.full(len(y_tr), np.nan)
    skf = StratifiedKFold(n_splits=a.folds, shuffle=True, random_state=E.SEED)
    for k, (tr, va) in enumerate(skf.split(X_tr, strat)):
        t0 = time.time()
        m = E.build_models(False, [REF])[0].fit(X_tr[tr], y_tr[tr])
        oof[va] = m.surv(X_tr[va], np.array([E.HORIZON]))[:, 0]
        print(f"  fold {k}: {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame({"oof_S24": oof, "time": y_tr["time"], "event": y_tr["event"]}).to_csv(out / "oof_predictions_train.csv", index=False)

    print("\n== 2. Fit recalibration on out-of-fold predictions (training data only) ==", flush=True)
    ra, rb, nll_after, nll_before = fit_recalibration(oof, y_tr)
    _, ici_before, citl_before = E.calibration_24(y_tr, oof)
    s_after = np.exp(-np.exp(ra) * (-np.log(np.clip(oof, 1e-12, 1))) ** rb)
    _, ici_after, citl_after = E.calibration_24(y_tr, s_after)
    params = dict(a=ra, b=rb, ipcw_nll_before=nll_before, ipcw_nll_after=nll_after,
                  train_oof_ICI_before=ici_before, train_oof_ICI_after=ici_after,
                  train_oof_CITL_before=citl_before, train_oof_CITL_after=citl_after)
    json.dump(params, open(out / "recalibration_parameters.json", "w"), indent=2)
    print(json.dumps(params, indent=2), flush=True)

    print("\n== 3. Final fits on the full training split ==", flush=True)
    only = None if a.baselines == "all" else [REF]
    fitted = []
    for m in E.build_models(False, only):
        if m.name == "SurvBoost (softplus)":
            continue
        t0 = time.time(); fitted.append(m.fit(X_tr, y_tr))
        print(f"  [final fit] {m.name:28s} {time.time() - t0:.0f}s", flush=True)
    base = next(m for m in fitted if m.name == REF)
    fitted.insert(0, RecalibratedW(base, ra, rb))

    print("\n== 4. Held-out test set, paired bootstrap (reference = recalibrated SurvBoost) ==", flush=True)
    point = E.bootstrap_test(fitted, X_te, y_te, y_tr, RECAL, a.n_boot, out)

    # calibration deciles for both SurvBoost versions, as a table and a figure
    rows = []
    for m in fitted[:1] + [base]:
        s24 = np.clip(m.surv(X_te, np.array([E.HORIZON]))[:, 0], 1e-8, 1)
        cal, ici, citl = E.calibration_24(y_te, s24)
        cal.insert(0, "model", m.name); rows.append(cal)
    cal_df = pd.concat(rows); cal_df.to_csv(out / "calibration_deciles_test.csv", index=False)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1, label="Perfect calibration")
    for name, lab in [(REF, "SurvBoost"), (RECAL, "SurvBoost + recalibration")]:
        c = cal_df[cal_df.model == name]
        ax.plot(c.pred, c.obs, marker="o", ms=3, lw=1.2, label=lab)
    ax.set_xlabel("Predicted 24-month survival"); ax.set_ylabel("Observed 24-month survival (Kaplan-Meier)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(out / "calibration_24m_recalibrated.png", dpi=300); plt.close(fig)

    print(pd.DataFrame(point).T[["C_harrell", "AUC_24", "IBS_full", "Brier_24", "ICI_24", "CITL_24"]].round(4).to_string())
    print(f"\nAll outputs written to {out.resolve()}")


if __name__ == "__main__":
    main()
