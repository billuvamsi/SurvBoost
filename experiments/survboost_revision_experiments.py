"""
SurvBoost (CARES 2027, paper #447) - revision experiments.

Addresses the reviewers' requests in one leakage-free protocol:
  * fixed 80/20 held-out test split (same seed/stratification as the notebook)
  * distribution selection re-done on the TRAINING split only (NA-MSE + AIC)
  * repeated stratified k-fold CV on the training split for every model
  * 95% CIs + paired significance tests (Nadeau-Bengio corrected t-test)
  * bootstrap CIs and paired bootstrap differences on the held-out test set
  * 24-month metrics: Uno C (tau=24), time-dependent AUC(24), Brier(24),
    calibration at 24 months (decile plot, ICI-style error, calibration-in-the-large)
  * extra baselines: Weibull AFT, log-normal AFT, gradient-boosted Cox
  * equal-head-budget ablation (12 heads in every configuration)
  * optional temporal validation (train on early years, test on later years)
  * optional SHAP rank-stability across CV fold models

Usage (from the repository root):
    python experiments/survboost_revision_experiments.py --data data/Dataset_with_encodings.csv --out results/main --repeats 3
    python survboost_revision_experiments.py --data ... --quick          # 5-minute smoke test
    python survboost_revision_experiments.py --data ... --ablation --temporal-col "Year of diagnosis" --temporal-cutoff 2014 --shap-stability
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold, train_test_split
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import (brier_score, concordance_index_censored, concordance_index_ipcw,
                            cumulative_dynamic_auc, integrated_brier_score)
from sksurv.nonparametric import kaplan_meier_estimator, nelson_aalen_estimator
from sksurv.util import Surv

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repository root (model.py)
from model import SurvBoost

warnings.filterwarnings("ignore")
_trapz = getattr(np, "trapezoid", None) or np.trapz  # NumPy 2 renamed trapz -> trapezoid

FEATURES = ["Age", "Race", "Sex", "Marital status", "Grade",
            "T stage", "N stage", "M stage", "Radiation", "Surgery"]
EVENT, TIME = "Vital status", "Survival months"
SEED = 42
HORIZON = 24.0  # months

# Paper configuration (Table 3 of the CARES version). CHECK alpha / l1_ratio:
# the notebook used alpha=0.001, l1_ratio=0.5; the CARES paper says 0.01 / 0.5;
# the extended manuscript says 0.01 / 1. Set these to what produced Table 4.
PAPER_CFG = dict(weibull_heads=5, loglogistic_heads=1, lognormal_heads=1, gengamma_heads=5,
                 n_estimators=250, max_depth=5, learning_rate=0.1, alpha=0.001, l1_ratio=0.5,
                 uniform_heads=False, heads_activation="relu")


# ----------------------------------------------------------------------------- utilities
def to_surv(df):
    return Surv.from_arrays(event=df[EVENT].astype(bool).to_numpy(),
                            time=df[TIME].astype(float).to_numpy())


def step_eval(fns, times):
    """Evaluate sksurv StepFunctions at arbitrary times (S=1 before first jump, last value after)."""
    out = np.empty((len(fns), len(times)))
    for i, fn in enumerate(fns):
        x, y = fn.x, fn(fn.x)
        idx = np.searchsorted(x, times, side="right") - 1
        out[i] = np.where(idx < 0, 1.0, y[np.clip(idx, 0, len(y) - 1)])
    return out


# ----------------------------------------------------------------------------- model wrappers
class Wrapped:
    """Uniform interface: fit(X, y) ; surv(X, times) -> (n, len(times)) array."""
    name = "base"

    def fit(self, X, y):
        raise NotImplementedError

    def surv(self, X, times):
        raise NotImplementedError


class SurvBoostW(Wrapped):
    def __init__(self, name, **kw):
        self.name, self.kw = name, kw

    def fit(self, X, y):
        self.m = SurvBoost(random_state=SEED, **self.kw).fit(X, y)
        return self

    def surv(self, X, times):
        return self.m.predict_survival_at(X, times)


class SkSurvW(Wrapped):
    def __init__(self, name, factory):
        self.name, self.factory = name, factory

    def fit(self, X, y):
        self.m = self.factory().fit(X, y)
        return self

    def surv(self, X, times):
        return step_eval(self.m.predict_survival_function(X), times)


class LifelinesAFTW(Wrapped):
    def __init__(self, name, cls_name):
        self.name, self.cls_name = name, cls_name

    def _df(self, X):
        return pd.DataFrame(X, columns=[f"x{j}" for j in range(X.shape[1])])

    def fit(self, X, y):
        import lifelines
        df = self._df(X)
        df["T"] = np.maximum(y["time"], 0.5)  # AFT needs t > 0 (SEER has 0-month records)
        df["E"] = y["event"].astype(int)
        self.m = getattr(lifelines, self.cls_name)(penalizer=0.01).fit(df, "T", "E")
        return self

    def surv(self, X, times):
        s = self.m.predict_survival_function(self._df(X), times=np.maximum(times, 1e-6))
        return s.to_numpy().T


class OfficialFPBoostW(Wrapped):
    """Official FPBoost (pip install fpboost, Python 3.10-3.12)."""
    name = "FPBoost (official)"

    def __init__(self, **kw):
        self.kw = kw

    def fit(self, X, y):
        from fpboost.models import FPBoost
        self.m = FPBoost(random_state=SEED, **self.kw).fit(X, y)
        return self

    def surv(self, X, times):
        return step_eval(self.m.predict_survival_function(X), times)


def _surv_df_eval(surv_df, times):
    """pycox survival DataFrame (index = time grid, columns = patients) -> (n, len(times)) step evaluation."""
    grid = surv_df.index.to_numpy(dtype=float)
    vals = surv_df.to_numpy().T
    idx = np.searchsorted(grid, times, side="right") - 1
    out = np.where(idx[None, :] < 0, 1.0, vals[:, np.clip(idx, 0, len(grid) - 1)])
    return np.clip(out, 0.0, 1.0)


class PycoxW(Wrapped):
    """DeepSurv (pycox CoxPH) and DeepHit (pycox DeepHitSingle). Same splits as every other model.
    Features are standardised on the training fold; 10% of the training fold is held out for early stopping."""

    def __init__(self, name, kind, quick=False):
        self.name, self.kind, self.quick = name, kind, quick

    def fit(self, X, y):
        import torch
        import torchtuples as tt
        from pycox.models import CoxPH, DeepHitSingle
        from sklearn.preprocessing import StandardScaler
        np.random.seed(SEED); torch.manual_seed(SEED)
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X).astype("float32")
        t = y["time"].astype("float32"); e = y["event"].astype("float32")
        tr, va = train_test_split(np.arange(len(y)), test_size=0.1, random_state=SEED, stratify=e)
        epochs = 5 if self.quick else 200
        cbs = [tt.callbacks.EarlyStopping(patience=10)]
        if self.kind == "deepsurv":
            net = tt.practical.MLPVanilla(Xs.shape[1], [64, 64], 1, batch_norm=True, dropout=0.1)
            self.m = CoxPH(net, tt.optim.Adam(lr=1e-3))
            self.m.fit(Xs[tr], (t[tr], e[tr]), batch_size=256, epochs=epochs, callbacks=cbs, verbose=False,
                       val_data=(Xs[va], (t[va], e[va])))
            self.m.compute_baseline_hazards(Xs, (t, e))
        else:
            self.lab = DeepHitSingle.label_transform(50)
            yt = self.lab.fit_transform(t, e)
            net = tt.practical.MLPVanilla(Xs.shape[1], [64, 64], self.lab.out_features, batch_norm=True, dropout=0.1)
            self.m = DeepHitSingle(net, tt.optim.Adam(lr=1e-3), alpha=0.2, sigma=0.1, duration_index=self.lab.cuts)
            self.m.fit(Xs[tr], (yt[0][tr], yt[1][tr]), batch_size=256, epochs=epochs, callbacks=cbs, verbose=False,
                       val_data=(Xs[va], (yt[0][va], yt[1][va])))
        return self

    def surv(self, X, times):
        Xs = self.scaler.transform(X).astype("float32")
        return _surv_df_eval(self.m.predict_surv_df(Xs), np.asarray(times, dtype=float))



class AutonW(Wrapped):
    """Deep Survival Machines (DSM) and Deep Cox Mixtures (DCM) from auton-survival
    (pip install --no-deps auton-survival). Features standardised on the training fold;
    the package holds out 15% of the training fold internally for early stopping."""

    def __init__(self, name, kind, quick=False):
        self.name, self.kind, self.quick = name, kind, quick

    def fit(self, X, y):
        import torch
        from sklearn.preprocessing import StandardScaler
        np.random.seed(SEED); torch.manual_seed(SEED)
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X).astype("float64")
        t = np.maximum(y["time"].astype(float), 0.5)   # needs t > 0 (SEER has 0-month records)
        e = y["event"].astype(int)
        self.tmin, self.tmax = float(t.min()), float(t.max())
        iters = 5 if self.quick else 100
        if self.kind == "dsm":
            from auton_survival.models.dsm import DeepSurvivalMachines
            self.m = DeepSurvivalMachines(k=4, distribution="Weibull", layers=[100], random_seed=SEED)
        else:
            from auton_survival.models.dcm import DeepCoxMixtures
            self.m = DeepCoxMixtures(k=3, layers=[100], random_seed=SEED)
        self.m.fit(Xs, t, e, iters=iters, learning_rate=1e-3, batch_size=256)
        return self

    def surv(self, X, times):
        Xs = self.scaler.transform(X).astype("float64")
        tt_ = np.clip(np.asarray(times, dtype=float), self.tmin, self.tmax)
        s = np.asarray(self.m.predict_survival(Xs, list(tt_)), dtype=float).reshape(len(Xs), len(tt_))
        return np.clip(np.nan_to_num(s, nan=1.0), 0.0, 1.0)


def build_models(quick=False, only=None):
    n_est = 15 if quick else PAPER_CFG["n_estimators"]
    cfg = dict(PAPER_CFG, n_estimators=n_est)
    models = [
        SkSurvW("CoxPH", lambda: CoxPHSurvivalAnalysis(alpha=1e-4, ties="efron")),
        SkSurvW("GB-Cox", lambda: GradientBoostingSurvivalAnalysis(
            loss="coxph", n_estimators=50 if quick else 300, learning_rate=0.05,
            max_depth=3, subsample=0.8, random_state=SEED)),
        SkSurvW("RSF", lambda: RandomSurvivalForest(
            n_estimators=50 if quick else 300, min_samples_leaf=15, max_features="sqrt",
            n_jobs=-1, random_state=SEED)),
        LifelinesAFTW("Weibull AFT", "WeibullAFTFitter"),
        LifelinesAFTW("Log-normal AFT", "LogNormalAFTFitter"),
    ]
    try:
        import fpboost  # noqa: F401
        # baseline settings stay fixed (alpha 0.001, l1 0.5, as in the first run) whatever --alpha says
        models.append(OfficialFPBoostW(weibull_heads=6, loglogistic_heads=6,
                                       n_estimators=n_est, max_depth=5, learning_rate=0.1,
                                       alpha=0.001, l1_ratio=0.5))
    except ImportError:
        models.append(SurvBoostW("FPBoost (W+LL heads)", **dict(
            cfg, weibull_heads=6, loglogistic_heads=6, lognormal_heads=0, gengamma_heads=0)))
    models += [
        SurvBoostW("SurvBoost (ReLU, paper)", **cfg),
        SurvBoostW("SurvBoost (softplus)", **dict(cfg, param_activation="softplus", param_floor=1e-3)),
        PycoxW("DeepSurv", "deepsurv", quick),
        PycoxW("DeepHit", "deephit", quick),
        AutonW("DSM", "dsm", quick),
        AutonW("DCM", "dcm", quick),
    ]
    if only:
        models = [m for m in models if m.name in only]
    return models


# ----------------------------------------------------------------------------- metrics
def calibration_24(y_eval, s24, n_groups=10):
    """Grouped calibration at 24 months: observed KM vs mean predicted S(24) per decile."""
    q = pd.qcut(s24, n_groups, labels=False, duplicates="drop")
    rows = []
    for g in np.unique(q):
        m = q == g
        t, s = kaplan_meier_estimator(y_eval["event"][m], y_eval["time"][m])
        obs = s[np.searchsorted(t, HORIZON, side="right") - 1] if (t <= HORIZON).any() else 1.0
        rows.append((g, m.sum(), s24[m].mean(), obs))
    cal = pd.DataFrame(rows, columns=["group", "n", "pred", "obs"])
    ici = np.average(np.abs(cal.pred - cal.obs), weights=cal.n)
    t, s = kaplan_meier_estimator(y_eval["event"], y_eval["time"])
    km24 = s[np.searchsorted(t, HORIZON, side="right") - 1]
    return cal, ici, s24.mean() - km24


def evaluate(model, X_eval, y_eval, y_ref, return_cal=False):
    lower = max(y_ref["time"].min(), y_eval["time"].min())
    upper = min(y_ref["time"].max(), y_eval["time"].max())
    grid_full = np.linspace(lower + 1e-3, upper - 1e-3, 100)          # same rule as the notebook
    grid_24 = np.linspace(max(lower + 1e-3, 1.0), HORIZON, 24)
    rmst_grid = np.linspace(0, upper - 1e-3, 200)

    S_full = np.minimum.accumulate(np.clip(model.surv(X_eval, grid_full), 1e-8, 1), axis=1)
    S_24g = np.minimum.accumulate(np.clip(model.surv(X_eval, grid_24), 1e-8, 1), axis=1)
    S_rm = model.surv(X_eval, rmst_grid)
    s24 = np.clip(model.surv(X_eval, np.array([HORIZON]))[:, 0], 1e-8, 1)

    risk_rmst = -_trapz(S_rm, rmst_grid, axis=1)    # higher = worse; model-agnostic
    risk_24 = 1.0 - s24
    cal, ici, citl = calibration_24(y_eval, s24)
    out = {
        "C_harrell": concordance_index_censored(y_eval["event"], y_eval["time"], risk_rmst)[0],
        "C_uno_tau24": concordance_index_ipcw(y_ref, y_eval, risk_24, tau=HORIZON)[0],
        "AUC_24": cumulative_dynamic_auc(y_ref, y_eval, risk_24, [HORIZON])[0][0],
        "IBS_full": integrated_brier_score(y_ref, y_eval, S_full, grid_full),
        "IBS_0_24": integrated_brier_score(y_ref, y_eval, S_24g, grid_24),
        "Brier_24": brier_score(y_ref, y_eval, s24.reshape(-1, 1), [HORIZON])[1][0],
        "ICI_24": ici,
        "CITL_24": citl,  # mean predicted S(24) minus KM S(24); 0 = perfect
    }
    if return_cal:
        return out, cal, s24, risk_rmst
    return out


# ----------------------------------------------------------------------------- distribution selection
def distribution_selection(y_train, outdir):
    import lifelines as ll
    t = np.maximum(y_train["time"], 0.5)
    e = y_train["event"].astype(int)
    na_t, na_H = nelson_aalen_estimator(y_train["event"], np.maximum(y_train["time"], 0.5))
    fitters = {"Weibull": ll.WeibullFitter(), "Log-normal": ll.LogNormalFitter(),
               "Log-logistic": ll.LogLogisticFitter(), "Generalized gamma": ll.GeneralizedGammaFitter(),
               "Exponential": ll.ExponentialFitter()}
    rows = []
    for name, f in fitters.items():
        try:
            f.fit(t, e)
            H = f.cumulative_hazard_at_times(na_t).to_numpy()
            rows.append((name, np.mean((H - na_H) ** 2), f.AIC_, f.log_likelihood_))
        except Exception as ex:  # convergence problems are reported, not hidden
            rows.append((name, np.nan, np.nan, np.nan))
            print(f"  [dist-selection] {name} failed: {ex}")
    res = pd.DataFrame(rows, columns=["distribution", "MSE_vs_NelsonAalen", "AIC", "logLik"])
    res = res.sort_values("MSE_vs_NelsonAalen")
    res.to_csv(outdir / "distribution_selection_train_only.csv", index=False)
    print(res.to_string(index=False))
    return res


# ----------------------------------------------------------------------------- statistics
def nb_corrected_ci_and_test(diffs, n_train, n_test, alpha=0.05):
    """Nadeau & Bengio (2003) corrected repeated-CV t statistics."""
    d = np.asarray(diffs, float)
    J = len(d)
    var = np.var(d, ddof=1) * (1.0 / J + n_test / n_train)
    se = np.sqrt(var) if var > 0 else 1e-12
    tval = d.mean() / se
    p = 2 * stats.t.sf(abs(tval), df=J - 1)
    h = stats.t.ppf(1 - alpha / 2, df=J - 1) * se
    return d.mean(), d.mean() - h, d.mean() + h, p


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


LOWER_IS_BETTER = {"IBS_full", "IBS_0_24", "Brier_24", "ICI_24"}


# ----------------------------------------------------------------------------- experiment blocks
def run_cv(models, X, y, strat, n_splits, n_repeats, label="main"):
    rows = []
    n = len(y)
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED + r)
        for k, (tr, va) in enumerate(skf.split(X, strat)):
            for m in models:
                t0 = time.time()
                m.fit(X[tr], y[tr])
                res = evaluate(m, X[va], y[va], y[tr])
                res.update(model=m.name, repeat=r, fold=k, fit_seconds=time.time() - t0)
                rows.append(res)
                print(f"  [{label}] rep {r} fold {k} {m.name:28s} C={res['C_harrell']:.4f} "
                      f"IBS={res['IBS_full']:.4f} AUC24={res['AUC_24']:.4f} ({res['fit_seconds']:.0f}s)")
    df = pd.DataFrame(rows)
    return df, n - n // n_splits, n // n_splits


def summarise_cv(df, n_train, n_test, reference):
    metrics = [c for c in df.columns if c not in ("model", "repeat", "fold", "fit_seconds")]
    summ, tests = [], []
    for name, g in df.groupby("model", sort=False):
        row = {"model": name}
        for mt in metrics:
            v = g[mt].to_numpy()
            mean, lo, hi, _ = nb_corrected_ci_and_test(v, n_train, n_test)
            row[mt] = f"{mean:.4f} [{lo:.4f}, {hi:.4f}]"
        summ.append(row)
    ref = df[df.model == reference].sort_values(["repeat", "fold"])
    if ref.empty:
        print(f"  [note] {reference} not in these CV results: paired tests skipped (use --merge-cv)")
        return pd.DataFrame(summ), pd.DataFrame()
    for name, g in df.groupby("model", sort=False):
        if name == reference:
            continue
        g = g.sort_values(["repeat", "fold"])
        for mt in metrics:
            d = ref[mt].to_numpy() - g[mt].to_numpy()
            mean, lo, hi, p = nb_corrected_ci_and_test(d, n_train, n_test)
            tests.append(dict(comparison=f"{reference} - {name}", metric=mt, diff=mean,
                              ci_low=lo, ci_high=hi, p_nb=p))
    tests = pd.DataFrame(tests)
    if len(tests):
        tests["p_holm"] = np.nan
        for mt, g in tests.groupby("metric"):
            tests.loc[g.index, "p_holm"] = holm(g.p_nb)
    return pd.DataFrame(summ), tests


def _cache_predictions(model, X_eval, y_eval, y_ref, n_fine=400):
    """Predict once on the full test set; bootstrap samples are then evaluated by indexing."""
    upper = min(y_ref["time"].max(), y_eval["time"].max()) - 1e-3
    fine = np.linspace(0.0, upper, n_fine)
    S_fine = np.minimum.accumulate(np.clip(model.surv(X_eval, fine), 1e-8, 1), axis=1)
    grid_24 = np.linspace(1.0, HORIZON, 24)
    S_24g = np.minimum.accumulate(np.clip(model.surv(X_eval, grid_24), 1e-8, 1), axis=1)
    s24 = np.clip(model.surv(X_eval, np.array([HORIZON]))[:, 0], 1e-8, 1)
    return dict(fine=fine, S_fine=S_fine, grid_24=grid_24, S_24g=S_24g, s24=s24)


def _evaluate_cached(P, idx, y_eval_full, y_ref):
    ye = y_eval_full[idx]
    lower = max(y_ref["time"].min(), ye["time"].min())
    upper = min(y_ref["time"].max(), ye["time"].max())
    fine, S = P["fine"], P["S_fine"][idx]
    keep = (fine > lower + 1e-3) & (fine < upper - 1e-3)
    rm = fine <= upper - 1e-3
    risk_rmst = -_trapz(S[:, rm], fine[rm], axis=1)
    s24 = P["s24"][idx]
    risk_24 = 1.0 - s24
    cal, ici, citl = calibration_24(ye, s24)
    return {
        "C_harrell": concordance_index_censored(ye["event"], ye["time"], risk_rmst)[0],
        "C_uno_tau24": concordance_index_ipcw(y_ref, ye, risk_24, tau=HORIZON)[0],
        "AUC_24": cumulative_dynamic_auc(y_ref, ye, risk_24, [HORIZON])[0][0],
        "IBS_full": integrated_brier_score(y_ref, ye, S[:, keep], fine[keep]),
        "IBS_0_24": integrated_brier_score(y_ref, ye, P["S_24g"][idx], P["grid_24"]),
        "Brier_24": brier_score(y_ref, ye, s24.reshape(-1, 1), [HORIZON])[1][0],
        "ICI_24": ici,
        "CITL_24": citl,
    }


def bootstrap_test(fitted, X_te, y_te, y_tr, reference, n_boot, outdir):
    rng = np.random.default_rng(SEED)
    point, cals = {}, {}
    for m in fitted:
        res, cal, s24, _ = evaluate(m, X_te, y_te, y_tr, return_cal=True)
        point[m.name], cals[m.name] = res, cal
    cache = {m.name: _cache_predictions(m, X_te, y_te, y_tr) for m in fitted}
    boots = {m.name: [] for m in fitted}
    t0 = time.time()
    for b in range(n_boot):
        idx = rng.integers(0, len(y_te), len(y_te))
        for m in fitted:
            try:
                boots[m.name].append(_evaluate_cached(cache[m.name], idx, y_te, y_tr))
            except Exception:
                pass
        if (b + 1) % 50 == 0 or b + 1 == n_boot:
            el = time.time() - t0
            print(f"  [bootstrap] {b + 1}/{n_boot} done, {el / 60:.1f} min elapsed, "
                  f"~{el / (b + 1) * (n_boot - b - 1) / 60:.1f} min left", flush=True)
    rows, paired = [], []
    ref_b = pd.DataFrame(boots[reference])
    for m in fitted:
        bdf = pd.DataFrame(boots[m.name])
        row = {"model": m.name}
        for mt, v in point[m.name].items():
            lo, hi = np.nanpercentile(bdf[mt], [2.5, 97.5])
            row[mt] = f"{v:.4f} [{lo:.4f}, {hi:.4f}]"
        rows.append(row)
        if m.name != reference:
            k = min(len(ref_b), len(bdf))
            for mt in point[m.name]:
                d = ref_b[mt].to_numpy()[:k] - bdf[mt].to_numpy()[:k]
                obs = point[reference][mt] - point[m.name][mt]
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                p = 2 * min((d <= 0).mean(), (d >= 0).mean())
                paired.append(dict(comparison=f"{reference} - {m.name}", metric=mt,
                                   diff=obs, ci_low=lo, ci_high=hi, p_boot=max(p, 1.0 / len(d))))
    pd.DataFrame(rows).to_csv(outdir / "test_metrics_bootstrap_ci.csv", index=False)
    pd.DataFrame(paired).to_csv(outdir / "test_paired_bootstrap.csv", index=False)
    with open(outdir / "test_point_estimates.json", "w") as f:
        json.dump(point, f, indent=2)
    plot_calibration(cals, outdir / "calibration_24m_test.png")
    return point


def plot_calibration(cals, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1, label="Perfect calibration")
    keep = [k for k in cals if "SurvBoost" in k or "FPBoost" in k or k in ("CoxPH", "RSF")]
    for name in keep:
        c = cals[name]
        ax.plot(c.pred, c.obs, marker="o", ms=3, lw=1.2, label=name)
    ax.set_xlabel("Predicted 24-month survival")
    ax.set_ylabel("Observed 24-month survival (Kaplan-Meier)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


ABLATION = {  # every configuration has 12 heads (equal capacity), W / LL / LN / GG
    "W12": (12, 0, 0, 0), "LL12": (0, 12, 0, 0), "LN12": (0, 0, 12, 0), "GG12": (0, 0, 0, 12),
    "W6+LL6 (FPBoost heads)": (6, 6, 0, 0), "GG6+W6": (6, 0, 0, 6), "GG6+LL6": (0, 6, 0, 6),
    "GG6+LN6": (0, 0, 6, 6), "LN6+LL6": (0, 6, 6, 0), "LN6+W6": (6, 0, 6, 0),
    "GG4+LN4+W4": (4, 0, 4, 4), "W3+LL3+LN3+GG3": (3, 3, 3, 3), "W5+LL1+LN1+GG5 (paper)": (5, 1, 1, 5),
}


def run_ablation(X, y, strat, n_splits, n_repeats, quick, outdir):
    cfg = dict(PAPER_CFG, n_estimators=15 if quick else PAPER_CFG["n_estimators"])
    models = [SurvBoostW(name, **dict(cfg, weibull_heads=w, loglogistic_heads=ll,
                                      lognormal_heads=ln, gengamma_heads=gg))
              for name, (w, ll, ln, gg) in ABLATION.items()]
    df, ntr, nte = run_cv(models, X, y, strat, n_splits, n_repeats, label="ablation")
    df.to_csv(outdir / "ablation_folds.csv", index=False)
    summ, tests = summarise_cv(df, ntr, nte, reference="W5+LL1+LN1+GG5 (paper)")
    summ.to_csv(outdir / "ablation_summary.csv", index=False)
    tests.to_csv(outdir / "ablation_tests.csv", index=False)
    print(summ[["model", "C_harrell", "IBS_full", "AUC_24"]].to_string(index=False))


def run_temporal(df, col, cutoff, quick, outdir):
    tr, te = df[df[col] < cutoff], df[df[col] >= cutoff]
    print(f"  temporal: train {len(tr)} (<{cutoff}), test {len(te)} (>={cutoff})")
    X_tr, X_te = tr[FEATURES].to_numpy(np.float32), te[FEATURES].to_numpy(np.float32)
    y_tr, y_te = to_surv(tr), to_surv(te)
    rows = []
    for m in build_models(quick):
        m.fit(X_tr, y_tr)
        r = evaluate(m, X_te, y_te, y_tr); r["model"] = m.name
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(outdir / "temporal_validation.csv", index=False)
    print(out[["model", "C_harrell", "IBS_full", "AUC_24", "Brier_24"]].to_string(index=False))


def shap_background(X, n=100, seed=SEED):
    """Random background sample that contains every observed value of every
    categorical feature (shap.kmeans rounds rare categories such as M1 away,
    which forces their SHAP value to exactly 0)."""
    rng = np.random.default_rng(seed)
    idx = list(rng.choice(len(X), size=min(n, len(X)), replace=False))
    for j in range(X.shape[1]):
        vals = np.unique(X[:, j])
        if len(vals) > 10:          # continuous feature (e.g. Age): skip
            continue
        present = set(X[idx, j].tolist())
        for v in vals:
            if v not in present:
                idx.append(int(rng.choice(np.flatnonzero(X[:, j] == v))))
    return X[np.array(idx)]


def run_shap_stability(X, y, strat, n_splits, quick, outdir, n_explain=100):
    import shap
    cfg = dict(PAPER_CFG, n_estimators=15 if quick else PAPER_CFG["n_estimators"])
    rng = np.random.default_rng(SEED)
    idx_explain = rng.choice(len(y), n_explain, replace=False)
    imps = []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for k, (tr, _) in enumerate(skf.split(X, strat)):
        m = SurvBoost(random_state=SEED, **cfg).fit(X[tr], y[tr])
        f = lambda Z: m.predict_survival_at(np.atleast_2d(Z).astype(np.float32), HORIZON)[:, 0]
        expl = shap.KernelExplainer(f, shap_background(X[tr], 100))
        sv = expl.shap_values(X[idx_explain], nsamples=300, silent=True)
        imps.append(np.abs(sv).mean(0))
        print(f"  [shap] fold {k} done")
    imps = np.array(imps)
    ranks = np.argsort(np.argsort(-imps, axis=1), axis=1) + 1
    rho = [stats.spearmanr(imps[i], imps[j])[0] for i in range(len(imps)) for j in range(i + 1, len(imps))]
    out = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": imps.mean(0), "sd": imps.std(0, ddof=1),
                        "median_rank": np.median(ranks, 0), "min_rank": ranks.min(0), "max_rank": ranks.max(0)})
    out.sort_values("mean_abs_shap", ascending=False).to_csv(outdir / "shap_stability.csv", index=False)
    with open(outdir / "shap_stability_summary.txt", "w") as fh:
        fh.write(f"Pairwise Spearman rho of global importance across {len(imps)} fold models: "
                 f"mean {np.mean(rho):.3f}, min {np.min(rho):.3f}\n")
    print(out.to_string(index=False)); print(f"  mean pairwise Spearman rho = {np.mean(rho):.3f}")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--quick", action="store_true", help="tiny settings for a smoke test")
    ap.add_argument("--skip-cv", action="store_true")
    ap.add_argument("--skip-test", action="store_true", help="skip the held-out test step")
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--ablation-repeats", type=int, default=1)
    ap.add_argument("--ablation-folds", type=int, default=None, help="default: same as --folds")
    ap.add_argument("--temporal-col", default=None)
    ap.add_argument("--temporal-cutoff", type=float, default=None)
    ap.add_argument("--shap-stability", action="store_true")
    ap.add_argument("--models", default=None,
                    help="comma-separated subset, e.g. DeepSurv,DeepHit (default: all models)")
    ap.add_argument("--merge-cv", default=None,
                    help="existing cv_folds.csv to combine with this run before computing summaries/tests")
    ap.add_argument("--alpha", type=float, default=None, help="override SurvBoost/FPBoost elastic-net alpha")
    ap.add_argument("--l1-ratio", type=float, default=None, help="override SurvBoost/FPBoost L1 ratio")
    a = ap.parse_args()
    if a.alpha is not None: PAPER_CFG["alpha"] = a.alpha
    if a.l1_ratio is not None: PAPER_CFG["l1_ratio"] = a.l1_ratio
    print(f"SurvBoost config: alpha={PAPER_CFG['alpha']}, l1_ratio={PAPER_CFG['l1_ratio']}", flush=True)
    if a.quick:
        a.folds, a.repeats, a.n_boot = 3, 1, 20
    outdir = Path(a.out); outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.data)
    n0 = len(df)
    df = df.dropna(subset=FEATURES + [EVENT, TIME]).reset_index(drop=True)
    print(f"Loaded {n0} rows, {len(df)} complete. Event rate {df[EVENT].mean():.3f}; "
          f"zero-month records: {(df[TIME] == 0).sum()}; max follow-up {df[TIME].max():.0f} months")

    X_df, y_df = df[FEATURES], df[[EVENT, TIME]]
    X_tr_df, X_te_df, y_tr_df, y_te_df = train_test_split(
        X_df, y_df, test_size=0.20, random_state=SEED, stratify=y_df[EVENT])
    X_tr, X_te = X_tr_df.to_numpy(np.float32), X_te_df.to_numpy(np.float32)
    y_tr, y_te = to_surv(y_tr_df), to_surv(y_te_df)
    strat = (pd.qcut(y_tr_df[TIME], 5, duplicates="drop").astype(str) + "_" + y_tr_df[EVENT].astype(str)).to_numpy()

    with open(outdir / "cohort_summary.json", "w") as fh:
        json.dump({"n_total": len(df), "n_train": len(y_tr), "n_test": len(y_te),
                   "event_rate_train": float(y_tr["event"].mean()), "event_rate_test": float(y_te["event"].mean()),
                   "median_followup_months": float(np.median(df[TIME])),
                   "events_before_24m_total": int(((df[EVENT] == 1) & (df[TIME] <= 24)).sum())}, fh, indent=2)

    print("\n== 1. Distribution selection on the training split only ==")
    distribution_selection(y_tr, outdir)

    reference = "SurvBoost (ReLU, paper)"
    only = [x.strip() for x in a.models.split(";" if ";" in a.models else ",")] if a.models else None  # use ";" when names contain commas
    if not a.skip_cv:
        print(f"\n== 2. {a.repeats}x{a.folds} repeated stratified CV (training split) ==")
        cv_df, ntr, nte = run_cv(build_models(a.quick, only), X_tr, y_tr, strat, a.folds, a.repeats)
        cv_df.to_csv(outdir / "cv_folds.csv", index=False)
        if a.merge_cv:
            old = pd.read_csv(a.merge_cv)
            old = old[~old.model.isin(cv_df.model.unique())]
            cv_df = pd.concat([old, cv_df], ignore_index=True)
            cv_df.to_csv(outdir / "cv_folds_merged.csv", index=False)
            print(f"  merged with {a.merge_cv}: {cv_df.model.nunique()} models", flush=True)
        summ, tests = summarise_cv(cv_df, ntr, nte, reference)
        summ.to_csv(outdir / "cv_summary_ci.csv", index=False)
        tests.to_csv(outdir / "cv_paired_tests.csv", index=False)
        print(summ[["model", "C_harrell", "IBS_full", "AUC_24", "Brier_24"]].to_string(index=False))

    if not a.skip_test:
        print("\n== 3. Held-out test set: fit on full training split, bootstrap CIs ==")
        fitted = []
        for m in build_models(a.quick, (only + [reference]) if only else None):
            t0 = time.time(); fitted.append(m.fit(X_tr, y_tr))
            print(f"  [final fit] {m.name:28s} {time.time() - t0:.0f}s", flush=True)
        point = bootstrap_test(fitted, X_te, y_te, y_tr, reference, a.n_boot, outdir)
        print(pd.DataFrame(point).T[["C_harrell", "IBS_full", "AUC_24", "Brier_24", "ICI_24"]].round(4).to_string())

    if a.ablation:
        print("\n== 4. Equal-budget head ablation (CV on training split) ==")
        run_ablation(X_tr, y_tr, strat, a.ablation_folds or a.folds, a.ablation_repeats, a.quick, outdir)
    if a.temporal_col and a.temporal_cutoff is not None:
        print("\n== 5. Temporal validation ==")
        run_temporal(df, a.temporal_col, a.temporal_cutoff, a.quick, outdir)
    if a.shap_stability:
        print("\n== 6. SHAP rank stability across fold models ==")
        run_shap_stability(X_tr, y_tr, strat, a.folds, a.quick, outdir)
    print(f"\nAll outputs written to {outdir.resolve()}")


if __name__ == "__main__":
    main()
