"""Compare SurvBoost CV results at the new alpha with the first run (same seed, same folds).
Usage: python compare_alpha.py --old <first-run cv_folds(.merged).csv> --new <new cv_folds.csv> --out <folder>"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from survboost_revision_experiments import nb_corrected_ci_and_test

ap = argparse.ArgumentParser()
ap.add_argument("--old", required=True); ap.add_argument("--new", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n-train", type=int, default=8400)
a = ap.parse_args()
old, new = pd.read_csv(a.old), pd.read_csv(a.new)
ntr, nte = int(a.n_train * 0.8), a.n_train - int(a.n_train * 0.8)
metrics = ["C_harrell", "C_uno_tau24", "AUC_24", "IBS_full", "IBS_0_24", "Brier_24", "ICI_24", "CITL_24"]
lower_better = {"IBS_full", "IBS_0_24", "Brier_24", "ICI_24"}
rows = []
for model in ["SurvBoost (ReLU, paper)", "SurvBoost (softplus)"]:
    o = old[old.model == model].sort_values(["repeat", "fold"]); n = new[new.model == model].sort_values(["repeat", "fold"])
    if o.empty or n.empty or len(o) != len(n):
        print(f"skip {model}: old {len(o)} folds, new {len(n)} folds"); continue
    for mt in metrics:
        d = n[mt].to_numpy() - o[mt].to_numpy()
        if mt == "CITL_24":
            d = np.abs(n[mt].to_numpy()) - np.abs(o[mt].to_numpy())
        mean, lo, hi, p = nb_corrected_ci_and_test(d, ntr, nte)
        better = (mean < 0) if (mt in lower_better or mt == "CITL_24") else (mean > 0)
        rows.append({"model": model, "metric": mt + (" (|CITL|)" if mt == "CITL_24" else ""),
                     "alpha_0.001": round(o[mt].mean(), 4), "alpha_0.01": round(n[mt].mean(), 4),
                     "diff_new_minus_old": round(mean, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                     "p": round(p, 4), "new_is_better": bool(better), "significant_p<0.05": bool(p < 0.05)})
res = pd.DataFrame(rows)
Path(a.out).mkdir(parents=True, exist_ok=True)
res.to_csv(Path(a.out) / "alpha_comparison.csv", index=False)
print(res.to_string(index=False))
main = res[res.model == "SurvBoost (ReLU, paper)"].set_index("metric")
if not main.empty:
    sig_better = main[(main["significant_p<0.05"]) & (main.new_is_better)].index.tolist()
    sig_worse = main[(main["significant_p<0.05"]) & (~main.new_is_better)].index.tolist()
    print("\nSignificantly better at alpha 0.01:", sig_better or "none")
    print("Significantly worse at alpha 0.01:", sig_worse or "none")
