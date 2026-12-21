"""If alpha 0.001 is kept: add the DSM/DCM CV folds from the new run to the first run's
CV results and redo the CV summary and paired tests against the original SurvBoost.
Usage: python summarise_keep.py --old <results_deep\\cv_folds_merged.csv> --new <new cv_folds.csv> --out <folder>"""
import argparse, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from survboost_revision_experiments import summarise_cv
ap = argparse.ArgumentParser()
ap.add_argument("--old", required=True); ap.add_argument("--new", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
old, new = pd.read_csv(a.old), pd.read_csv(a.new)
df = pd.concat([old, new[new.model.isin(["DSM", "DCM"])]], ignore_index=True)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "cv_folds_merged_alpha0.001_with_DSM_DCM.csv", index=False)
summ, tests = summarise_cv(df, 6720, 1680, "SurvBoost (ReLU, paper)")
summ.to_csv(out / "cv_summary_ci_alpha0.001_with_DSM_DCM.csv", index=False)
tests.to_csv(out / "cv_paired_tests_alpha0.001_with_DSM_DCM.csv", index=False)
print(summ[["model", "C_harrell", "IBS_full", "AUC_24", "Brier_24", "ICI_24"]].to_string(index=False))
