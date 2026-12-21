# Results

Summary outputs reported in the camera-ready paper. Every file is aggregated
(per model, per fold or per risk decile); **no file contains patient-level rows**.

| Folder | Contents | Paper |
|---|---|---|
| `main/` | `cv_summary_ci.csv`, `cv_paired_tests.csv`, `cv_folds.csv`: 5x3 cross-validation on the training set (Nadeau–Bengio CIs, Holm-adjusted tests). `test_metrics_bootstrap_ci.csv`, `test_paired_bootstrap.csv`, `test_point_estimates.json`: held-out test set (1,000-sample bootstrap). `cohort_summary.json`: split sizes and event rates. | Table 4, Sec. 3 |
| `screening/` | `distribution_selection_train_only.csv`: MSE vs. Nelson–Aalen and AIC per candidate distribution (training set only). | Table 2 |
| `ablation/` | `ablation_summary.csv`, `ablation_tests.csv`, `ablation_folds.csv`: equal-budget ablation, 13 head mixes with 12 heads each. | Table 5 |
| `recalibration/` | `recalibration_parameters.json` (a, b and training out-of-fold ICI before/after), `calibration_deciles_test.csv` (predicted vs. Kaplan–Meier observed 24-month survival per decile). | Fig. 4, Table 4 last row |
| `shap/` | `shap_stability.csv`, `shap_stability_summary.txt`: Spearman correlation of global SHAP importance across 5 fold models. | Sec. 3 |
| `sensitivity_alpha/` | alpha = 0.01 vs. 0.001 comparison on the same folds. | Response to reviewers |

Metric columns: `C_harrell` (Harrell's C-index), `C_uno_tau24` (Uno's C truncated at 24 months),
`AUC_24` (cumulative AUC at 24 months), `IBS_full` (integrated Brier score over follow-up),
`IBS_0_24` (IBS over 0–24 months), `Brier_24` (Brier score at 24 months),
`ICI_24` (integrated calibration index at 24 months, decile-based), `CITL_24` (calibration-in-the-large at 24 months).

Do not add out-of-fold or per-patient prediction files (for example `oof_predictions_train.csv`):
they are derived from SEER records and are excluded by `.gitignore`.
