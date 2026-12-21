# Sensitivity analysis: elastic-net alpha

Cross-validated comparison of alpha = 0.01 with the paper's alpha = 0.001 (L1 ratio 0.5) on the same 15 folds.
No metric differed significantly (C-index 0.7378 vs. 0.7374, p = 0.50), so alpha = 0.001 was kept.

Reproduce with the last two commands of `scripts/run_all.sh`; the outputs (`cv_folds.csv`, `cv_summary_ci.csv`
and the comparison table written by `experiments/compare_alpha.py`) are saved in this folder.
