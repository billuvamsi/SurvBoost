# SurvBoost: Survival Gradient Boosting for Oral Cancer Prognosis

Code and summary results for the paper

> **SurvBoost: Survival Gradient Boosting for Oral Cancer Prognosis**
> Billu Vamsi Yadav, Rohan Thomas Mathew, Jeny Rajan and Jisna V. A.
> International Conference on Computing and ARtificial Intelligence for E-health Systems (CARES 2027), NIT Goa.
> Lecture Notes in Electrical Engineering, Springer (to appear).

SurvBoost estimates an individual **two-year survival probability**, P(T > 24 months | x), for patients with oral cancer from ten routinely collected clinical variables. It extends fully parametric gradient boosting ([FPBoost](https://github.com/archettialberto/fpboost)) in three ways:

1. **New distribution heads.** Log-normal and three-parameter generalized gamma heads are added to the Weibull and log-logistic heads. The generalized gamma head uses a differentiable regularized upper incomplete gamma function.
2. **Data-driven head selection.** The head families are chosen by a goodness-of-fit screening on the training data only (MSE against the Nelson–Aalen estimate, with AIC as a second criterion).
3. **24-month recalibration.** An optional post-hoc recalibration, fitted on out-of-fold training predictions only, targets the two-year estimate.

Predictions are explained with Kernel SHAP, both globally and for individual patients, and the SHAP rankings are checked for stability across resampled models.

> **Research code only.** The model is not a medical device and must not be used for clinical decisions.

---

## Main results (held-out test set, n = 2,100)

| Model | C-index ↑ | AUC(24) ↑ | IBS ↓ | Brier(24) ↓ | ICI(24) ↓ |
|---|---|---|---|---|---|
| CoxPH | 0.710 | 0.747 | 0.177 | 0.153 | 0.025 |
| Random survival forest | 0.739 | 0.781 | 0.165 | 0.146 | 0.030 |
| FPBoost (official) | 0.745 | 0.794 | 0.165 | 0.149 | 0.078 |
| **SurvBoost** | **0.747** | **0.795** | **0.163** | 0.145 | 0.054 |
| **SurvBoost + recalibration** | **0.747** | **0.795** | 0.173 | **0.141** | 0.033 |

Ten baselines were compared in total (CoxPH, Weibull AFT, log-normal AFT, gradient-boosted Cox, RSF, DeepSurv, DeepHit, DSM, DCM and FPBoost). The full table with 95% bootstrap confidence intervals is in [`results/main/test_metrics_bootstrap_ci.csv`](results/main/test_metrics_bootstrap_ci.csv), and the paired significance tests are in [`results/main/test_paired_bootstrap.csv`](results/main/test_paired_bootstrap.csv).

---

## Repository structure

```text
SurvBoost/
├── model.py                         SurvBoost model (heads, loss, boosting, prediction)
├── SurvBoost.ipynb                  original development notebook (training + SHAP)
├── requirements.txt
│
├── experiments/                     scripts that produce every table and figure in the paper
│   ├── survboost_revision_experiments.py   screening, 5x3 CV, held-out test, ablation, SHAP stability
│   ├── recalibrate.py                       24-month recalibration (Table 4 last row, Fig. 4)
│   ├── compare_alpha.py                     elastic-net alpha sensitivity check
│   ├── summarise_keep.py                    helper to merge CV runs
│   └── cohort_table.py                      Table 1
│
├── scripts/
│   ├── run_all.sh                   runs every experiment in order (Linux / macOS)
│   └── run_all.bat                  same, for Windows
│
├── notebooks/
│   └── shap_figure_cells.py         notebook cells that draw Fig. 5 (SHAP)
│
├── results/                         summary outputs reported in the paper (no patient-level data)
│   ├── main/                        Table 4: CV and test metrics, CIs, paired tests
│   ├── screening/                   Table 2: distribution screening (MSE, AIC)
│   ├── ablation/                    Table 5: equal-budget ablation (12 heads per configuration)
│   ├── recalibration/               recalibration parameters and calibration deciles (Fig. 4)
│   ├── shap/                        SHAP stability across fold models
│   └── sensitivity_alpha/           alpha = 0.01 vs 0.001 check
│
├── figures/                         figures of the paper
├── data/                            put the SEER dataset here (not included, see data/README.md)
└── clinical_web_interface/          web demo for patient-level predictions with SHAP
```

---

## Installation

Python 3.10–3.12 is required, because the official FPBoost baseline does not support newer versions.

```bash
git clone https://github.com/billuvamsi/SurvBoost.git
cd SurvBoost
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install --no-deps auton-survival   # DSM and DCM baselines
```

---

## Data

The SEER data are **not** distributed with this repository, because the SEER data-use agreement does not allow redistribution of patient-level records. To reproduce the study:

1. Request access to the SEER research data at <https://seer.cancer.gov/data/>.
2. In SEER*Stat, select primary malignant tumours of the oral cavity (ICD-O-3 sites **C00–C06**) diagnosed from 1975 to 2022, keeping only cases with known values for every variable below.
3. Remove duplicate records (the study exported 30,841 records in nine overlapping files; 20,341 duplicates were removed, leaving **10,500 patients**).
4. Encode the variables as in Table 1 of the paper and save the file as `data/Dataset_with_encodings.csv` with these columns:

| Column | Coding |
|---|---|
| `Age` | age at diagnosis (SEER 5-year group, coded by its midpoint) |
| `Race` | White 0, Black 1, Other 2 |
| `Sex` | Male 0, Female 1 |
| `Marital status` | Married 0, Single 1, Divorced 2, Widowed 3, Separated 4 |
| `Grade` | Well 1, Moderately 2, Poorly 3, Undifferentiated 4 |
| `T stage` | T1 1, T2 2, T3 3, T4a 4, T4b 5 |
| `N stage` | N0 0, N1 1, N2a 2, N2b 3, N2c 4, N3 5 |
| `M stage` | M0 0, M1 1 |
| `Radiation` | Refused 0, Beam radiation 1 |
| `Surgery` | No 0, Yes 1 |
| `Survival months` | follow-up time in months |
| `Vital status` | 1 = died (any cause), 0 = alive / censored |

---

## Reproducing the paper

Run everything in order (about 6–8 hours on a 4-core laptop):

```bash
bash scripts/run_all.sh data/Dataset_with_encodings.csv      # Windows: scripts\run_all.bat
```

Or run individual steps from the repository root:

```bash
# Table 2 + Table 4: screening, 5x3 cross-validation and held-out test for all models
python experiments/survboost_revision_experiments.py --data data/Dataset_with_encodings.csv --out results/main --repeats 3 --n-boot 1000

# Table 5 + SHAP stability
python experiments/survboost_revision_experiments.py --data data/Dataset_with_encodings.csv --out results/ablation --skip-cv --skip-test --ablation --shap-stability

# 24-month recalibration (Table 4 last row, Fig. 4)
python experiments/recalibrate.py --data data/Dataset_with_encodings.csv --out results/recalibration --n-boot 1000

# 5-minute smoke test with tiny settings
python experiments/survboost_revision_experiments.py --data data/Dataset_with_encodings.csv --out results/quick --quick
```

### Where each result in the paper comes from

| Paper | File |
|---|---|
| Table 1 (cohort) | `experiments/cohort_table.py`, `results/main/cohort_summary.json` |
| Table 2 (screening) | `results/screening/distribution_selection_train_only.csv` |
| Table 4 (test results) | `results/main/test_metrics_bootstrap_ci.csv`, `results/main/test_paired_bootstrap.csv` |
| Cross-validation results and Holm-adjusted tests | `results/main/cv_summary_ci.csv`, `results/main/cv_paired_tests.csv`, `results/main/cv_folds.csv` |
| Table 5 (ablation) | `results/ablation/ablation_summary.csv`, `results/ablation/ablation_tests.csv` |
| Recalibration (a, b) and Fig. 4 | `results/recalibration/recalibration_parameters.json`, `results/recalibration/calibration_deciles_test.csv` |
| SHAP stability (Spearman ρ) | `results/shap/shap_stability.csv` |
| Fig. 5 (SHAP) | `notebooks/shap_figure_cells.py` with `SurvBoost.ipynb` |

---

## Evaluation protocol

- Fixed stratified 80/20 split (8,400 training, 2,100 test patients; seed 42).
- All development (distribution screening, hyperparameters, ablation, recalibration) uses the **training set only**; the test set is used once.
- Models are compared by 5-fold cross-validation repeated 3 times on the training set, stratified by event status and follow-up quintile, with the Nadeau–Bengio corrected paired t-test and Holm adjustment.
- On the test set, 95% CIs and paired tests come from 1,000 bootstrap resamples.
- Metrics: Harrell's C-index, Uno's C at 24 months, cumulative AUC at 24 months, Brier score at 24 months, IBS, and 24-month calibration (decile plot, integrated calibration index and calibration-in-the-large).

## Final SurvBoost configuration

| Setting | Value |
|---|---|
| Heads | 5 Weibull, 1 log-logistic, 1 log-normal, 5 generalized gamma |
| Boosting iterations | 250 |
| Maximum tree depth | 5 |
| Learning rate (ν) | 0.1 |
| Elastic-net weight (α) | 0.001 |
| L1 ratio (λ₁) | 0.5 |
| Parameter and head-weight activation | ReLU |
| Numerical safeguards | small offsets in logarithms and divisions; generalized gamma shape k/ρ clipped to [0.01, 100]; total hazard ≥ 10⁻⁸ |

`model.py` also supports `param_activation="softplus"` (with `param_floor=1e-3`), which was used only for the sensitivity analysis.

---

## Acknowledgements

SurvBoost builds on FPBoost by Archetti et al. ([paper](https://arxiv.org/abs/2409.13363), [code](https://github.com/archettialberto/fpboost)). The data come from the Surveillance, Epidemiology, and End Results (SEER) Program of the U.S. National Cancer Institute.

## Citation

```bibtex
@inproceedings{yadav2027survboost,
  title     = {SurvBoost: Survival Gradient Boosting for Oral Cancer Prognosis},
  author    = {Yadav, Billu Vamsi and Mathew, Rohan Thomas and Rajan, Jeny and V. A., Jisna},
  booktitle = {Proceedings of the International Conference on Computing and ARtificial Intelligence for E-health Systems (CARES 2027)},
  series    = {Lecture Notes in Electrical Engineering},
  publisher = {Springer},
  year      = {2027},
  note      = {to appear}
}
```

The DOI will be added once the proceedings are published.
