@echo off
REM Reproduces all results of the camera-ready paper (run from the repository root).
REM Total run time on a 4-core laptop: roughly 6-8 hours.
set DATA=%1
if "%DATA%"=="" set DATA=data\Dataset_with_encodings.csv
set LOKY_MAX_CPU_COUNT=4
set TQDM_DISABLE=1


REM Table 1 (cohort characteristics)
python experiments\cohort_table.py "%DATA%" || exit /b 1

REM Tables 2 and 4: distribution screening, 5x3 CV and held-out test for all 11 models
python experiments\survboost_revision_experiments.py --data "%DATA%" --out results\main --repeats 3 --n-boot 1000 || exit /b 1

REM Table 5 and SHAP stability: equal-budget ablation (12 heads per configuration)
python experiments\survboost_revision_experiments.py --data "%DATA%" --out results\ablation --skip-cv --skip-test --ablation --shap-stability || exit /b 1

REM Table 4 "+ recalibration" row and Fig. 4: 24-month recalibration
python experiments\recalibrate.py --data "%DATA%" --out results\recalibration --n-boot 1000 || exit /b 1

REM Sensitivity analysis: elastic-net alpha = 0.01 vs 0.001 on the same folds
python experiments\survboost_revision_experiments.py --data "%DATA%" --out results\sensitivity_alpha --alpha 0.01 --l1-ratio 0.5 --repeats 3 --skip-test --models "SurvBoost (ReLU, paper)" || exit /b 1
python experiments\compare_alpha.py --old results\main\cv_folds.csv --new results\sensitivity_alpha\cv_folds.csv --out results\sensitivity_alpha || exit /b 1

echo.
echo All experiments finished. Results are in the results folder.
pause
