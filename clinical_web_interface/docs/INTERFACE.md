# SurvBoost Interface — User Guide

## Overview

SurvBoost provides a browser-based clinical decision support interface for predicting two-year survival in oral cancer patients. This guide explains how to use the interface step by step.

---

## Accessing the Interface

After starting the server (`python app.py`), open:

```
http://127.0.0.1:5000
```

---

## Status Indicator

The top-right corner shows the model status:

| Indicator | Meaning |
|-----------|---------|
| 🟡 `Loading model…` | Server is initialising (~5 seconds) |
| 🟢 `Model ready` | Ready to accept predictions |
| 🔴 `Error` | Initialisation failed (check terminal for details) |

Wait for **🟢 Model ready** before submitting predictions.

---

## Step 1 — Set Patient Age

Use the **Age at Diagnosis** slider to set the patient's age.

- Range: **1 – 100 years**
- The current value is displayed in a blue badge above the slider

---

## Step 2 — Select Clinical Features

Nine categorical features are displayed in a **compact 2-row horizontal grid**.

### Row 1 (left to right)

| Feature | Encoding |
|---------|----------|
| **Race / Ethnicity** | 0 = White, 1 = Black, 2 = Others |
| **Biological Sex** | 0 = Male, 1 = Female |
| **Marital Status** | 0 = Married, 1 = Single, 2 = Divorced, 3 = Widowed, 4 = Separated |
| **Tumour Grade** | 1 = Well differentiated, 2 = Moderately diff., 3 = Poorly diff., 4 = Undifferentiated |
| **T Stage** | 1 = T1 (≤ 2 cm), 2 = T2 (2–4 cm), 3 = T3 (> 4 cm), 4 = T4a, 5 = T4b |

### Row 2 (left to right)

| Feature | Encoding |
|---------|----------|
| **N Stage** | 0 = N0, 1 = N1, 2 = N2a, 3 = N2b, 4 = N2c, 5 = N3 |
| **M Stage** | 0 = M0 (no distant metastasis), 1 = M1 (distant metastasis) |
| **Radiation Therapy** | 0 = No, 1 = Yes |
| **Surgical Resection** | 0 = No, 1 = Yes |

Each dropdown shows an **encoding reference tag** below it for quick reference.

---

## Step 3 — Run Prediction

Click the **🔬 Predict Survival** button.

> Expect a response within **3–5 seconds** (SHAP computation takes ~3 sec).

---

## Step 4 — Interpret Results

### Survival Probability Gauge

An animated circular gauge shows the predicted **P(Survival > 24 months)**:

| Colour | Probability | Risk Label |
|--------|-------------|------------|
| 🟢 Green | ≥ 60% | **Low Risk** |
| 🟠 Amber | 35 – 59% | **Intermediate Risk** |
| 🔴 Red | < 35% | **High Risk** |

### SHAP Waterfall Chart

The SHAP waterfall chart shows the contribution of each feature to the final prediction relative to the **cohort baseline probability**.

- 🟩 **Green bars** — feature *increases* the predicted survival probability
- 🟥 **Red bars** — feature *decreases* the predicted survival probability
- Features are ordered by magnitude (largest impact at the top)

The chart title shows:
- `Predicted P(T > 24m)` — the model's output for this patient
- `Cohort Baseline` — the average survival probability across training patients

---

## Important Notice

> ⚠️ **Research Prototype Only**
>
> SurvBoost is an academic research tool and is **not** a validated clinical diagnostic device.
> All predictions must be interpreted by qualified clinical professionals.
> Do not use this tool as a substitute for clinical examination, established guidelines, or professional judgement.
