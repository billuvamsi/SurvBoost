# SurvBoost 🧬

> **AI-Powered Two-Year Survival Prediction for Oral Cancer**

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-2.x-lightgrey?logo=flask)](https://flask.palletsprojects.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![SHAP](https://img.shields.io/badge/XAI-SHAP-orange)](https://shap.readthedocs.io)
[![Scikit-survival](https://img.shields.io/badge/scikit--survival-0.22%2B-blueviolet)](https://scikit-survival.readthedocs.io)

SurvBoost is a clinical decision support tool that predicts **two-year survival probability** for oral cancer patients using a novel **Fully Parametric Gradient Boosting** survival model, coupled with **SHAP-based Explainable AI (XAI)** to provide patient-level feature attributions. The system is served through a professional, browser-accessible web interface designed for oncology workflows.

---

## 📸 Interface Preview

![SurvBoost Interface](docs/assets/interface_preview.jpg)

---

## ✨ Features

- 🔬 **Fully Parametric Gradient Boosting** — Novel survival model composing Weibull, Log-Logistic, Log-Normal, and Generalised Gamma heads
- ⚡ **Fast Inference** — Two-year survival prediction in under 1 second
- 🧠 **SHAP Explainability** — Patient-level waterfall chart generated in ~3 seconds via optimised KernelExplainer
- 🩺 **Clinical Risk Stratification** — Low / Intermediate / High Risk badges with quantitative probability
- 💻 **Modern Web Interface** — Clean, responsive medical UI with horizontal feature grid (no scrolling)
- 📊 **10 Clinical Features** — Age, sex, race, marital status, tumour grade, TNM staging, radiation, surgery

---

## 🗂️ Repository Structure

```
SurvBoost/
├── app.py                      # Flask web application (main entry point)
├── model.py                    # SurvBoost core model class
├── config.py                   # Centralised configuration & constants
├── requirements.txt            # Python dependencies
├── setup.py                    # Package setup (optional)
├── .gitignore
├── LICENSE
│
├── templates/
│   └── index.html              # Clinical UI (HTML/CSS/JS)
│
├── static/
│   ├── hero_hospital.jpg       # Hero banner background
│   ├── oral_illustration.jpg   # Oral health awareness diagram
│   └── survival_stats.jpg      # Placeholder results card image
│
├── model_artifacts/
│   └── .gitkeep                # Directory placeholder (model file gitignored)
│
├── scripts/
│   └── train_and_save.py       # Train model + save artifact for deployment
│
├── tests/
│   ├── __init__.py
│   ├── test_model.py           # SurvBoost model unit tests
│   └── test_api.py             # Flask API endpoint tests
│
└── docs/
    ├── API.md                  # REST API reference
    └── INTERFACE.md            # Web interface user guide
```

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/billuvamsi/SurvBoost.git
cd SurvBoost
```

### 2. Create & Activate a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Quick Start

### Step 1 — Download the Pre-Trained Model Artifact

The trained model file is hosted on **GitHub Releases** (too large for Git):

1. Go to [Releases → Latest](https://github.com/billuvamsi/SurvBoost/releases/latest)
2. Download `fpboost_survival_model.joblib`
3. Place it in the `model_artifacts/` directory:

```
SurvBoost/
└── model_artifacts/
    └── fpboost_survival_model.joblib   ← place here
```

> **Alternatively**, train the model yourself (requires the dataset — see [Data Availability](#-data-availability)):
> ```bash
> python scripts/train_and_save.py
> ```

### Step 2 — Start the Server

```bash
python app.py
```

The server starts on **http://127.0.0.1:5000**

### Step 3 — Open the Interface

Open your browser and navigate to:

```
http://127.0.0.1:5000
```

The status indicator in the top-right turns **🟢 Model ready** within ~5 seconds of startup.

---

## 🩺 Using the Interface

1. **Set the age** using the interactive slider (1–100 years)
2. **Select values** for the 9 categorical clinical features from the horizontal dropdown grid:

| Row 1 | Row 2 |
|-------|-------|
| Race / Ethnicity | N Stage (Lymph Nodes) |
| Biological Sex | M Stage (Metastasis) |
| Marital Status | Radiation Therapy |
| Tumour Grade | Surgical Resection |
| T Stage | *(Predict Button)* |

3. Click **🔬 Predict Survival**
4. View the **2-year survival probability**, **risk stratification**, and **SHAP waterfall chart**

See [docs/INTERFACE.md](docs/INTERFACE.md) for full feature encoding reference.

---

## 🔌 API Reference

The Flask backend exposes three endpoints:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Serves the clinical UI |
| `/status` | GET | Model readiness check |
| `/predict` | POST | Run prediction + SHAP |

See [docs/API.md](docs/API.md) for full request/response schema.

---

## 🧪 Running Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Model unit tests only
python -m pytest tests/test_model.py -v

# API tests only
python -m pytest tests/test_api.py -v
```

---

## 📊 Model Architecture

SurvBoost is a **Fully Parametric Gradient Boosting** model for survival analysis:

| Component | Detail |
|-----------|--------|
| **Weibull Heads** | 5 (proportional hazards) |
| **Generalised Gamma Heads** | 5 (flexible shape) |
| **Log-Logistic Heads** | 1 (non-monotone hazard) |
| **Log-Normal Heads** | 1 (accelerated failure time) |
| **Estimators (Trees)** | 250 |
| **Learning Rate** | 0.1 |
| **Max Depth** | 5 |
| **Optimisation** | Negative log-likelihood + Elastic Net |

### Performance Metrics (Test Set)

| Metric | Value |
|--------|-------|
| **Concordance Index (C-Index)** | **0.7466** |
| **Integrated Brier Score (IBS)** | **0.1629** |

---

## 📋 Clinical Features

| Feature | Type | Encoding |
|---------|------|----------|
| Age at Diagnosis | Continuous | Years (1–100) |
| Race / Ethnicity | Categorical | 0=White, 1=Black, 2=Others |
| Biological Sex | Binary | 0=Male, 1=Female |
| Marital Status | Categorical | 0=Married, 1=Single, 2=Divorced, 3=Widowed, 4=Separated |
| Tumour Grade | Ordinal | 1=Well diff., 2=Moderate, 3=Poorly, 4=Undiff. |
| T Stage | Ordinal | 1=T1(≤2cm), 2=T2(2–4cm), 3=T3(>4cm), 4=T4a, 5=T4b |
| N Stage | Ordinal | 0=N0, 1=N1, 2=N2a, 3=N2b, 4=N2c, 5=N3 |
| M Stage | Binary | 0=M0 (none), 1=M1 (distant) |
| Radiation Therapy | Binary | 0=No, 1=Yes |
| Surgical Resection | Binary | 0=No, 1=Yes |

---

## 📦 GitHub Releases — Model Artifact

The pre-trained model is distributed via GitHub Releases to keep repository size small.

### Uploading a New Release (Maintainer Guide)

```bash
# 1. Train and save the model
python scripts/train_and_save.py

# 2. Create and push a Git tag
git tag v1.0.0
git push origin v1.0.0
```

Then on GitHub:
1. Navigate to **Releases → Draft a new release**
2. Select tag `v1.0.0`
3. Upload `model_artifacts/fpboost_survival_model.joblib` as a release asset
4. Set release title: `SurvBoost v1.0.0 — Model Artifact`
5. Publish release

Users can then download it directly from the Releases page or via:

```bash
# Using GitHub CLI
gh release download v1.0.0 --pattern "*.joblib" --dir model_artifacts/

# Using wget (replace URL with actual release asset URL)
wget -O model_artifacts/fpboost_survival_model.joblib \
  https://github.com/billuvamsi/SurvBoost/releases/download/v1.0.0/fpboost_survival_model.joblib
```

---

## 🗃️ Data Availability

The patient dataset used to train and evaluate SurvBoost is derived from the **SEER (Surveillance, Epidemiology, and End Results) Program** database. Due to patient privacy considerations, the dataset is not included in this repository.

**To request access to the processed dataset**, please contact:

> **Vamsi** — [github.com/billuvamsi](https://github.com/billuvamsi)

The raw SEER data is publicly available at: [seer.cancer.gov](https://seer.cancer.gov/)

---

## 📖 Citation

If you use SurvBoost in your research, please cite:

```bibtex
@software{survboost2026,
  author    = {Vamsi, B.},
  title     = {SurvBoost: AI-Powered Two-Year Survival Prediction for Oral Cancer},
  year      = {2026},
  publisher = {GitHub},
  url       = {https://github.com/billuvamsi/SurvBoost}
}
```

---

## ⚠️ Disclaimer

SurvBoost is a **research prototype** intended for academic and investigational use only. It is **not** a validated clinical diagnostic tool and must **not** be used as a substitute for professional clinical judgment, diagnosis, or treatment planning. All predictions should be interpreted by qualified healthcare professionals in conjunction with clinical examination and established guidelines.

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
