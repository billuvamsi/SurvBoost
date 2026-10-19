# SurvBoost REST API Reference

## Base URL

```
http://127.0.0.1:5000
```

---

## Endpoints

### `GET /`
Serves the clinical web interface (HTML page).

**Response:** `text/html` — the SurvBoost UI

---

### `GET /status`
Returns the model readiness state. The frontend polls this every 1.5 seconds on startup.

**Response:**

```json
{
  "status": "ready",
  "ready":  true,
  "error":  null
}
```

| Field | Type | Description |
|-------|------|-------------|
| `status` | `string` | `"loading"` \| `"ready"` \| `"error"` |
| `ready` | `boolean` | `true` once the model and SHAP explainer are initialised |
| `error` | `string \| null` | Error message if initialisation failed |

---

### `POST /predict`
Runs the SurvBoost model and SHAP explainer for one patient.

**Request Headers:**
```
Content-Type: application/json
```

**Request Body:**

```json
{
  "Age":            58,
  "Race":            0,
  "Sex":             0,
  "Marital status":  0,
  "Grade":           2,
  "T stage":         2,
  "N stage":         1,
  "M stage":         0,
  "Radiation":       1,
  "Surgery":         1
}
```

> **Note:** Field names with spaces (e.g. `"Marital status"`, `"T stage"`) are accepted. Underscore variants (`"Marital_status"`) also work. Missing fields default to `0`.

**Feature Value Reference:**

| Feature | Values |
|---------|--------|
| Age | Integer (1–100) |
| Race | 0=White, 1=Black, 2=Others |
| Sex | 0=Male, 1=Female |
| Marital status | 0=Married, 1=Single, 2=Divorced, 3=Widowed, 4=Separated |
| Grade | 1=Well diff., 2=Moderate, 3=Poorly, 4=Undifferentiated |
| T stage | 1=T1(≤2cm), 2=T2(2–4cm), 3=T3(>4cm), 4=T4a, 5=T4b |
| N stage | 0=N0, 1=N1, 2=N2a, 3=N2b, 4=N2c, 5=N3 |
| M stage | 0=M0 (none), 1=M1 (distant) |
| Radiation | 0=No, 1=Yes |
| Surgery | 0=No, 1=Yes |

**Response (200 OK):**

```json
{
  "prob_24m":       0.8884,
  "prob_pct":       "88.8%",
  "risk_label":     "Low Risk",
  "shap_values":    [-0.012, 0.034, 0.008, ...],
  "feature_names":  ["Age", "Race", "Sex", ...],
  "feature_values": [58, 0, 0, 0, 2, 2, 1, 0, 1, 1],
  "base_value":     0.7941,
  "waterfall_img":  "data:image/png;base64,iVBORw0KGgo..."
}
```

| Field | Type | Description |
|-------|------|-------------|
| `prob_24m` | `float` | P(survival > 24 months), in [0, 1] |
| `prob_pct` | `string` | Human-readable percentage |
| `risk_label` | `string` | `"Low Risk"` / `"Intermediate Risk"` / `"High Risk"` |
| `shap_values` | `array[float]` | SHAP contribution for each of the 10 features |
| `feature_names` | `array[string]` | Feature labels (always in fixed order) |
| `feature_values` | `array[float]` | Input values echoed back |
| `base_value` | `float` | Cohort baseline probability |
| `waterfall_img` | `string` | Base64-encoded PNG of the SHAP waterfall chart |

**Risk Stratification Thresholds:**

| Label | Condition |
|-------|-----------|
| Low Risk | `prob_24m ≥ 0.60` |
| Intermediate Risk | `0.35 ≤ prob_24m < 0.60` |
| High Risk | `prob_24m < 0.35` |

**Error Responses:**

| Code | Meaning |
|------|---------|
| `503` | Model is still initialising |
| `500` | Prediction or SHAP computation failed |

---

## Example — cURL

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 58, "Race": 0, "Sex": 0, "Marital status": 0,
    "Grade": 2, "T stage": 2, "N stage": 1, "M stage": 0,
    "Radiation": 1, "Surgery": 1
  }'
```

## Example — Python

```python
import requests

payload = {
    "Age": 58, "Race": 0, "Sex": 0, "Marital status": 0,
    "Grade": 2, "T stage": 2, "N stage": 1, "M stage": 0,
    "Radiation": 1, "Surgery": 1,
}
resp = requests.post("http://127.0.0.1:5000/predict", json=payload)
data = resp.json()

print(f"2-Year Survival: {data['prob_pct']}")
print(f"Risk:            {data['risk_label']}")
print(f"SHAP values:     {data['shap_values']}")
```
