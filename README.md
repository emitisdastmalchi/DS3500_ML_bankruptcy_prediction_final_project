# Bankruptcy Risk Predictor (DS3500 Final Project)

A Streamlit + FastAPI application that predicts whether a US public company is at risk of going bankrupt within the next year, based on 9 financial ratios. The Streamlit interface sends HTTP requests to a FastAPI server, which runs a trained machine learning model and stores data in SQLite.

**Track:** ML Model Integration

## Team and features

| Member | Feature | Branch |
|---|---|---|
| Emitis | Feature 1: Bankruptcy prediction model and `/predict` endpoint | `feature/predict` |
| Sophia | Feature 2: Prediction history | `feature/history` |
| Risha | Feature 3: Model evaluation and explanation | `feature/model-eval` |
| Joshua | Feature 4: Company lookup and what-if simulator | `feature/whatif` |

## Setup

```bash
git clone https://github.com/emitisdastmalchi/DS3500_ML_bankruptcy_prediction_final_project.git
cd DS3500_ML_bankruptcy_prediction_final_project
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Data

The raw dataset is the [US Company Bankruptcy Prediction Dataset](https://www.kaggle.com/datasets/utkarshx27/american-companies-bankruptcy-prediction-dataset) from Kaggle, saved as `data/american_bankruptcy.csv` (78,682 rows of yearly financials, 1999–2018). It is included in the repo. To rebuild the cleaned data and model from scratch:

```bash
python prepare_data.py   # creates data/clean_companies.csv
python train_model.py    # creates models/model.joblib and data/test_set.csv
```

## Running the app

In one terminal:
```bash
source venv/bin/activate
uvicorn api.main:app --reload
```

In a second terminal:
```bash
source venv/bin/activate
streamlit run app/streamlit_app.py
```

API docs are available at http://127.0.0.1:8000/docs.

## Running tests

```bash
python -m pytest tests/ -v
```

---

## Feature 1: Bankruptcy Prediction Model and `/predict` Endpoint (Emitis)

**What it does:** the user enters a company's financial ratios in the Streamlit form and gets back a bankruptcy risk score and a risk level (low / medium / high).

### Data preparation (`prepare_data.py`)
- Converts the raw financial columns (X1–X18) into 9 ratios commonly used in bankruptcy research, including the 5 Altman Z-score components:

| Ratio | Formula |
|---|---|
| `debt_to_equity` | total liabilities / (total assets − total liabilities) |
| `liabilities_to_assets` | total liabilities / total assets |
| `current_ratio` | current assets / current liabilities |
| `working_capital_to_assets` | (current assets − current liabilities) / total assets |
| `roa` | net income / total assets |
| `ebit_to_assets` | EBIT / total assets |
| `retained_earnings_to_assets` | retained earnings / total assets |
| `market_value_to_liabilities` | market value / total liabilities |
| `sales_to_assets` | net sales / total assets |

- **Target:** `bankrupt_next_year` = 1 if the company failed and the row is its final year in the data, otherwise 0
- **Cleaning:** removes infinite and missing values from division by zero, and clips each ratio to its 1st–99th percentile to limit extreme outliers

### Model (`train_model.py`)
- Logistic regression with standardized inputs and `class_weight="balanced"`, because only 0.8% of rows are bankruptcies
- Train/test split **by company** (80/20), so the same company never appears in both sets
- Saved to `models/model.joblib`; the test set is saved to `data/test_set.csv` for evaluation (Feature 3)

**Results on the test set:**

| Metric | Value |
|---|---|
| ROC-AUC | 0.813 |
| Recall (bankrupt class) | 0.871 |
| Precision (bankrupt class) | 0.019 |
| PR-AUC | 0.030 (random baseline: 0.009) |

### API: `POST /predict`
- **Input:** JSON with the 9 ratios (all floats). Validated with Pydantic: missing fields or invalid values (for example a negative current ratio) return a `422` error
- **Output:** `{"probability": 0.47, "risk_level": "medium"}`
- **Risk levels:** low (< 0.4), medium (0.4–0.7), high (≥ 0.7)
- Returns `503` if the model file is missing

### Tests (`tests/test_predict.py`)
| Test | Checks |
|---|---|
| `test_valid_input_returns_probability` | valid input returns 200, a probability between 0 and 1, and a valid risk level |
| `test_missing_field_returns_422` | a request missing a field is rejected |
| `test_negative_current_ratio_returns_422` | an invalid value is rejected |
| `test_struggling_company_scores_higher_than_healthy` | a company with poor ratios scores higher than a typical company |

### Limitations
- **The score is a relative risk score, not a true probability.** Balanced class weights push scores upward, so a typical company scores around 47%
- **High recall, low precision:** the model catches most bankruptcies but also flags many healthy companies (many false alarms)
- Ratios come from annual filings, so they lag behind a company's real situation, and sudden events like fraud or lawsuits aren't captured
- The data covers US public companies from 1999–2018 only

---

<!-- Feature 2 (Sophia), Feature 3 (Risha), and Feature 4 (Joshua) sections go below -->
## Feature 2: Prediction History (Sophia)


**What it does:** every prediction made through `/predict` is saved to SQLite. The Prediction History page lets the user filter past predictions by risk level and date and see a table, a risk-level breakdown chart, and risk scores over time.

### Storage (`api/history_db.py`)
- Table `predictions` in `data/predictions.db` (created automatically on first use)
- Stores a timestamp (UTC), the 9 input ratios, the probability, and the risk level
- Queries use parameterized SQL (`?` placeholders) to avoid SQL injection

### API: `GET /history`
- **Optional filters:** `risk_level` (low / medium / high), `start_date`, `end_date` (YYYY-MM-DD), `limit` (1–500, default 50)
- **Output:** `{"count": 2, "predictions": [ ... ]}`, newest first
- Invalid filters (unknown risk level, limit out of range, start date after end date) return `422`

### Tests (`tests/test_history.py`)
| Test | Checks |
|---|---|
| `test_prediction_is_saved_to_history` | a prediction made through `/predict` appears in `/history` with matching values |
| `test_filter_by_risk_level` | the risk level filter returns only matching rows |
| `test_limit_returns_newest_first` | `limit` caps the results and the newest comes first |
| `test_invalid_risk_level_returns_422` | an unknown risk level is rejected |
| `test_start_after_end_returns_422` | an invalid date range is rejected |

Tests use a temporary database, so they never change real history data.

### Limitations
- History is stored locally, so each person running the app has their own history
- Dates are in UTC, which may differ from local time late in the day

