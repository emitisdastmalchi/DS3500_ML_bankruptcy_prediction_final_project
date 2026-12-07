# Bankruptcy Risk Predictor (DS3500 Final Project)

A Streamlit + FastAPI application that predicts whether a US public company is at risk of going bankrupt within the next year, based on 9 financial ratios. The Streamlit interface sends HTTP requests to a FastAPI server, which runs a trained machine learning model and stores data in SQLite.

**Track:** ML Model Integration

## Team and features

| Member | Feature | Branch |
|---|---|---|
| Emitis | Feature 1: Bankruptcy prediction model and `/predict` endpoint | `feature/predict` |
| Sophia | Feature 2: Prediction history | `feature/history` |
| Risha | Feature 3: Model evaluation and explanation | `feature/model-evaluation` |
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

---

## Feature 3: Model Evaluation and Explanation (Risha)

**What it does:** the Model Evaluation page shows how accurate the model is and why it predicts what it does. It compares Feature 1's logistic regression with a random forest and two simple baselines, all scored on the same held-out test companies.

### Models compared (`evaluate_models.py`)

| Model | What it is |
|---|---|
| Never bankrupt | Baseline that always predicts "alive". Very high accuracy, but catches no bankruptcies |
| Altman Z-score | Textbook baseline built from 5 of our ratios (`1.2*WC/TA + 1.4*RE/TA + 3.3*EBIT/TA + 0.6*MV/TL + 1.0*S/TA`); flags a company when Z < 1.81 |
| Logistic regression | Feature 1's `models/model.joblib` |
| Random forest | 100 trees, max depth 8, `class_weight="balanced_subsample"`, trained on the same training companies as Feature 1 |

- **Same split as Feature 1:** the script re-creates the 80/20 split by company and stops with an error if `data/test_set.csv` doesn't match, so no model is scored on companies it trained on
- **Metrics:** accuracy, precision, recall, F1, ROC-AUC, PR-AUC and the confusion matrix. Predictions use a cutoff of 0.5 for both ML models
- **Explanation:** permutation importance (how much PR-AUC drops when one ratio is shuffled) for both ML models, plus the logistic regression coefficients (inputs are standardized, so they are comparable)

To (re)create the evaluation files, run from the project root:

```bash
python evaluate_models.py   # creates models/rf_model.joblib and models/metrics.json
```

**Results on the test set** (15,694 company-years from 1,795 companies, 139 bankruptcies = 0.9%):

| Model | Accuracy | Precision | Recall | ROC-AUC | PR-AUC | Bankruptcies caught | False alarms |
|---|---|---|---|---|---|---|---|
| Never bankrupt | 0.991 | 0.000 | 0.000 | 0.500 | 0.009 | 0 of 139 | 0 |
| Altman Z-score | 0.634 | 0.019 | 0.777 | 0.775 | 0.023 | 108 of 139 | 5,708 |
| Logistic regression | 0.611 | 0.019 | 0.871 | 0.813 | 0.030 | 121 of 139 | 6,086 |
| Random forest | 0.920 | 0.063 | 0.576 | 0.877 | 0.072 | 80 of 139 | 1,191 |

- **Accuracy is misleading:** "never bankrupt" has the best accuracy (99.1%) and finds nothing
- **Both ML models beat the Altman Z-score on ROC-AUC and PR-AUC**, so the learned models rank risk better than the textbook formula
- **The random forest ranks companies best** (highest ROC-AUC and PR-AUC) and raises about 5x fewer false alarms, but at the 0.5 cutoff it catches fewer bankruptcies (57.6% vs 87.1%). The logistic regression catches the most but flags far more healthy companies. Which is better depends on whether missing a bankruptcy or a false alarm is more costly
- **Most important ratio:** market value / total liabilities for the random forest; current ratio and market value / liabilities for the logistic regression

### API
- `GET /model/metrics`: test set summary and all metrics for every model
- `GET /explain`: feature importances for both ML models and the logistic regression coefficients. Optional `?model=random_forest` or `?model=logistic_regression` returns one model; an unknown model returns `422`
- Both return `503` if `models/metrics.json` is missing or unreadable

### Caching
The API keeps the parsed `models/metrics.json` in memory so repeated requests don't re-read the file. The cache is keyed on the file's modified time: when `evaluate_models.py` writes a new `metrics.json`, the next request notices the change and reloads it, with no server restart.

### Streamlit page (`app/pages/3_Model_Evaluation.py`)
Test set summary, model comparison table and bar chart (pick any metric), confusion matrix for a chosen model, feature-importance chart, logistic regression coefficients, and a limitations note.

### Tests (`tests/test_model_eval.py`)
| Test | Checks |
|---|---|
| `test_metrics_have_expected_keys` | `/model/metrics` returns all four models with every metric |
| `test_explain_returns_importances` | `/explain` returns importances for both models and can filter to one |
| `test_explain_unknown_model_returns_422` | an unknown model name is rejected |
| `test_missing_metrics_file_returns_503` | a missing metrics file gives a clear error |
| `test_cache_reloads_when_file_changes` | changing the file invalidates the cache |
| `test_altman_z_scores_healthy_above_distressed` | the Z-score gives the expected value and ordering |
| `test_never_bankrupt_baseline_has_zero_recall_but_high_accuracy` | the baseline metrics and confusion matrix are correct |
| `test_trained_models_beat_baselines` | using the real `metrics.json`, both ML models beat random guessing (PR-AUC) and the "never bankrupt" baseline (recall) |

### Limitations
- One train/test split, and few bankruptcies in the test set, so precision and PR-AUC are noisy
- The same 0.5 cutoff is used for every model, which is not necessarily the best cutoff for each
- Permutation importance can split credit between correlated ratios, and the same overlap can make a logistic regression coefficient look backwards (for example, working capital / assets shows as raising risk because it overlaps with the current ratio)
- The Altman Z-score was designed in 1968 for manufacturers, so it is only a rough baseline

---

## Feature 4: Company Lookup and What-If Simulator (Joshua)

**What it does:** the user looks up a company from the dataset, sees how its bankruptcy risk score changed year by year, then moves sliders to change its ratios and sees how the risk would change. For example: "if this company's current ratio had been at the dataset median, would it still have been high risk?"

### Storage (`api/companies_db.py`)
- Table `companies` in `data/companies.db`: one row per company per year (8,971 companies, 78,680 company-years), with the 9 ratios and `bankrupt_next_year`
- Built automatically from `data/clean_companies.csv` on first use (well under a second), and rebuilt when the CSV changes (for example after re-running `prepare_data.py`)
- Queries use parameterized SQL. Search matches the `_` in names like `C_12` literally (in SQL `LIKE` it would otherwise be a wildcard)

### API
- `GET /companies`: search companies. Optional `search` (part of the name, case-insensitive), `bankrupt_only` (true/false), `limit` (1–500, default 50). Results are in natural order (C_2 before C_10)
  - **Output:** `{"count": 1, "companies": [{"company_name": "C_7064", "first_year": 2004, "last_year": 2010, "num_years": 7, "went_bankrupt": true}]}`
- `GET /companies/{name}`: every year of one company with the model's risk score for that year. Unknown company returns `404`
- `POST /companies/{name}/whatif`: rescore one year with some ratios changed
  - **Input:** `{"year": 2010, "changes": {"current_ratio": 1.9}}` (any subset of the 9 ratios)
  - **Output:** the original and adjusted ratios, `original` and `adjusted` scores (`{"probability": ..., "risk_level": ...}`), and `change` (adjusted minus original)
  - Changed ratios are validated with the same rules as `/predict`: a negative current ratio, an unknown ratio name, or a value that is not a finite number returns `422`. Unknown company or a year the company has no data for returns `404`
  - **What-if scores are not saved to prediction history**, so moving sliders does not fill up Feature 2's history
- All three return `503` if the company data or the model file is missing

### Streamlit page (`app/pages/4_Company_What_If.py`)
- Search box and "only companies that went bankrupt" filter, then pick a company
- Summary (years of data, outcome, latest risk score) and a **risk score over time** chart with the 40% / 70% risk-level cutoffs. The what-if score is drawn on the same chart
- Pick a year, then use the sliders (current ratio, market value / liabilities, ROA, debt/equity up front; the other 5 in an expander). Each slider starts at the company's actual value; its help text shows the dataset median
- Shows the actual vs what-if score, the risk level of each, and which ratios were changed. **Reset** puts every slider back; **Save this scenario** sends it to `/predict`, which stores it in Prediction History (Feature 2)
- The page reads an optional `API_URL` environment variable (default `http://127.0.0.1:8000`) in case port 8000 is taken: `API_URL=http://127.0.0.1:8001 streamlit run app/streamlit_app.py`

**Try it:** search `C_7064` (went bankrupt after 2010). Its 2010 risk score is 76% (high). Move the current ratio from 0.07 to the dataset median of 1.90 and the score drops to 64% (medium). `C_6991` shows the model's risk score climbing steadily from 0% in 2000 to 99% in 2008, the year before it went bankrupt.

### Tests (`tests/test_whatif.py`)
| Test | Checks |
|---|---|
| `test_unknown_company_returns_404` | an unknown company is rejected by both the lookup and what-if endpoints |
| `test_company_lookup_returns_years_and_scores` | a known company returns its years in order, the outcome, and a valid score for each year |
| `test_search_matches_names_literally_in_natural_order` | search is case-insensitive, treats `_` literally, and sorts C_1 before C_10 |
| `test_bankrupt_only_filter` | the filter returns only companies that went bankrupt, with the right summary |
| `test_changing_input_changes_prediction` | changing ratios changes the score in the expected direction and only the changed ratios differ |
| `test_no_changes_scores_the_same_as_predict` | with no changes, the what-if score matches `/predict` for the same ratios |
| `test_whatif_does_not_save_to_history` | lookups and what-ifs never write to prediction history |
| `test_unknown_year_returns_404` | a year the company has no data for is rejected, and the error lists the available years |
| `test_invalid_whatif_request_returns_422` | negative current ratio, unknown ratio, NaN, Infinity, extra fields, and a missing year are rejected |
| `test_reloads_when_csv_changes` | the companies table picks up changes to the CSV |
| `test_missing_company_data_returns_503` | a missing CSV gives a clear error |

Tests use a small temporary CSV and temporary databases, so they never change real data.

### Limitations
- **Ratios move together in real life** (taking on debt changes debt/equity *and* liabilities/assets), but each slider changes one ratio on its own, so some combinations are unrealistic
- **The model is a logistic regression,** so each slider moves the risk in one direction only, and two directions look backwards: higher debt/equity slightly *lowers* the score (negative equity, the real red flag, gives a negative debt/equity), and higher working capital / assets raises it because it overlaps with the current ratio. The current ratio and market value / liabilities have the biggest effect
- The score is a relative risk score, not a true probability (see Feature 1), so the size of the change is more meaningful than the exact number
- Company names are anonymized in the dataset, so companies can't be looked up by their real names
