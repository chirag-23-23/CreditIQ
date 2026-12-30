# CreditIQ | Explainable Credit Default Risk
[![Live Demo](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://creditiq-3z2scbhhg4elnn3hwtx5yf.streamlit.app/)

An end-to-end educational machine learning project measuring next-month default risk
for existing credit card customers. It combines financial feature engineering,
group-aware validation, calibrated classification, decision-cost simulation,
explainability, SQL, and a Streamlit research dashboard.

## Results (actual run)
| Model | Test ROC-AUC | Average precision | Accuracy | Recall at 0.5 |
|---|---:|---:|---:|---:|
| Prior baseline | .5000 | .2211 | 77.89% | 0.00% |
| Logistic Regression | .7588 | .5090 | 81.16% | 29.34% |
| Decision Tree | .7737 | .5385 | 82.01% | 33.86% |
| Random Forest | .7848 | .5689 | 82.14% | 37.71% |
| XGBoost | .7876 | .5699 | 82.19% | 36.88% |

Random Forest was selected **on validation ROC-AUC (.7841)**, not on test results.
XGBoost's slightly higher test AUC is reported without changing the selection.
The test set contains 5,998 customers. A validation-selected threshold of ~0.15084
identified 972 of 1,326 actual defaults (73.30% recall; 39.15% precision) while
flagging 2,483 customers (41.40%). Accuracy at this threshold is 68.91%.

Assuming a missed default costs 5 abstract units and an unnecessary review costs 1,
the held-out classification cost fell from 4,375 units at threshold 0.5 to 3,281
units (25.01% reduction). These are hypothetical error costs, not realized savings.
Reviewing everyone costs 4,672 units; reviewing nobody costs 6,630 units.
A review flag is **not** a lending decision and does not guarantee prevention of default.

![Model comparison](reports/figures/model_comparison.png)
![Cost comparison](reports/figures/cost_comparison.png)

## Run locally
Python 3.12 recommended. From the project root:
```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.data
python -m src.eda
python -m src.train
python -m src.sql_analysis
python -m unittest discover -s tests -v
streamlit run app.py
```
The original workbook is included; if removed, src.data downloads it from the
official UCI archive. The bundle contains the model files and results generated
with the pinned environment. Git ignores model binaries to keep repository size
small; recreate them with the training command. Never load untrusted joblib
files. Notebook users can open the three .ipynb files with Jupyter or VS Code.
The environment includes the notebook kernel; install JupyterLab separately if desired.

## Design
- 30,000 records and 23 original features; 19 behavioral/financial fields used,
  10 row-wise derived features. ID and four demographic fields excluded from model input.
- All rows retained: 35 repeated records excluding ID exist. Groups with identical
  financial profiles kept together across train/validation/test and CV folds.
- Approximately 60/20/20 partitions: 18,002 / 6,000 / 5,998, seed 42.
- EDA relationships evaluated on training data. Financial data includes negative
  bill balances, preserved in original fields; clipped only for derived debt ratios.
- Three-fold grouped, stratified grid search using ROC-AUC; logistic features scaled.
  Sigmoid calibration uses out-of-fold estimates within the training partition.
  Candidate hyperparameters selected using the same CV partitions; external
  validation and test prevent the CV estimate from being treated as independent.
- Best calibrated candidate selected by validation AUC; threshold selected only
  on validation error costs. All four models evaluated on untouched test data.
- SHAP for the selected base model's uncalibrated class-1 score and the XGBoost
  comparator's raw log-odds; separate from calibrated probabilities, not causal.
- Demographic performance audit by dataset sex code and age band, not a fairness certification.
- Test outputs exported for Power BI. Public deployment is supplied.

## Repository layout
- `data/raw/`: original UCI workbook
- `src/`: acquisition, validation, EDA, features, training, explainability and SQL runner
- `notebooks/`: guided, executable notebooks with captured results
- `sql/`: five business-analysis SQL queries
- `reports/`: actual metrics, validation policy, data audit and plots
- `powerbi/`: CSV tables, import instructions and DAX examples
- `models/`: locally generated artifacts
- `app.py`: Streamlit research dashboard, CSV scoring and retrospective cost explorer
- `tests/`: reproducibility and correctness checks
- `LEARNING_GUIDE.md`: data dictionary, interview walkthrough and limitations

## Data and attribution
Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C55S3H.
Source: https://archive.ics.uci.edu/dataset/350/defaultofcreditcardclients
Original and derived dataset tables: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
The input workbook is unmodified; derived outputs involve grouped splitting,
feature engineering, statistical summaries and scoring.
SHA-256 of original workbook: 30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933.

## Limitations
Data is historical, from Taiwan in 2005, and has only one prediction horizon.
Random grouped splits are not temporal or external validation. Class imbalance,
sample selection, drift, proxy discrimination and probability calibration
uncertainty limit generalization. No real lending policy, exposure, loss given
default, intervention efficacy or commercial cost has been established.
The assumed 5:1 error cost is an illustrative proxy. No autonomous decisions,
credit eligibility judgments, or use on real personal financial data.
