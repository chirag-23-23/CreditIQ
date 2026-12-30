# CreditIQ: beginner-friendly implementation and interview guide

## 1. Acquisition and EDA
Run python -m src.eda. See notebooks/01_dataset_eda.ipynb. The workbook uses
a descriptive header row, so pandas reads header=1. Rename the target to default.
Each row is one account holder. ID is a row identifier, not a predictor.
There are 23 inputs and one binary target (1=default next month, 0=no default).
The dataset has 6,636 default observations (22.12%). A majority-only model
gets ~78% accuracy but catches no defaults.

### Data dictionary
| Fields | Meaning |
|---|---|
| LIMIT_BAL | Granted credit limit, NT dollars |
| SEX | Dataset code 1=male, 2=female; audit only |
| EDUCATION | 1=graduate school, 2=university, 3=high school, 4=other; additional codes 0,5,6 observed; excluded |
| MARRIAGE | 1=married, 2=single, 3=other; 0 observed; excluded |
| AGE | Age in years; audit only |
| PAY_0, PAY_2–PAY_6 | Repayment status, September through April; positive codes represent delay in months; -1 represents paid duly; 0 and -2 also occur, so retain as observed without forcing a definition |
| BILL_AMT1–6 | Monthly bill balances, September through April (NT dollars); negative credits may occur |
| PAY_AMT1–6 | Monthly payment amounts, September through April (NT dollars) |
| default | 1=next-month default, 0=non-default |

### Findings
- Train customers with zero delinquent months: 11.52% default.
- Customers with six delinquent months: 69.06% default.
- Lowest training credit-limit quartile: 32.15% default; highest: 14.18%. This is
  observational, not proof that increasing limits prevents default.
- No null cells or duplicate IDs; 35 duplicates when ID is removed.
- Financial profiles, not just IDs, are grouped in splits to reduce duplicate leakage.

## 2. Feature engineering
A feature is a numeric signal supplied to a model. We use 19 original financial
columns plus 10 features. Exclude ID, sex, education, marital status and age
to avoid direct demographic use; proxy bias can remain.

Example: credit limit NT$100,000 and recent bill NT$65,000.
Recent utilization = max(65,000, 0)/100,000 = 0.65 (65%).
If six payment status codes are [2,1,0,-1,0,0], delinquent_months=2,
maximum_delay=2 and mean positive-clipped delay=3/6=0.5.
Mean and max utilization summarize the six months. Bill change is
(recent positive bill - oldest positive bill)/limit. Zero-payment months counts
months with a zero payment. Payment-to-prior-bill uses the five available
payment/prior-statement pairs, a proxy not an exact repayment allocation.
When there is no prior positive bill, the ratio is set to zero and flagged.
Original negative bill amounts remain available to the model.

## 3. Training and evaluation
Train learns parameters; validation selects the model and threshold; test gives
an independent retrospective assessment. Approximately 60/20/20. Identical
financial input profiles share a fold. Cross-validation divides training into
three subsets and tests a grid of hyperparameters; it never accesses validation/test.
- Logistic regression learns weighted features, converts a score to probability
  via sigmoid. Scaling avoids large currency values dominating regularization.
- Decision tree splits by feature thresholds to form a series of rules; depth
  and minimum leaf size limit overfitting.
- Random Forest averages many randomized trees, reducing variance.
- XGBoost builds trees sequentially to improve loss, using regularization and
  subsampling.
- Dummy classifier predicts the training default prevalence for every record.
Calibration is sigmoid fitted on out-of-fold model scores, then the base model
is fitted on the entire training set. It does not make probabilities perfect.
ROC-AUC measures ordering (probability a random default ranks above a random
non-default, counting ties as half). AP summarizes precision-recall performance.
Brier = mean((probability-actual)^2), lower is better.
Accuracy=(TP+TN)/N; precision=TP/(TP+FP); recall=TP/(TP+FN);
F1=2*precision*recall/(precision+recall).

## 4. Decision cost
A threshold turns a probability into a review flag; a flag does not mean a denial.
Our assumed cost is 5*FN + 1*FP, in arbitrary units. Why? Missing a defaulter is
assumed to have greater downside than investigating a false alarm.
Validation chooses the threshold (~0.15084); the test is not used to choose it.
At threshold 0.5: TP=500, FN=826, FP=245, TN=4427. Cost=5*826+245=4375.
Optimized policy: TP=972, FN=354, FP=1511, TN=3161. Cost=5*354+1511=3281.
Relative cost reduction=(4375-3281)/4375=25.01%. The tradeoff is more
unnecessary reviews, lower precision and a much larger review workload.
No assumption that identified defaults are avoided. Actual business value
would require exposure, LGD, intervention efficacy, costs, and policy constraints.

## 5. Explainability and group audit
SHAP allocates a model prediction relative to a baseline across features.
Positive contributions increase the explained raw score. Negative contributions
decrease it. The selected Random Forest explanation is for the uncalibrated
default probability, and XGBoost SHAP is in raw log-odds; neither is a direct
decomposition of the sigmoid-calibrated score. See selected_shap_info.json,
local_shap_example.csv and figures. Features can be correlated; SHAP does not
establish causation. Group audit compares sex and age-band metrics; demographic
omission does not guarantee equal outcomes.

## 6. SQL and business intelligence
Run python -m src.sql_analysis. Queries demonstrate GROUP BY, conditional
aggregation via flags, CTEs and NTILE window functions. Import the CSVs in
powerbi into Power BI Desktop; refer to powerbi/README.md.

## 7. Interview questions
**Why not choose XGBoost?** The selection rule was highest validation ROC-AUC.
Random Forest won validation; test results are reported honestly, not used to reselect.

**Why not maximize accuracy?** Defaults are a minority. Majority-only accuracy is
high but useless for identifying default. Recall, precision and review cost matter.

**How did you prevent leakage?** Excluded target/ID, used only pre-outcome financial
history, grouped identical financial profiles, fitted scaling/calibration inside
training, chose the threshold on validation and evaluated on held-out test.

**How did you assess business value?** Compared fixed review policies using
explicit hypothetical false-negative and false-positive cost assumptions and
reported recall, precision and operational workload. No real savings are claimed.

**What would you improve?** Obtain newer temporal data, validate across periods
and institutions, assess decision policy constraints and fairness more deeply,
collect actual cost, exposure and intervention outcomes, monitor drift.

## 8. Resume (after you personally study and reproduce the project)
CreditIQ — Explainable ML for Credit Default Risk | Python, scikit-learn, XGBoost, SQL, SHAP, Streamlit
- Compared four calibrated classification models using 30,000 real credit-card
  records and 29 financial features; selected Random Forest via grouped validation,
  achieving 0.785 ROC-AUC on held-out data.
- Tuned a validation-based review threshold to achieve 73.3% default recall;
  lowered simulated misclassification cost by 25.0% against a 0.5 threshold
  under an explicit 5:1 error-cost assumption.
- Developed a Streamlit research dashboard, SQL analyses, SHAP explanations and
  Power BI-ready exports to communicate model performance, risk segments and review trade-offs.
