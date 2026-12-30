# Power BI import guide
Use Get Data → Text/CSV to import the CSVs in this directory. These are static
research exports, not live production data. Power BI Desktop is not included or
required for generation; no PBIX file is supplied.

Suggested report pages:
1. Portfolio: cards for customers, observed default rate, average predicted risk,
   review rate; bar chart of risk-band count; compare actual vs predicted default by risk band.
2. Model: table of metrics filtered to split=test and policy=0.5; ROC-AUC and PR-AUC
   comparison (average precision is the reported PR summary).
3. Cost: bar chart of cost by policy; show recall and review rate side-by-side.
4. Audit: compare groups using group_audit; inspect sample size, recall, precision, review rate.
5. Explainability: chart mean_abs_shap by feature for selected and XGBoost models separately (different output scales).

DAX measures (test_predictions table):
```
Customers = COUNTROWS(test_predictions)
Default Rate = AVERAGE(test_predictions[default])
Avg Predicted Risk = AVERAGE(test_predictions[default_probability])
Review Rate = AVERAGE(test_predictions[review_flag])
Cost Units = SUM(test_predictions[cost_units])
```
Risk bands are descriptive, not approval categories. Keep the metrics tables independent;
do not create a relationship based on their repeated policy or group labels.
