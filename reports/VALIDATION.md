# Verification
- Official UCI workbook downloaded and its SHA-256 recorded.
- Four pipeline unit tests passed: dataset, split, features, threshold.
- Model artifact checked against its held-out predictions and stored metrics.
- Streamlit AppTest startup passed with all four tabs and no exceptions; not deployed.
- Notebook cell code executed in Python, with actual outputs embedded, and the
  notebook JSON validated. The native Jupyter kernel could not start in the
  restricted execution environment; open and rerun locally in VS Code/Jupyter.
- SQL queries executed against the training partition and held-out predictions.
- No native Power BI PBIX created; the six CSV tables and import guide are supplied.
