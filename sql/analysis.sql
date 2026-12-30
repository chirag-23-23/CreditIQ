-- SQLite: python -m src.sql_analysis runs and exports these queries.
-- Query 1: overall historical training default rate.
SELECT COUNT(*) AS customers, SUM("default") AS defaults,
       ROUND(AVG("default")*100,2) AS default_pct FROM training;

-- Query 2: risk by observed recent repayment status.
SELECT PAY_0 AS recent_repayment_status, COUNT(*) AS customers,
       ROUND(AVG("default")*100,2) AS default_pct
FROM training GROUP BY PAY_0 ORDER BY PAY_0;

-- Query 3: risk by historical credit limit quartiles.
WITH limits AS (
 SELECT "default", NTILE(4) OVER (ORDER BY LIMIT_BAL,ID) AS quartile FROM training
)
SELECT quartile, COUNT(*) AS customers, ROUND(AVG("default")*100,2) AS default_pct
FROM limits GROUP BY quartile ORDER BY quartile;

-- Query 4: retrospective held-out risk segmentation.
SELECT risk_band, COUNT(*) AS customers,
       ROUND(AVG(default_probability)*100,2) AS avg_predicted_pct,
       ROUND(AVG("default")*100,2) AS actual_default_pct
FROM predictions GROUP BY risk_band ORDER BY avg_predicted_pct;

-- Query 5: review effectiveness at fixed validation-selected threshold.
SELECT review_flag, COUNT(*) AS customers, SUM("default") AS actual_defaults,
       SUM(cost_units) AS cost_units
FROM predictions GROUP BY review_flag ORDER BY review_flag;
