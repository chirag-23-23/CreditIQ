"""Row-wise, pre-outcome financial features; no target/ID/demographics."""
import numpy as np
import pandas as pd
from src.data import BASE, PAY, BILLS, PAYMENTS

def engineer(df):
    x = df.loc[:, BASE].astype(float).copy()
    if not np.isfinite(x.to_numpy()).all() or (x.LIMIT_BAL <= 0).any():
        raise ValueError("Financial inputs must be finite; credit limits must be positive")
    # Negative balances are retained in original amounts but treated as zero debt
    # for utilization and payment/bill ratio calculations.
    bill = x[BILLS].clip(lower=0)
    pay = x[PAYMENTS]
    status = x[PAY]
    x["utilization_recent"] = bill.iloc[:, 0] / x.LIMIT_BAL
    x["utilization_mean"] = bill.mean(axis=1) / x.LIMIT_BAL
    x["utilization_max"] = bill.max(axis=1) / x.LIMIT_BAL
    x["delinquent_months"] = (status > 0).sum(axis=1)
    x["max_delay"] = status.clip(lower=0).max(axis=1)
    x["mean_delay"] = status.clip(lower=0).mean(axis=1)
    x["bill_change"] = (bill.iloc[:, 0] - bill.iloc[:, -1]) / x.LIMIT_BAL
    # Payment 1 occurs in September, whereas bill 2 was issued in August.
    # Use matched prior-bill proxy for five available month pairs.
    prior_bills = bill.iloc[:, 1:].sum(axis=1)
    matched_payments = pay.iloc[:, :5].sum(axis=1)
    x["payment_to_prior_bill"] = matched_payments / prior_bills.where(prior_bills > 0, 1)
    x.loc[prior_bills == 0, "payment_to_prior_bill"] = 0
    x["no_prior_bill"] = (prior_bills == 0).astype(int)
    x["zero_payment_months"] = (pay == 0).sum(axis=1)
    return x
