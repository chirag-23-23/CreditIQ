"""Acquire and validate the original UCI workbook; produce a deterministic split."""
from pathlib import Path
import hashlib
import json
import urllib.request
import zipfile
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/default of credit card clients.xls"
URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
TARGET = "default"
SEED = 42
PAY = ["PAY_0"] + [f"PAY_{i}" for i in range(2, 7)]
BILLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYMENTS = [f"PAY_AMT{i}" for i in range(1, 7)]
BASE = ["LIMIT_BAL"] + PAY + BILLS + PAYMENTS
DEMOGRAPHICS = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]

def load_data():
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        archive = RAW.parent / "uci.zip"
        urllib.request.urlretrieve(URL, archive)
        with zipfile.ZipFile(archive) as z:
            RAW.write_bytes(z.read(RAW.name))
    df = pd.read_excel(RAW, header=1).rename(columns={"default payment next month": TARGET})
    expected = {"ID", TARGET, *BASE, *DEMOGRAPHICS}
    if len(df) != 30000 or set(df.columns) != expected:
        raise ValueError("Unexpected UCI workbook schema or size")
    if not df.ID.is_unique or set(df[TARGET]) != {0, 1} or df.isna().any().any():
        raise ValueError("Unexpected IDs, labels or missing values")
    if (df.LIMIT_BAL <= 0).any():
        raise ValueError("Nonpositive credit limit")
    return df

def split_data(df):
    groups = pd.util.hash_pandas_object(df[BASE], index=False)
    folds = [idx for _,idx in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(df, df[TARGET], groups)]
    train = df.iloc[__import__("numpy").concatenate(folds[:3])]
    val, test = df.iloc[folds[3]], df.iloc[folds[4]]
    assert not (set(train.ID) & set(val.ID) or set(train.ID) & set(test.ID) or set(val.ID) & set(test.ID))
    fingerprints = [set(pd.util.hash_pandas_object(d[BASE],index=False)) for d in (train,val,test)]
    assert not (fingerprints[0]&fingerprints[1] or fingerprints[0]&fingerprints[2] or fingerprints[1]&fingerprints[2])
    return train, val, test

def audit(df):
    return {
        "rows": len(df), "columns": len(df.columns), "missing_cells": int(df.isna().sum().sum()),
        "duplicate_ids": int(df.ID.duplicated().sum()),
        "duplicate_records_excluding_id": int(df.drop(columns="ID").duplicated().sum()),
        "defaults": int(df[TARGET].sum()), "non_defaults": int((df[TARGET]==0).sum()),
        "default_rate": float(df[TARGET].mean()),
        "sha256": hashlib.sha256(RAW.read_bytes()).hexdigest(),
        "education_codes": {str(k):int(v) for k,v in df.EDUCATION.value_counts().sort_index().items()},
        "marriage_codes": {str(k):int(v) for k,v in df.MARRIAGE.value_counts().sort_index().items()},
        "repayment_codes": {str(k):int(v) for k,v in df.PAY_0.value_counts().sort_index().items()},
    }

if __name__ == "__main__":
    print(json.dumps(audit(load_data()), indent=2))
