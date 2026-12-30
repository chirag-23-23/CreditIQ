import sqlite3
import pandas as pd
from src.data import ROOT,load_data,split_data

def run():
    train,_,_=split_data(load_data())
    with sqlite3.connect(":memory:") as conn:
        train.to_sql("training",conn,index=False)
        pred=pd.read_csv(ROOT/"powerbi/test_predictions.csv")
        pred.to_sql("predictions",conn,index=False)
        sql=(ROOT/"sql/analysis.sql").read_text()
        for i,q in enumerate(sql.split(";"),1):
            if q.strip() and any(not line.strip().startswith("--") and line.strip() for line in q.splitlines()):
                result=pd.read_sql_query(q,conn)
                result.to_csv(ROOT/f"reports/sql_query_{i}.csv",index=False)
                print(result.to_string(index=False))
if __name__=="__main__":
    run()
