"""Explain selected model before sigmoid calibration; separate from XGBoost analysis."""
import json
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data import ROOT,load_data,split_data,SEED
from src.features import engineer

def run():
    train,_,test=split_data(load_data())
    x=engineer(test).sample(n=500,random_state=SEED)
    cal=joblib.load(ROOT/"models/selected.joblib")
    raw=cal.calibrated_classifiers_[0].estimator  # ensemble=False: one full-train estimator
    name=json.loads((ROOT/"reports/model_summary.json").read_text())["selected_model"]
    if name=="Logistic Regression":
        scaled=raw[0].transform(x)
        background=raw[0].transform(engineer(train).sample(n=200,random_state=SEED))
        vals=shap.LinearExplainer(raw[1],background)(scaled)
        vals.feature_names=list(x.columns)
        output="uncalibrated log-odds (standardized features)"
    else:
        vals=shap.TreeExplainer(raw)(x)
        if vals.values.ndim==3:
            vals=vals[:,:,1]
        output="uncalibrated class-1 probability" if name!="XGBoost" else "uncalibrated log-odds"
    imp=pd.DataFrame({"feature":x.columns,"mean_abs_shap":np.abs(vals.values).mean(axis=0)}).sort_values("mean_abs_shap",ascending=False)
    imp.to_csv(ROOT/"reports/selected_shap_importance.csv",index=False)
    imp.to_csv(ROOT/"powerbi/selected_shap_importance.csv",index=False)
    shap.plots.beeswarm(vals,max_display=12,show=False)
    plt.savefig(ROOT/"reports/figures/selected_shap.png",dpi=150,bbox_inches="tight");plt.close()
    # A single held-out example: deterministic first member of sample. No demographics.
    local=vals[0]
    pd.DataFrame({"feature":x.columns,"value":x.iloc[0].values,"shap_contribution":local.values}).to_csv(ROOT/"reports/local_shap_example.csv",index=False)
    raw_score=float(np.asarray(local.base_values).item()+local.values.sum())
    info={"model":name,"explained_output":output,"sample_size":len(x),
          "example_id":int(test.loc[x.index[0],"ID"]),"base_value":float(np.asarray(local.base_values).item()),
          "sum_contributions_plus_base":raw_score,"calibrated_probability":float(cal.predict_proba(x.iloc[[0]])[0,1])}
    (ROOT/"reports/selected_shap_info.json").write_text(json.dumps(info,indent=2))
    shap.plots.waterfall(local,max_display=12,show=False)
    plt.savefig(ROOT/"reports/figures/local_shap_example.png",dpi=150,bbox_inches="tight");plt.close()
    print(info)

if __name__=="__main__":run()
