"""Tune, calibrate, validate and evaluate a reproducible credit review model."""
import json
import platform
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
    precision_score, recall_score, f1_score, confusion_matrix, brier_score_loss,
    roc_curve, precision_recall_curve)
from xgboost import XGBClassifier
from src.data import ROOT, BASE, TARGET, SEED, load_data, split_data
from src.features import engineer
from src.eda import run as run_eda

FN_COST, FP_COST = 5, 1  # abstract cost units; not real currency or savings

def metrics(y, p, threshold=.5):
    label = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, label, labels=[0,1]).ravel()
    return dict(roc_auc=roc_auc_score(y,p), average_precision=average_precision_score(y,p),
        brier=brier_score_loss(y,p), accuracy=accuracy_score(y,label),
        precision=precision_score(y,label,zero_division=0), recall=recall_score(y,label,zero_division=0),
        f1=f1_score(y,label,zero_division=0), threshold=threshold,
        tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),review_rate=float(label.mean()),
        cost=int(FN_COST*fn+FP_COST*fp))

def choose_threshold(y,p):
    thresholds=np.r_[0,np.unique(p),np.nextafter(1.,2.)]
    # Vectorized sorting: number of positives and negatives below each cutoff.
    idx=np.argsort(p); sorted_p=p[idx]; sorted_y=np.asarray(y)[idx]
    below=np.searchsorted(sorted_p, thresholds, side="left")
    pos=np.r_[0,np.cumsum(sorted_y)][below]; neg=below-pos
    costs=FN_COST*pos + FP_COST*((len(y)-np.sum(y))-neg)
    # prefer greater threshold if tied (fewer reviews)
    return float(thresholds[np.flatnonzero(costs==costs.min())[-1]])

def run():
    run_eda()
    df=load_data(); train,val,test=split_data(df)
    xt,xv,xs=map(engineer,[train,val,test])
    yt,yv,ys=[d[TARGET] for d in [train,val,test]]
    groups=pd.util.hash_pandas_object(train[BASE],index=False)
    folds=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED).split(xt,yt,groups))
    candidates={
      "Logistic Regression":(make_pipeline(StandardScaler(),LogisticRegression(max_iter=1500,random_state=SEED)),{"logisticregression__C":[.1,1,10]}),
      "Decision Tree":(DecisionTreeClassifier(random_state=SEED),{"max_depth":[3,5,8],"min_samples_leaf":[50,150]}),
      "Random Forest":(RandomForestClassifier(n_estimators=150,random_state=SEED,n_jobs=2),{"max_depth":[6,12],"min_samples_leaf":[10,40]}),
      "XGBoost":(XGBClassifier(n_estimators=250,learning_rate=.05,subsample=.85,colsample_bytree=.85,eval_metric="logloss",random_state=SEED,n_jobs=2),{"max_depth":[3,5],"min_child_weight":[5,15]})
    }
    rows=[]; models={}; fitted={}; results={}; tune=[]
    dummy=DummyClassifier(strategy="prior").fit(xt,yt)
    models["Prior baseline"]=dummy
    for name,(model,grid) in candidates.items():
        search=GridSearchCV(model,grid,scoring="roc_auc",cv=folds,n_jobs=1,refit=True)
        search.fit(xt,yt)
        fitted[name]=search.best_estimator_
        tune.append({"model":name,"best_cv_auc":search.best_score_,"parameters":json.dumps(search.best_params_)})
        # Out-of-fold sigmoid calibration; all calibration fits stay inside training.
        cal=CalibratedClassifierCV(search.best_estimator_,method="sigmoid",cv=folds,ensemble=False)
        cal.fit(xt,yt)
        models[name]=cal
        print(name,search.best_score_,search.best_params_,flush=True)
    for name,model in models.items():
        pv=model.predict_proba(xv)[:,1]
        results[name]=metrics(yv,pv)
    winner=max(candidates,key=lambda n:results[n]["roc_auc"])
    threshold=choose_threshold(yv,models[winner].predict_proba(xv)[:,1])
    print("Selected",winner,"threshold",threshold,flush=True)
    ptest={}
    for name,model in models.items():
        for part,d,y,x in [("validation",val,yv,xv),("test",test,ys,xs)]:
            p=model.predict_proba(x)[:,1]
            rows.append(dict(model=name,split=part,policy="0.5",**metrics(y,p)))
            if part=="test": ptest[name]=p
    best=models[winner]
    p=ptest[winner]; decision=p>=threshold
    rows.append(dict(model=winner,split="test",policy="validation_cost_optimized",**metrics(ys,p,threshold)))
    rows.append(dict(model=winner,split="validation",policy="validation_cost_optimized",**metrics(yv,best.predict_proba(xv)[:,1],threshold)))
    report=ROOT/"reports"; report.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(report/"model_metrics.csv",index=False)
    pd.DataFrame(tune).to_csv(report/"model_tuning.csv",index=False)
    comparison=[]
    for name,cutoff in [("Review none",np.nextafter(1.,2.)),("Review everyone",0.),("Standard threshold",.5),("Optimized threshold",threshold)]:
        m=metrics(ys,p,cutoff); comparison.append({"policy":name,**m})
    pd.DataFrame(comparison).to_csv(report/"cost_comparison.csv",index=False)
    metadata={"selected_model":winner,"threshold":threshold,"fn_cost":FN_COST,"fp_cost":FP_COST,"seed":SEED,
              "selection":"Highest validation ROC-AUC; threshold minimizes validation cost",
              "test_metrics":metrics(ys,p,threshold),"validation_metrics":metrics(yv,best.predict_proba(xv)[:,1],threshold),
              "python":platform.python_version(),"feature_names":list(xt.columns),"data_scope":"Historical Taiwan credit card customers, educational use only"}
    (report/"model_summary.json").write_text(json.dumps(metadata,indent=2))
    (ROOT/"models").mkdir(exist_ok=True)
    joblib.dump(best,ROOT/"models/selected.joblib",compress=3)
    joblib.dump(fitted["XGBoost"],ROOT/"models/xgboost_uncalibrated.joblib",compress=3)
    # Keep held-out customer IDs and outcomes solely for retrospective analysis.
    pred=test[["ID",TARGET,"LIMIT_BAL","SEX","AGE"]].copy()
    pred["default_probability"]=p
    pred["review_flag"]=decision.astype(int)
    pred["risk_band"]=pd.cut(p,[-np.inf,.1,.3,np.inf],labels=["Low (<10%)","Medium (10–30%)","High (≥30%)"],right=False).astype(str)
    pred["cost_units"]=np.where((ys==1)&(~decision),FN_COST,np.where((ys==0)&decision,FP_COST,0))
    pred["age_band"]=pd.cut(pred.AGE,[0,29,39,49,59,200],labels=["≤29","30–39","40–49","50–59","60+"]).astype(str)
    pred.to_csv(ROOT/"powerbi/test_predictions.csv",index=False)
    # Audit sex groups without letting demographics enter the model.
    audit=[]
    for field in ["SEX","age_band"]:
        for group,g in pred.groupby(field):
            if g[TARGET].nunique()<2: continue
            audit.append(dict(attribute=field,group=group,n=len(g),default_rate=g[TARGET].mean(),
                **metrics(g[TARGET],g.default_probability.to_numpy(),threshold)))
    pd.DataFrame(audit).to_csv(report/"group_audit.csv",index=False)
    # Uncalibrated XGBoost SHAP values: explanatory model only, not calibrated probability.
    import shap
    explainer=shap.TreeExplainer(fitted["XGBoost"])
    sample=xs.sample(n=min(1000,len(xs)),random_state=SEED)
    values=explainer(sample)
    importance=pd.DataFrame({"feature":sample.columns,"mean_abs_shap":np.abs(values.values).mean(axis=0)}).sort_values("mean_abs_shap",ascending=False)
    importance.to_csv(report/"xgboost_shap_importance.csv",index=False)
    shap.plots.beeswarm(values,max_display=12,show=False)
    plt.gcf().tight_layout();plt.savefig(report/"figures/shap_beeswarm.png",dpi=150,bbox_inches="tight");plt.close()
    plt.style.use("seaborn-v0_8-whitegrid")
    fig,axes=plt.subplots(1,2,figsize=(11,4.8))
    for name,probs in ptest.items():
        fpr,tpr,_=roc_curve(ys,probs); pre,rec,_=precision_recall_curve(ys,probs)
        axes[0].plot(fpr,tpr,label=f"{name} ({roc_auc_score(ys,probs):.3f})")
        axes[1].plot(rec,pre,label=f"{name} ({average_precision_score(ys,probs):.3f})")
    axes[0].set(xlabel="False positive rate",ylabel="True positive rate",title="Held-out ROC")
    axes[1].set(xlabel="Recall",ylabel="Precision",title="Held-out precision–recall")
    for ax in axes: ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(report/"figures/model_comparison.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,5))
    obs,mean=calibration_curve(ys,p,n_bins=10,strategy="quantile")
    ax.plot(mean,obs,"o-",label=winner);ax.plot([0,1],[0,1],"--",label="Ideal")
    ax.set(xlabel="Mean predicted probability",ylabel="Observed default fraction",title="Held-out calibration");ax.legend()
    fig.tight_layout();fig.savefig(report/"figures/calibration.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    c=pd.DataFrame(comparison)
    ax.barh(c.policy,c.cost,color="#34677c");ax.bar_label(ax.containers[0],padding=2);ax.set(xlabel="Assumed cost units",title="Held-out policy comparison")
    fig.tight_layout();fig.savefig(report/"figures/cost_comparison.png",dpi=150);plt.close(fig)
    for file in ["model_metrics.csv","cost_comparison.csv","group_audit.csv","xgboost_shap_importance.csv"]:
        (ROOT/"powerbi"/file).write_bytes((report/file).read_bytes())
    from src.explain import run as explain_selected
    explain_selected()
    print(json.dumps(metadata,indent=2))
    print(pd.DataFrame(comparison)[["policy","cost","review_rate","recall","precision"]].to_string(index=False))

if __name__=="__main__":
    run()
