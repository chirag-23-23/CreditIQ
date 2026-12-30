"""Dataset audit and EDA on training partition only."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from src.data import ROOT, TARGET, load_data, split_data, audit
from src.features import engineer

def run():
    df = load_data()
    train, val, test = split_data(df)
    out = ROOT/"reports"
    figdir = out/"figures"
    figdir.mkdir(parents=True, exist_ok=True)
    stats = audit(df)
    stats["split"] = {name: {"n":len(d), "defaults":int(d[TARGET].sum())} for name,d in [("train",train),("validation",val),("test",test)]}
    (out/"data_audit.json").write_text(json.dumps(stats,indent=2))
    x = engineer(train).assign(default=train[TARGET])
    x.describe().T.to_csv(out/"training_summary.csv")
    groups = x.groupby("delinquent_months").default.agg(["count","mean"]).rename(columns={"mean":"default_rate"})
    groups.to_csv(out/"delinquency_eda.csv")
    delay = train.groupby("PAY_0")[TARGET].agg(["count","mean"]).rename(columns={"mean":"default_rate"})
    delay.to_csv(out/"recent_delay_eda.csv")
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(6.4,4))
    counts = train[TARGET].value_counts().sort_index()
    ax.bar(["No default","Default"],counts,color=["#34677c","#c96547"])
    ax.bar_label(ax.containers[0],fmt="%d")
    ax.set(title="Training class distribution",ylabel="Customers")
    fig.tight_layout(); fig.savefig(figdir/"class_balance.png",dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,4))
    ax.bar(groups.index,groups.default_rate*100,color="#34677c")
    ax.set(title="Default rate by delinquent months (training)",xlabel="Months with positive payment-delay code",ylabel="Default rate (%)",ylim=(0,100))
    fig.tight_layout(); fig.savefig(figdir/"delinquency.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for label, color in [(0,"#34677c"),(1,"#c96547")]:
        ax.hist(x.loc[x.default==label,"utilization_recent"].clip(0,2),bins=40,density=True,alpha=.55,label=f"Default={label}",color=color)
    ax.set(title="Recent utilization by outcome (training)",xlabel="Utilization, clipped to 2 for display only",ylabel="Density")
    ax.legend(); fig.tight_layout(); fig.savefig(figdir/"utilization.png",dpi=150);plt.close(fig)
    print(json.dumps(stats,indent=2)); print(groups)
    return stats

if __name__ == "__main__":
    run()
