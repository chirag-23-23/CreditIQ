"""CreditIQ: portfolio risk research workspace. Run from repository root."""
from html import escape
import json

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.data import BASE, ROOT
from src.features import engineer

st.set_page_config(page_title="CreditIQ | Risk Intelligence", page_icon="📊", layout="wide",
                   initial_sidebar_state="expanded")

NAVY = "#153146"
TEAL = "#147D80"
BLUE = "#4776CA"
AMBER = "#D49A43"
RED = "#C65E53"
MUTED = "#667B8A"
GRID = "#E4EBEF"
INK = "#203B4D"
BANDS = ["Low (<10%)", "Medium (10–30%)", "High (≥30%)"]
BAND_COLORS = ["#3A9C85", "#D9A44C", "#D46A60"]
CSS = """
<style>
:root { --ink:#203B4D; --sub:#647988; --teal:#147D80; --line:#DFE8ED; --paper:#FFFFFF; }
.stApp { background:#F3F6F8; }
[data-testid="stMainBlockContainer"] {
    max-width: 1600px;
    padding: 5rem 2.3rem 2.5rem;
}
[data-testid="stHeader"] {background:rgba(243,246,248,.94);}
[data-testid="stSidebar"] {background:#152D3D; border-right:0;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {color:#E4EFF3;}
[data-testid="stSidebar"] [data-testid="stRadio"] label {color:#D9E5EA;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:.45rem;}
[data-testid="stSidebar"] [role="radiogroup"] > label {padding:.65rem .65rem;border-radius:9px;transition:background .15s;}
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {background:#225163;}
[data-testid="stSidebar"] [role="radiogroup"] > label:hover {background:#214354;}
[data-testid="stSidebar"] [data-testid="stSidebarHeader"] button {color:#E4EFF3;}
.ciq-brand {display:flex;align-items:center;gap:12px;margin:10px 0 31px;}
.ciq-logo {width:44px;height:44px;border-radius:13px;background:#188989;color:white;display:grid;place-items:center;font-weight:800;font-size:19px;letter-spacing:-1px;}
.ciq-brand-name {color:#F5FAFB;font-weight:750;font-size:23px;letter-spacing:-1px;line-height:1.05;}
.ciq-brand-sub {color:#B6CDD5;font-size:11px;margin-top:7px;letter-spacing:.8px;text-transform:uppercase;}
.ciq-sideinfo {border-top:1px solid #3A5461;margin-top:24px;padding-top:18px;color:#AFCCD0;font-size:12px;line-height:1.6;}
.ciq-hero {display:flex;align-items:flex-end;justify-content:space-between;gap:16px;margin:0 0 20px;}
.ciq-hero h1 {font-size:clamp(26px,3vw,37px);letter-spacing:-1.4px;line-height:1.12;color:#183449;padding:0;margin:0;}
.ciq-hero p {font-size:14px;color:#647988;margin:8px 0 0;line-height:1.5;}
.ciq-context {text-align:right;font-size:11px;color:#526979;line-height:1.6;white-space:nowrap;}
.ciq-context strong {display:block;color:#147D80;font-size:13px;}
.ciq-kpis {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin:0 0 16px;}
.ciq-kpis.compact {grid-template-columns:repeat(2,minmax(0,1fr));}
.ciq-kpi {min-width:0;background:white;border:1px solid #E0E9EE;border-radius:13px;padding:16px 17px 15px;box-shadow:0 3px 12px #27435b08;position:relative;overflow:hidden;}
.ciq-kpi:before {content:"";display:block;width:34px;height:3px;background:var(--accent);position:absolute;top:0;left:17px;border-radius:0 0 3px 3px;}
.ciq-kpi-label {font-weight:600;color:#617887;font-size:12px;line-height:1.3;min-height:16px;}
.ciq-kpi-value {font-weight:750;color:#19394E;font-size:clamp(24px,2.2vw,33px);letter-spacing:-1.2px;line-height:1.25;margin-top:7px;overflow-wrap:anywhere;font-variant-numeric:tabular-nums;}
.ciq-kpi-foot {color:#6C818E;font-size:11px;margin-top:6px;line-height:1.35;}
.ciq-panel-title {font-size:16px;color:#233E51;font-weight:700;letter-spacing:-.25px;line-height:1.25;margin:0 0 4px;}
.ciq-panel-sub {font-size:12px;color:#69808F;line-height:1.4;margin:0 0 8px;}
.ciq-note {border-left:3px solid #188989;background:#EAF3F2;padding:12px 14px;border-radius:0 8px 8px 0;color:#305865;font-size:13px;line-height:1.5;margin:4px 0;}
.ciq-note b {color:#163C48;}
.ciq-legend {display:flex;flex-wrap:wrap;gap:10px 16px;margin:0;justify-content:center;font-size:12px;color:#47606F;}
.ciq-legend i {display:inline-block;width:9px;height:9px;border-radius:3px;margin-right:5px;}
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stVerticalBlock"][data-test-scroll-behavior="normal"] > div[style*="border"] {border-radius:14px;}
[data-testid="stVerticalBlockBorderWrapper"] {background:#FFFFFF;border-color:#DFE8ED;box-shadow:0 2px 8px #27435b05;}
[data-testid="stDataFrame"] {border-radius:9px;}
.stButton button,.stDownloadButton button {border-radius:8px;font-weight:600;}
[data-testid="stWidgetLabel"] p {font-weight:550;}
.stCaption {color:#657B89;}
@media(max-width:1100px) {.ciq-kpis {grid-template-columns:repeat(2,minmax(0,1fr));} .ciq-hero {align-items:flex-start;} }
@media(max-width:620px) {[data-testid="stMainBlockContainer"]{padding:4.5rem .85rem 1.2rem;} .ciq-hero {display:block;} .ciq-context {text-align:left;margin-top:10px;} .ciq-kpis{gap:8px;} .ciq-kpi{padding:13px 11px;}.ciq-kpi-value{font-size:24px;}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

@st.cache_data
def read_csv(name):
    return pd.read_csv(ROOT / name)

@st.cache_data
def read_json(name):
    return json.loads((ROOT / name).read_text())

@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models/selected.joblib")

if not (ROOT / "reports/model_summary.json").exists():
    st.error("Model reports are missing. Run `python -m src.train` from the project root.")
    st.stop()

meta = read_json("reports/model_summary.json")
audit = read_json("reports/data_audit.json")
test = read_csv("powerbi/test_predictions.csv")
summary = meta["test_metrics"]
threshold = float(meta["threshold"])
winner = meta["selected_model"]

with st.sidebar:
    st.markdown('<div class="ciq-brand"><div class="ciq-logo">CQ</div><div><div class="ciq-brand-name">CreditIQ</div><div class="ciq-brand-sub">Risk intelligence</div></div></div>', unsafe_allow_html=True)
    page = st.radio("Navigation", ["Portfolio overview", "Model performance", "Explainability", "Cost simulator", "Batch scoring"],
                    label_visibility="collapsed", key="nav")
    st.markdown(
        f'<div class="ciq-sideinfo"><b>Research dataset</b><br>UCI Credit Card Clients<br>Taiwan · 2005<br><br>'
        f'<b>Selected model</b><br>{escape(winner)}<br>Validation cutoff {threshold:.2%}<br><br>'
        'Historical research only. Not for actual lending decisions.</div>', unsafe_allow_html=True)

def header(title, subtitle, context="Held-out test portfolio"):
    st.markdown(f'<div class="ciq-hero"><div><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>'
                f'<div class="ciq-context"><strong>{escape(context)}</strong>UCI data · 2005 · NT$</div></div>',
                unsafe_allow_html=True)

def kpis(items, compact=False):
    blocks = []
    for label, value, detail, color in items:
        blocks.append(f'<div class="ciq-kpi" style="--accent:{color}"><div class="ciq-kpi-label">{escape(str(label))}</div>'
                      f'<div class="ciq-kpi-value">{escape(str(value))}</div><div class="ciq-kpi-foot">{escape(str(detail))}</div></div>')
    st.markdown('<div class="ciq-kpis' + (' compact' if compact else '') + '">' + "".join(blocks) + '</div>', unsafe_allow_html=True)

def panel(title, subtitle=""):
    st.markdown(f'<div class="ciq-panel-title">{escape(title)}</div><div class="ciq-panel-sub">{escape(subtitle)}</div>', unsafe_allow_html=True)

def note(title, text):
    st.markdown(f'<div class="ciq-note"><b>{escape(title)}</b> {escape(text)}</div>', unsafe_allow_html=True)

def style(chart, height=235):
    return (chart.properties(height=height)
            .configure_view(stroke=None)
            .configure_axis(labelColor=MUTED, titleColor=INK, gridColor=GRID, gridOpacity=.85,
                            domain=False, tickColor=GRID, labelFontSize=11, titleFontSize=11,
                            titlePadding=8, labelPadding=6)
            .configure_legend(labelColor=INK, titleColor=INK, labelFontSize=11, titleFontSize=11, orient="bottom")
            .configure(background="#FFFFFF", font="sans-serif"))

def show(chart, height=235):
    st.altair_chart(style(chart, height), width="stretch", theme=None)

def rate(value):
    return f"{value:.1%}"

def band_table(df):
    return (df.groupby("risk_band", observed=True).agg(customers=("ID", "size"),
            observed_default=("default", "mean"), predicted_default=("default_probability", "mean"))
            .reindex(BANDS).reset_index())

def histogram(df):
    # Aggregate before passing to Altair: avoids row-limit and keeps 0-100% visible.
    bins = np.linspace(0, 1, 21)
    rows = []
    for outcome, group in df.groupby("default"):
        counts, _ = np.histogram(group.default_probability, bins=bins)
        rows.extend({"start":float(bins[i]),"end":float(bins[i+1]),"count":int(n),
                     "Outcome":"Default" if outcome else "No default"} for i,n in enumerate(counts))
    bars = alt.Chart(pd.DataFrame(rows)).mark_bar().encode(
        x=alt.X("start:Q", title="Predicted default probability", scale=alt.Scale(domain=[0,1]), axis=alt.Axis(format="%")),
        x2="end:Q", y=alt.Y("count:Q", title="Customers", stack="zero"),
        color=alt.Color("Outcome:N", scale=alt.Scale(domain=["No default","Default"],range=[TEAL,RED]),title=None),
        tooltip=[alt.Tooltip("start:Q",format=".0%",title="Bin start"),alt.Tooltip("end:Q",format=".0%",title="Bin end"),"Outcome:N","count:Q"])
    rule=alt.Chart(pd.DataFrame({"cutoff":[threshold]})).mark_rule(color=NAVY,strokeDash=[5,4],strokeWidth=2).encode(
        x="cutoff:Q",tooltip=[alt.Tooltip("cutoff:Q",format=".2%",title="Validation cutoff")])
    return bars+rule

def count_donut(g):
    chart=alt.Chart(g).mark_arc(innerRadius=62,outerRadius=91,cornerRadius=3,padAngle=.025).encode(
        theta=alt.Theta("customers:Q"),color=alt.Color("risk_band:N",scale=alt.Scale(domain=BANDS,range=BAND_COLORS),legend=None),
        order=alt.Order("risk_band:N",sort="ascending"),
        tooltip=[alt.Tooltip("risk_band:N",title="Risk band"),alt.Tooltip("customers:Q",format=",")])
    center=alt.Chart(pd.DataFrame({"label":[f"{int(g.customers.sum()):,}"]})).mark_text(fontSize=29,fontWeight=700,color=NAVY).encode(text="label:N")
    sub=alt.Chart(pd.DataFrame({"label":["customers"]})).mark_text(dy=25,fontSize=11,color=MUTED).encode(text="label:N")
    return chart+center+sub

def band_legend(g):
    labels = ["Low", "Medium", "High"]
    html = "".join(f'<span><i style="background:{c}"></i>{label} {n:,}</span>' for label,c,n in zip(labels,BAND_COLORS,g.customers.astype(int)))
    st.markdown(f'<div class="ciq-legend">{html}</div>',unsafe_allow_html=True)

def metrics_config(fields):
    return {f: st.column_config.NumberColumn(f.replace("_"," ").title(), format="percent" if f in ["accuracy","precision","recall","review_rate","default_rate","observed_default","predicted_default","f1"] else "%.3f") for f in fields}

def bar_horizontal(df, y, x, x_title, color=TEAL, label_format=".2f", height=215, sort="-x"):
    base=alt.Chart(df).encode(y=alt.Y(f"{y}:N",sort=sort,title=None,axis=alt.Axis(labelLimit=180)),x=alt.X(f"{x}:Q",title=x_title),
                             tooltip=[alt.Tooltip(f"{y}:N"),alt.Tooltip(f"{x}:Q",format=label_format)])
    return base.mark_bar(color=color,cornerRadiusEnd=4,size=17)

def policy_stats(cutoff, fn_cost, fp_cost):
    flag = test.default_probability >= cutoff
    actual = test.default.eq(1)
    tp = int((flag & actual).sum())
    fn = int((~flag & actual).sum())
    fp = int((flag & ~actual).sum())
    tn = int((~flag & ~actual).sum())
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, recall=tp/(tp+fn) if tp+fn else 0,
                precision=tp/(tp+fp) if tp+fp else 0, review_rate=float(flag.mean()),cost=fn*fn_cost+fp*fp_cost)

if page == "Portfolio overview":
    header("Portfolio overview", "Credit default risk, segmentation and review workload in one place.")
    kpis([
        ("Historical customers", f"{audit['rows']:,}",f"{len(test):,} in held-out test",TEAL),
        ("Observed default rate",rate(test.default.mean()),f"{int(test.default.sum()):,} test defaults",RED),
        ("Model ROC-AUC",f"{summary['roc_auc']:.3f}",f"{winner} · validation selected",BLUE),
        ("Review workload",rate(summary["review_rate"]),f"Recall {rate(summary['recall'])} at {threshold:.2%} cutoff",AMBER),
    ])
    left,right=st.columns([1.65,1],gap="medium")
    g=band_table(test)
    with left:
        with st.container(border=True):
            panel("Predicted risk distribution","Actual outcomes by estimated probability · dashed line marks validation cutoff")
            show(histogram(test),235)
    with right:
        with st.container(border=True):
            panel("Risk segments","Descriptive bands across the held-out portfolio")
            show(count_donut(g),215)
            band_legend(g)
    left,right=st.columns([1.65,1],gap="medium")
    with left:
        with st.container(border=True):
            panel("Observed vs. predicted default","How closely modeled risk tracks observed outcomes by segment")
            long=g.melt(id_vars=["risk_band","customers"],value_vars=["observed_default","predicted_default"],var_name="Metric",value_name="Rate")
            long["Metric"]=long.Metric.map({"observed_default":"Observed","predicted_default":"Predicted"})
            chart=alt.Chart(long).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("risk_band:N",sort=BANDS,title=None,axis=alt.Axis(labelAngle=0,labelLimit=110)),
                xOffset="Metric:N",y=alt.Y("Rate:Q",title="Default rate",axis=alt.Axis(format="%"),scale=alt.Scale(domain=[0,.7])),
                color=alt.Color("Metric:N",scale=alt.Scale(domain=["Observed","Predicted"],range=[NAVY,TEAL]),title=None),
                tooltip=["risk_band:N","Metric:N",alt.Tooltip("Rate:Q",format=".1%"),"customers:Q"])
            show(chart,205)
    with right:
        with st.container(border=True):
            panel("Review outcomes","Fixed validation-selected threshold")
            breakdown=pd.DataFrame({"Outcome":["Defaults identified","Defaults missed","Unnecessary reviews","Correctly unflagged"],
                                    "Customers":[summary["tp"],summary["fn"],summary["fp"],summary["tn"]]})
            base=alt.Chart(breakdown).mark_bar(cornerRadiusEnd=3,size=17).encode(
                y=alt.Y("Outcome:N",sort=None,title=None,axis=alt.Axis(labelLimit=175)),
                x=alt.X("Customers:Q",title="Customers"),
                color=alt.Color("Outcome:N",scale=alt.Scale(domain=breakdown.Outcome.tolist(),range=[TEAL,RED,AMBER,"#95ADBC"]),legend=None),
                tooltip=["Outcome:N","Customers:Q"])
            show(base,205)
    note("Decision context:",f"The review threshold identifies {summary['tp']:,} of {summary['tp']+summary['fn']:,} defaults. "
         f"Precision is {rate(summary['precision'])}; a review flag is not a loan decision.")
    with st.expander("Segment details and training evidence"):
        st.dataframe(g, hide_index=True,width="stretch",column_config={
            "risk_band":"Risk segment","customers":st.column_config.NumberColumn("Customers",format="%d"),
            **metrics_config(["observed_default","predicted_default"])})
        delay=read_csv("reports/delinquency_eda.csv")
        panel("Historical delinquency patterns","Training data only")
        show(alt.Chart(delay).mark_bar(color=TEAL,cornerRadiusTopLeft=4,cornerRadiusTopRight=4).encode(
            x=alt.X("delinquent_months:O",title="Delinquent months"),y=alt.Y("default_rate:Q",title="Observed default rate",axis=alt.Axis(format="%")),
            tooltip=["delinquent_months:O",alt.Tooltip("default_rate:Q",format=".1%"),"count:Q"]),180)

elif page == "Model performance":
    header("Model performance", "Compare classifiers, inspect errors and monitor model calibration.")
    kpis([("ROC-AUC",f"{summary['roc_auc']:.3f}","Held-out ranking quality",TEAL),
          ("Average precision",f"{summary['average_precision']:.3f}","Precision–recall summary",BLUE),
          ("Recall",rate(summary["recall"]),"At optimized cutoff",TEAL),
          ("Precision",rate(summary["precision"]),"At optimized cutoff",AMBER)])
    metrics=read_csv("reports/model_metrics.csv")
    m=metrics.loc[(metrics.split=="test") & (metrics.policy.astype(str)=="0.5")].copy()
    l,r=st.columns([1.5,1],gap="medium")
    with l:
        with st.container(border=True):
            panel("Classifier benchmark","Test ROC-AUC and average precision · selected using validation, not test")
            melted=m.melt(id_vars="model",value_vars=["roc_auc","average_precision"],var_name="metric",value_name="score")
            melted["metric"]=melted.metric.map({"roc_auc":"ROC-AUC","average_precision":"Average precision"})
            c=alt.Chart(melted).mark_bar(cornerRadiusEnd=3,size=12).encode(y=alt.Y("model:N",sort=m.model.tolist(),title=None),
                yOffset="metric:N",x=alt.X("score:Q",title="Score",scale=alt.Scale(domain=[0,1])),
                color=alt.Color("metric:N",scale=alt.Scale(domain=["ROC-AUC","Average precision"],range=[TEAL,"#9CADCE"]),title=None),
                tooltip=["model:N","metric:N",alt.Tooltip("score:Q",format=".3f")])
            show(c,248)
    with r:
        with st.container(border=True):
            panel("Confusion matrix",f"{winner} · validation cutoff {threshold:.2%}")
            matrix=pd.DataFrame({"Actual":["No default","No default","Default","Default"],"Prediction":["Unflagged","Review","Unflagged","Review"],
                                 "Customers":[summary["tn"],summary["fp"],summary["fn"],summary["tp"]]})
            b=alt.Chart(matrix).encode(x=alt.X("Prediction:N",sort=["Unflagged","Review"],title="Predicted review status",axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Actual:N",sort=["No default","Default"],title="Actual outcome"),tooltip=["Actual:N","Prediction:N","Customers:Q"])
            rect=b.mark_rect(cornerRadius=5).encode(color=alt.Color("Customers:Q",scale=alt.Scale(range=["#E7F2F0",TEAL]),legend=None))
            text=b.mark_text(fontSize=20,fontWeight=700).encode(text=alt.Text("Customers:Q",format=","),color=alt.condition(alt.datum.Customers>2000,alt.value("white"),alt.value(NAVY)))
            show(rect+text,248)
    with st.container(border=True):
        panel("Model curves","Independent held-out evaluation")
        a,b=st.columns([1.65,1],gap="medium")
        with a: st.image(str(ROOT/"reports/figures/model_comparison.png"),width="stretch")
        with b: st.image(str(ROOT/"reports/figures/calibration.png"),width="stretch")
    with st.expander("Full model scorecard and demographic audit",expanded=False):
        st.dataframe(m[["model","roc_auc","average_precision","brier","accuracy","precision","recall","f1"]],
                     hide_index=True,width="stretch",column_config=metrics_config(["roc_auc","average_precision","brier","accuracy","precision","recall","f1"]))
        st.dataframe(read_csv("reports/group_audit.csv")[["attribute","group","n","default_rate","recall","precision","review_rate"]],
                     hide_index=True,width="stretch",column_config=metrics_config(["default_rate","recall","precision","review_rate"]))
        st.caption("Group gaps may persist through proxy features. Omitting demographics does not establish fairness.")

elif page == "Explainability":
    header("Explainability", "Understand which financial signals influence model scores and why.", "SHAP research")
    info=read_json("reports/selected_shap_info.json")
    imp=read_csv("reports/selected_shap_importance.csv")
    top=imp.iloc[0].feature
    kpis([("Explained model",winner,"Uncalibrated base model",TEAL),
          ("Features",str(len(meta["feature_names"])),"19 original + 10 engineered",BLUE),
          ("SHAP sample",f"{info['sample_size']:,}","Held-out observations",TEAL),
          ("Top driver",top,"Highest mean absolute SHAP",AMBER)])
    a,b=st.columns([1,1.2],gap="medium")
    with a:
        with st.container(border=True):
            panel("Global feature importance","Selected model · mean absolute SHAP magnitude")
            show(bar_horizontal(imp.head(10),"feature","mean_abs_shap","Mean |SHAP|",label_format=".4f"),320)
    with b:
        with st.container(border=True):
            panel("Feature impact distribution","Selected model · direction and spread of SHAP values")
            st.image(str(ROOT/"reports/figures/selected_shap.png"),width="stretch")
    a,b=st.columns([1.25,1],gap="medium")
    with a:
        with st.container(border=True):
            panel("Individual explanation",f"Historical example #{info['example_id']} · signed top contributions")
            local=read_csv("reports/local_shap_example.csv")
            local=local.assign(abs_value=local.shap_contribution.abs()).nlargest(10,"abs_value")
            c=alt.Chart(local).mark_bar(cornerRadiusEnd=3,size=17).encode(
                y=alt.Y("feature:N",sort=local.feature.tolist(),title=None),
                x=alt.X("shap_contribution:Q",title="Contribution to uncalibrated score"),
                color=alt.condition(alt.datum.shap_contribution>0,alt.value(RED),alt.value(TEAL)),
                tooltip=["feature:N",alt.Tooltip("value:Q",format=".3f"),alt.Tooltip("shap_contribution:Q",format=".4f")])
            show(c,300)
    with b:
        with st.container(border=True):
            panel("Score breakdown","Base value + all feature contributions (before calibration)")
            for label,val in [("Base score",info["base_value"]),("Raw explained score",info["sum_contributions_plus_base"]),("Calibrated probability",info["calibrated_probability"])]:
                st.metric(label,f"{val:.2%}",border=True)
            st.caption("The calibrated probability differs from the raw explained score. Red contributions increase raw risk; teal contributions decrease it.")
    with st.expander("XGBoost comparator and original SHAP waterfall"):
        a,b=st.columns(2)
        with a:
            st.image(str(ROOT/"reports/figures/shap_beeswarm.png"),width="stretch")
            st.caption("XGBoost SHAP values use raw log-odds; not directly comparable with Random Forest probabilities.")
        with b: st.image(str(ROOT/"reports/figures/local_shap_example.png"),width="stretch")
    note("Interpretation limit:","SHAP explains model associations, not causal effects or real-world creditworthiness.")

elif page == "Cost simulator":
    header("Cost simulator", "Explore the trade-off between missed defaults and review workload.", "Retrospective scenario")
    l,r=st.columns([1,2.15],gap="medium")
    with l:
        with st.container(border=True):
            panel("Scenario settings","Adjust hypothetical error costs and threshold.")
            fn_cost=st.number_input("Missed default cost",min_value=1.0,max_value=100.0,value=float(meta["fn_cost"]),step=1.0)
            fp_cost=st.number_input("Unnecessary review cost",min_value=0.0,max_value=100.0,value=float(meta["fp_cost"]),step=1.0)
            cutoff=st.slider("Review threshold",0.0,1.0,float(round(threshold,4)),.001,format="%.3f")
            st.caption(f"Validation-selected threshold: {threshold:.2%}. Scenario changes do not retrain or reselect the model.")
    current=policy_stats(cutoff,fn_cost,fp_cost)
    standard=policy_stats(.5,fn_cost,fp_cost)
    with r:
        with st.container(border=True):
            panel("Scenario results","Held-out customers under the selected assumptions")
            kpis([("Total cost",f"{current['cost']:,.0f}","Abstract units",TEAL),
                  ("Recall",rate(current["recall"]),f"{current['tp']:,} defaults found",BLUE),
                  ("Review rate",rate(current["review_rate"]),f"{current['tp']+current['fp']:,} flagged",AMBER),
                  ("Missed defaults",f"{current['fn']:,}",f"{current['fp']:,} false reviews",RED)], compact=True)
            xx=np.linspace(0,1,101)
            curve=pd.DataFrame({"Threshold":xx,"Cost":[policy_stats(float(t),fn_cost,fp_cost)["cost"] for t in xx]})
            line=alt.Chart(curve).mark_line(color=TEAL,strokeWidth=3).encode(x=alt.X("Threshold:Q",axis=alt.Axis(format="%")),y=alt.Y("Cost:Q",title="Simulated error cost"),
                tooltip=[alt.Tooltip("Threshold:Q",format=".0%"),alt.Tooltip("Cost:Q",format=",.0f")])
            point=alt.Chart(pd.DataFrame({"Threshold":[cutoff],"Cost":[current["cost"]]})).mark_point(color=RED,filled=True,size=100).encode(x="Threshold:Q",y="Cost:Q")
            show(line+point,220)
    a,b=st.columns([1.35,1],gap="medium")
    with a:
        with st.container(border=True):
            panel("Policy comparison","All policies evaluated using your current cost assumptions")
            policies=[("Review none",np.nextafter(1.,2.)),("Review everyone",0.),("Standard cutoff",.5),("Validation cutoff",threshold),("Your scenario",cutoff)]
            df=pd.DataFrame([dict(Policy=name,**policy_stats(t,fn_cost,fp_cost)) for name,t in policies])
            c=alt.Chart(df).mark_bar(cornerRadiusEnd=4,size=22).encode(y=alt.Y("Policy:N",sort=df.Policy.tolist(),title=None),
                 x=alt.X("cost:Q",title="Simulated cost"),color=alt.condition(alt.datum.Policy=="Your scenario",alt.value(TEAL),alt.value("#A4BCC8")),
                 tooltip=["Policy:N",alt.Tooltip("cost:Q",format=",.0f"),alt.Tooltip("recall:Q",format=".1%")])
            show(c,220)
    with b:
        with st.container(border=True):
            panel("Operational trade-off","Precision, coverage and error counts")
            st.dataframe(df[["Policy","recall","precision","review_rate","cost"]],hide_index=True,width="stretch",
                         column_config={**metrics_config(["recall","precision","review_rate"]),"cost":st.column_config.NumberColumn("Cost units",format="%.0f")})
    note("Simulation only:", "Costs are abstract assumptions. This is retrospective sensitivity analysis, not real avoided losses or a recommendation for automated lending.")

elif page == "Batch scoring":
    header("Batch scoring", "Score a CSV of historical-format financial inputs using the saved model.", "Educational demonstration")
    a,b=st.columns([1,1.4],gap="medium")
    template=pd.DataFrame([{k:100000 if k=="LIMIT_BAL" else 0 for k in BASE}])
    with a:
        with st.container(border=True):
            panel("1. Prepare the input","19 original financial fields · no demographics or personal identifiers")
            st.download_button("Download CSV template",template.to_csv(index=False),"example.csv","text/csv",width="stretch")
            upload=st.file_uploader("Upload a CSV",type="csv")
            demo=st.button("Score example record",width="stretch")
            st.caption("Use synthetic or public research data only. Do not upload confidential financial records.")
            with st.expander("Required columns"):
                st.code(", ".join(BASE),language=None)
    with b:
        with st.container(border=True):
            panel("2. Prediction results",f"{winner} · fixed cutoff {threshold:.2%}")
            try:
                if upload is not None:
                    raw=pd.read_csv(upload)
                    missing=[c for c in BASE if c not in raw.columns]
                    if missing: raise ValueError("Missing columns: "+", ".join(missing))
                    if not len(raw): raise ValueError("The CSV contains no rows.")
                    if len(raw)>50000: raise ValueError("Use no more than 50,000 rows per upload.")
                    data=raw[BASE].apply(pd.to_numeric,errors="raise")
                elif demo:
                    data=template
                else:
                    data=None
                if data is not None:
                    score=load_model().predict_proba(engineer(data))[:,1]
                    output=pd.DataFrame({"row":np.arange(1,len(data)+1),"estimated_default_probability":score,"review_flag":score>=threshold})
                    st.metric("Records scored",f"{len(output):,}",border=True)
                    st.dataframe(output,hide_index=True,width="stretch",column_config={
                        "row":"Row","estimated_default_probability":st.column_config.ProgressColumn("Estimated default probability",min_value=0,max_value=1,format="percent"),
                        "review_flag":"Review flag"})
                    st.download_button("Download scores",output.to_csv(index=False),"scores.csv","text/csv",type="primary",width="stretch",on_click="ignore")
                else:
                    st.info("Upload a CSV or score the synthetic example to see results here.")
            except Exception as exc:
                st.error(f"Input could not be scored: {exc}")
    note("Research use:", "Scores are estimates from historical Taiwanese credit card data. A review flag is not a lending decision.")

st.caption("CreditIQ · Educational credit risk research · Source: UCI Default of Credit Card Clients (CC BY 4.0)")
