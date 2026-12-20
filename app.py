"""IntelliRetain AI dashboard.  Run:  python -m streamlit run app.py
It only LOADS saved results and models (training is done by train_models.py / train_agent.py)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from starter import load, ACTIONS, COST, EFFECT
from hmm import STATES, SIGNAL_CODE, viterbi_path
from agent import allocate_budget
from data_features import FEATURES
from segmentation import assign_segments
from models import get_prob
import explain

OUT, MODELS = ROOT / "outputs", ROOT / "models"
st.set_page_config(page_title="IntelliRetain AI", page_icon="🎯", layout="wide", initial_sidebar_state="expanded")

# ---------------- visual theme ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@600;700;800&display=swap');
:root { --bg:#070d19; --panel:#0d1b2d; --panel2:#10243a; --line:#29445e; --ink:#e7f1fc; --muted:#9aadc2; --blue:#76baff; --teal:#55dfc0; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:
radial-gradient(circle at 18% 24%, rgba(37,116,160,.22) 0, transparent 22%),
radial-gradient(circle at 72% 78%, rgba(0,151,146,.15) 0, transparent 27%),
radial-gradient(circle at 82% 18%, rgba(93,76,170,.14) 0, transparent 24%),
radial-gradient(circle at 15% 80%, rgba(32,110,135,.12) 0, transparent 20%),
linear-gradient(135deg,#070d19 0%,#0a1020 55%,#080e1a 100%);
color:var(--ink); }
.stApp:before { content:""; position:fixed; inset:0; pointer-events:none; z-index:0; opacity:.5;
background-image:radial-gradient(circle,rgba(98,205,218,.55) 1px,transparent 2px),radial-gradient(circle,rgba(133,160,255,.5) 1px,transparent 2px);
background-size:173px 151px,239px 211px; background-position:23px 17px,91px 73px; }
[data-testid="stHeader"] { background:rgba(7,13,25,.88); }
.block-container { padding-top:3.0rem; padding-bottom:3rem; max-width:1500px; position:relative; z-index:1; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#09182b 0%,#081322 100%); border-right:1px solid #29445e; }
[data-testid="stSidebar"] > div:first-child { padding:1.15rem .85rem 1.5rem; }
[data-testid="stSidebar"] * { color:#dce9f7 !important; }
.sidebar-brand { display:flex; align-items:center; gap:.75rem; padding:.45rem .25rem 1.35rem; border-bottom:1px solid #29445e; margin-bottom:1rem; }
.sidebar-mark { display:grid; place-items:center; width:42px; height:42px; border-radius:12px; background:linear-gradient(135deg,#416b91,#263e68); border:1px solid #5e91b4; color:white; font-weight:800; font-size:1rem; }
.sidebar-name { color:#f0f6ff; font-size:1.08rem; font-weight:800; letter-spacing:-.3px; }
.sidebar-subtitle { color:#9aadc2; font-size:.68rem; margin-top:3px; }
.sidebar-section-label { color:#9aadc2; font-size:.72rem; font-weight:700; margin:.9rem .25rem .55rem; }
.sidebar-settings-label { margin-top:1.5rem; }
[data-testid="stSidebar"] [data-testid="stRadio"] > label { display:none; }
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] { gap:.28rem; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { border:1px solid transparent; border-radius:11px; padding:.5rem .62rem; margin:0; transition:background .15s ease; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#ffffff0c; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background:linear-gradient(90deg,#173b59,#1a344d); border-color:#477a9d; box-shadow:inset 3px 0 #79bdff; }
[data-testid="stSidebar"] [data-testid="stExpander"] { border:1px solid #29445e; border-radius:11px; background:#ffffff08; margin:.45rem 0; }
[data-testid="stSidebar"] [data-testid="stExpander"] summary { padding:.65rem .75rem; font-weight:700; }
[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stVerticalBlock"] { gap:.55rem; padding:.15rem .2rem .45rem; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color:#9aadc2 !important; }
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color:#b8c9dc !important; font-weight:600; }
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-baseweb="input"] > div { background:#132b42; border:1px solid #36556f; }
[data-testid="stSidebar"] hr { border-color:#29445e; }
.page-heading { padding:.5rem 0 1rem; margin-bottom:1.4rem; border-bottom:1px solid #263b51; }
.page-heading h1 { color:#edf5ff; font-family:'Manrope',sans-serif; font-size:2rem; margin:0; letter-spacing:-.7px; }
.page-heading p { color:#a7b8cb; margin:.45rem 0 .75rem; font-size:.98rem; max-width:950px; }
.meta-pill { display:inline-block; padding:.28rem .72rem; margin:0 .35rem .25rem 0; border-radius:999px; background:#132943; border:1px solid #365a7a; color:#cfe5fa; font-size:.76rem; font-weight:700; }
.meta-pill.purple { background:#211e3d; border-color:#514a84; color:#d8d0ff; }
.meta-pill.green { background:#10332f; border-color:#286d60; color:#a8f2df; }
h1, h2, h3, h4 { color:#e7f1fc; font-family:'Manrope',sans-serif; letter-spacing:-.35px; }
h2, h3 { color:#e1edf9; }
p, li, [data-testid="stMarkdownContainer"] { color:#c5d3e2; }
[data-testid="stMetric"] { position:relative; overflow:hidden; background:linear-gradient(145deg,rgba(22,43,66,.97),rgba(10,24,42,.98)); padding:1.15rem 1.2rem; border:1px solid #42617d; border-radius:20px; box-shadow:0 10px 28px rgba(0,0,0,.24), inset 0 1px rgba(255,255,255,.035); min-height:132px; transition:transform .18s ease,border-color .18s ease,box-shadow .18s ease; }
[data-testid="stMetric"]:hover { transform:translateY(-2px); border-color:#70a6cc; box-shadow:0 14px 32px rgba(0,0,0,.3),0 0 22px rgba(75,157,207,.08); }
[data-testid="stMetricLabel"] p { font-size:.88rem !important; line-height:1.45 !important; }
[data-testid="stMetricValue"] { font-size:2rem !important; letter-spacing:-.7px; }
[data-testid="stMetric"]:nth-child(4n+1) [data-testid="stMetricValue"] { color:#eaf4ff !important; }
[data-testid="stMetric"]:nth-child(4n+2) [data-testid="stMetricValue"] { color:#ffb7c5 !important; }
[data-testid="stMetric"]:nth-child(4n+3) [data-testid="stMetricValue"] { color:#ffe1a6 !important; }
[data-testid="stMetric"]:nth-child(4n) [data-testid="stMetricValue"] { color:#9cf0d8 !important; }
[data-testid="stMetricLabel"] { color:#a9bdd2 !important; font-weight:500; }
[data-testid="stMetricValue"] { color:#e8f4ff !important; font-weight:800; }
[data-testid="stMetricDelta"] { color:#73e2c5 !important; }
[data-testid="stTabs"] button { color:#b9cce0; font-weight:700; }
[data-testid="stTabs"] button[aria-selected="true"] { color:#8bc9ff; }
div[data-testid="stDataFrame"], div[data-testid="stTable"] { border:1px solid #29445e; border-radius:13px; overflow:hidden; }
[data-testid="stDataFrame"] * { color:#dce9f7; }
.stAlert { border-radius:13px; background:#14263a; color:#e5effa; }
.stButton button, [data-testid="stDownloadButton"] button { border-radius:10px; font-weight:700; background:#173d5b; border:1px solid #4c83a7; color:#eff8ff; }
.stButton button:hover, [data-testid="stDownloadButton"] button:hover { border-color:#83c8ff; color:white; }
[data-testid="stPlotlyChart"], [data-testid="stImage"], [data-testid="stDataFrame"] { border-radius:16px; }
[data-testid="stPlotlyChart"] { background:linear-gradient(145deg,rgba(18,38,60,.82),rgba(10,22,39,.82)); border:1px solid #304c67; padding:.35rem; }
[data-testid="stSubheader"] { color:#eaf4ff; font-weight:800; letter-spacing:-.25px; }
[data-testid="stMarkdownContainer"] strong { color:#eff7ff; }
[data-testid="stSidebar"] [data-testid="stRadio"] label p { font-size:.94rem; font-weight:600; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p { color:#f3f8ff !important; }
[data-testid="stSidebar"] [data-testid="stExpander"] { box-shadow:0 5px 18px rgba(0,0,0,.12); }
[data-testid="stMainBlockContainer"] { padding-left:2.4rem; padding-right:2.4rem; }
[data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] { }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)


# ---------------- cached loaders (they run once, then are reused) ----------------
@st.cache_data
def read_csv(name):
    return pd.read_csv(OUT / name)

@st.cache_data
def behavior_table():
    return load()["behavior"]

@st.cache_resource
def churn_model():
    return joblib.load(MODELS / "churn_model.joblib")

@st.cache_resource
def q_table():
    return np.load(MODELS / "q_table.npy")

@st.cache_data
def background():
    feats = read_csv("features.csv")
    return explain.background_sample(feats[feats["snapshot"] <= 18])

@st.cache_data
def segment_points(n=1500):
    scores = read_csv("scores_month22.csv")
    labels, Z = assign_segments(scores)
    idx = np.random.default_rng(0).choice(len(scores), size=n, replace=False)
    return Z[idx, :2], scores["segment_name"].to_numpy()[idx]

@st.cache_data
def allocation(budget, costs, rank_by):
    scores = read_csv("scores_month22.csv")
    actions, adv, spent = allocate_budget(scores["risk"].to_numpy(), 6, q_table(), budget, np.array(costs), rank_by)
    return actions, spent


scores = read_csv("scores_month22.csv")
threshold = churn_model()["threshold"]

# ---------------- sidebar ----------------
# Main content header is shown with the selected workspace below.

with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
      <div class="sidebar-mark">IR</div>
      <div><div class="sidebar-name">IntelliRetain AI</div>
      <div class="sidebar-subtitle">Retention Intelligence · COMSATS</div></div>
    </div>
    <div class="sidebar-section-label">DECISION INTELLIGENCE</div>
    """, unsafe_allow_html=True)
    page = st.radio(
        "Navigate",
        ["Executive overview", "Segments", "Predictions", "Model comparison",
         "Explanations", "Decision agent", "Budget", "Profit and ROI"],
        label_visibility="collapsed"
    )
    st.markdown('<div class="sidebar-section-label sidebar-settings-label">GLOBAL SCENARIO & ACCESSIBILITY</div>', unsafe_allow_html=True)
    with st.expander("Customer selection", expanded=False):
        customer = st.selectbox("Customer ID", scores["customer_id"])
    with st.expander("Budget and actions", expanded=False):
        budget = st.number_input("Monthly budget (PKR)", 0, 10000000, 500000, step=10000)
        st.caption("Set the cost of each retention action.")
        costs = [0.0]
        for i in range(1, 6):
            costs.append(float(st.number_input(ACTIONS[i].capitalize(), 0, 100000, int(COST[i]))))
        rank_label = st.selectbox("Ranking rule", ["Advantage per rupee (project brief)", "Raw advantage"])

costs = tuple(costs)
rank_by = "ratio" if rank_label.startswith("Advantage per") else "advantage"

actions, spent = allocation(float(budget), costs, rank_by)
scores["action"] = [ACTIONS[a] for a in actions]
scores["cost"] = [costs[a] for a in actions]
row = scores[scores["customer_id"] == customer].iloc[0]
page_descriptions = {
    "Executive overview": "Portfolio health, customer risk, and budget-constrained retention decisions.",
    "Segments": "Explore customer groups and understand their purchasing behaviour.",
    "Predictions": "Review churn and purchase predictions for an individual customer.",
    "Model comparison": "Compare model performance and validation results.",
    "Explanations": "Understand which customer features influence model predictions.",
    "Decision agent": "Review the Q-learning agent's recommended retention actions.",
    "Budget": "Inspect how the monthly retention budget is allocated.",
    "Profit and ROI": "Compare simulated financial outcomes across retention policies."
}
st.markdown(
    f'<div class="page-heading"><h1>{page}</h1><p>{page_descriptions[page]}</p>'
    f'<span class="meta-pill">Dataset: {len(behavior_table()["customer_id"].unique()):,} customers</span>'
    f'<span class="meta-pill purple">Evaluated snapshot: {len(scores):,}</span>'
    f'<span class="meta-pill green">Monthly cap: PKR {budget:,.0f}</span></div>',
    unsafe_allow_html=True
)


def expected_benefit(risk, action, cost):
    """Expected one-step net benefit = 4500 * P(adverse event) * relative reduction - cost."""
    p = [0.10, 0.35, 0.70][int(risk)]
    uplift = EFFECT[action] * [0.10, 0.65, 1.0][int(risk)]
    return 4500 * p * uplift - cost


# ================= 1. Executive overview =================
if page == "Executive overview":
    c = st.columns(4)
    c[0].metric("Total customers", f"{len(scores):,}")
    c[1].metric("High-risk customers", f"{(scores['risk'] == 2).sum():,}")
    c[2].metric("Average predicted churn", f"{scores['churn_prob'].mean():.1%}")
    c[3].metric("Expected buyers next month", f"{scores['buy_prob'].sum():,.0f}")
    c = st.columns(4)
    c[0].metric("Flagged by cost-based threshold", f"{(scores['churn_prob'] >= threshold).sum():,}", f"threshold {threshold:.2f}")
    c[1].metric("Monthly budget", f"PKR {budget:,.0f}")
    c[2].metric("Planned spend (month 1)", f"PKR {spent:,.0f}")
    c[3].metric("Customers contacted", f"{(actions > 0).sum():,}")
    st.subheader("Recommended retention strategy")
    counts = scores["action"].value_counts()
    st.write("Under the current budget and costs the agent recommends: " +
             ", ".join(f"{a} for {n:,} customers" for a, n in counts.items()) + ". "
             "See 'Profit and ROI' for the simulated comparison with simply texting high-risk customers.")
    fig, ax = plt.subplots(figsize=(5, 3))
    scores["risk_level"].value_counts().reindex(["Low", "Medium", "High"]).plot.bar(ax=ax, color=["green", "orange", "red"])
    ax.set_ylabel("customers"); ax.set_title("Customers by churn risk")
    st.pyplot(fig)
    st.caption("Churn is a proxy: zero purchases in the next two months. A customer may still return later.")

# ================= 2. Segments =================
elif page == "Segments":
    prof = read_csv("segment_profile.csv")
    st.dataframe(prof)
    c1, c2 = st.columns(2)
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.bar(prof["segment_name"], prof["customers"], color=["tab:red", "tab:green", "tab:blue", "tab:orange"][:len(prof)])
    ax.set_title("Segment sizes"); plt.xticks(rotation=15)
    c1.pyplot(fig)
    pts, names = segment_points()
    fig, ax = plt.subplots(figsize=(4.5, 3))
    for n in np.unique(names):
        ax.scatter(pts[names == n, 0], pts[names == n, 1], s=6, label=n)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(fontsize=7); ax.set_title("Customers in PCA space")
    c2.pyplot(fig)
    c1, c2 = st.columns(2)
    c1.write("Silhouette score by number of clusters (higher is better)")
    c1.dataframe(read_csv("segment_k_scores.csv"))
    c2.write("PCA cumulative explained variance (we keep the first component count that reaches 90%)")
    c2.dataframe(read_csv("segment_pca_variance.csv"))
    st.write("**How to use segments:** the dormant / lapsing group has the highest churn probability and low spend, "
             "so retention money is first tested there; loyal high-value customers rarely need an incentive.")
    st.info(f"Selected customer {customer} belongs to: {row['segment_name']}")

# ================= 3. Predictions =================
elif page == "Predictions":
    c = st.columns(4)
    c[0].metric("Churn probability", f"{row['churn_prob']:.1%}")
    c[1].metric("Purchase probability (next month)", f"{row['buy_prob']:.1%}")
    c[2].metric("Risk level", row["risk_level"])
    c[3].metric("Hidden engagement state", row["hidden_state"])
    st.write(f"Segment: **{row['segment_name']}**. Cost-based churn flag (threshold {threshold:.2f}): "
             f"**{'Yes' if row['churn_prob'] >= threshold else 'No'}**")
    beh = behavior_table()
    mine = beh[beh["customer_id"] == customer].sort_values("month")
    obs = mine["signal"].map(SIGNAL_CODE).tolist()
    path = [STATES[i] for i in viterbi_path(obs)]
    c1, c2 = st.columns(2)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(["engaged", "neutral", "at risk"], [row["hmm_engaged"], row["hmm_neutral"], row["hmm_at_risk"]])
    ax.set_title("HMM filtered state probabilities (month 22)")
    c1.pyplot(fig)
    c2.write("Signals and Viterbi state path over 24 months (decoded states are model assumptions, not facts)")
    c2.dataframe(pd.DataFrame({"month": mine["month"], "signal": mine["signal"], "visits": mine["visits"], "viterbi_state": path}), height=250)
    st.write("Customer features used by the model:")
    st.dataframe(row[FEATURES].to_frame("value"))

# ================= 4. Model comparison =================
elif page == "Model comparison":
    comp = read_csv("model_comparison.csv")
    rule = st.radio("Threshold rule", ["0.50", "cost-based"], horizontal=True)
    sub = comp[comp["rule"] == rule]
    st.dataframe(sub[["family", "params", "outer_ap", "threshold", "precision", "recall", "f1", "roc_auc", "avg_precision", "tn", "fp", "fn", "tp", "cost"]].round(3))
    c1, c2 = st.columns(2)
    fig, ax = plt.subplots(figsize=(4.5, 3))
    sub.plot.bar(x="family", y=["avg_precision", "roc_auc", "f1"], ax=ax); ax.set_title("Pooled forward validation")
    c1.pyplot(fig)
    curve = read_csv("threshold_curve.csv")
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.plot(curve["threshold"], curve["cost"]); ax.axvline(threshold, color="red", ls="--", label=f"chosen {threshold:.2f}")
    ax.axvline(0.5, color="gray", ls=":", label="0.50"); ax.legend(); ax.set_title("Cost = 2 x FP + 9 x FN")
    c2.pyplot(fig)
    st.write("Confusion matrices (rows = actual, columns = predicted)")
    cols = st.columns(4)
    for col, (_, r) in zip(cols, sub.iterrows()):
        fig, ax = plt.subplots(figsize=(2.6, 2.4))
        ax.imshow([[r["tn"], r["fp"]], [r["fn"], r["tp"]]], cmap="Blues")
        for i, j, v in [(0, 0, r["tn"]), (0, 1, r["fp"]), (1, 0, r["fn"]), (1, 1, r["tp"])]:
            ax.text(j, i, int(v), ha="center", va="center")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_title(r["family"], fontsize=9)
        col.pyplot(fig)
    st.subheader("Final test (snapshots 21-22, selected model only)")
    st.dataframe(read_csv("test_metrics.csv").round(3))
    st.write("Selection tables:")
    st.dataframe(read_csv("model_selection_outer.csv").round(4))

# ================= 5. Explanations =================
elif page == "Explanations":
    model = churn_model()
    st.write(f"Selected model: **{model['family']}** {model['params']}")
    one = scores[scores["customer_id"] == customer]
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("SHAP (this customer)")
        try:
            sv = explain.shap_values(model, one, background())[0]
            top = pd.Series(sv, index=FEATURES).sort_values(key=abs, ascending=False).head(10)
            fig, ax = plt.subplots(figsize=(5, 3.5))
            top.iloc[::-1].plot.barh(ax=ax, color=["red" if v > 0 else "green" for v in top.iloc[::-1]])
            ax.set_title("Red raises churn probability, green lowers it")
            st.pyplot(fig)
        except Exception as e:
            st.warning(f"SHAP could not run: {e}. Install it with: pip install -r requirements.txt")
    with c2:
        st.subheader("LIME (same customer)")
        try:
            items = explain.lime_explanation(model, one.iloc[0], background())
            st.dataframe(pd.DataFrame(items, columns=["rule", "weight"]))
        except Exception as e:
            st.warning(f"LIME could not run: {e}. Install it with: pip install -r requirements.txt")
    st.subheader("Global feature importance")
    imp = read_csv("perm_importance.csv").head(10)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    imp.iloc[::-1].plot.barh(x="feature", y="importance", ax=ax, legend=False)
    ax.set_title("Permutation importance (drop in average precision)")
    st.pyplot(fig)
    pdp = read_csv("pdp.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    for ax, f in zip(axes, pdp["feature"].unique()):
        d = pdp[pdp["feature"] == f]
        ax.plot(d["value"], d["avg_churn_prob"], marker="o"); ax.set_title("PDP: " + f)
    st.pyplot(fig)
    st.write("**Plain language:** the model mainly looks at the hidden-engagement (at-risk) probability and recent spending. "
             "SHAP and LIME can differ because SHAP averages over many feature combinations while LIME fits a local line; "
             "correlated inputs (for example revenue and contribution) share credit between them. "
             "**Importance is not causation:** a feature that predicts churn does not prove that changing it would stop churn.")

# ================= 6. Decision agent =================
elif page == "Decision agent":
    Q = q_table()
    q_row = Q[int(row["risk"]), 6, :]
    best = int(q_row.argmax())
    table = pd.DataFrame({"action": ACTIONS, "Q value (6 months left)": q_row.round(1), "cost (PKR)": costs,
                          "expected 1-month net benefit": [round(expected_benefit(row["risk"], a, costs[a]), 1) for a in range(6)]})
    st.dataframe(table)
    st.success(f"Agent's unconstrained recommendation for customer {customer} ({row['risk_level']} risk): "
               f"**{ACTIONS[best]}** (cost PKR {costs[best]:,.0f})")
    st.write(f"**Why:** for a {row['risk_level'].lower()}-risk customer with six months left, '{ACTIONS[best]}' has the highest "
             f"long-run value (Q = {q_row[best]:.0f}) compared with waiting (Q = {q_row[0]:.0f}).")
    st.write(f"With the monthly budget limit, the final decision is: **{row['action']}** (cost PKR {row['cost']:,.0f}).")
    c1, c2 = st.columns(2)
    c1.image(str(OUT / "fig_learning_curves.png"))
    c2.code((OUT / "q_update_example.txt").read_text())
    st.write("Learned policy table (best action for every state):")
    st.dataframe(read_csv("q_policy_table.csv"))
    st.write("Unconstrained comparison (20 paired runs):")
    st.dataframe(read_csv("policy_unconstrained.csv").round(1))

# ================= 7. Budget =================
elif page == "Budget":
    c = st.columns(3)
    c[0].metric("Available budget", f"PKR {budget:,.0f}")
    c[1].metric("Allocated", f"PKR {spent:,.0f}")
    c[2].metric("Remaining", f"PKR {budget - spent:,.0f}")
    chosen = scores[scores["action"] != "wait"]
    st.write("Customers per action:")
    st.bar_chart(chosen["action"].value_counts())
    st.write(f"Customer {customer} gets: **{row['action']}**")
    st.dataframe(chosen[["customer_id", "segment_name", "risk_level", "churn_prob", "action", "cost"]].round(3), height=350)
    st.caption("Month-1 plan. The budget resets every month, and each customer gets at most one action. "
               "The per-rupee ranking is a heuristic and can miss the optimum: cheap actions use up the 'one action per customer' slot.")

# ================= 8. Profit and ROI =================
else:
    res = read_csv("policy_results.csv")
    res["budget_label"] = res["budget"].map({500000: "PKR 500,000", 300000: "PKR 300,000 (-40%)", 20000: "PKR 20,000 (stress test)"})
    names = {"q_budget": "Learned Q (per-rupee rule)", "q_budget_value": "Learned Q (raw advantage rule)", "sms_high": "SMS to high-risk", "wait": "Wait"}
    res["policy"] = res["policy"].map(names)
    show = res[["budget_label", "policy", "spend_mean", "incremental_contribution_mean", "net_benefit_mean", "net_benefit_std", "ci95_net_benefit", "roi_percent_mean"]]
    st.dataframe(show.round(1))
    pick = st.selectbox("Scenario", res["budget_label"].unique())
    d = res[res["budget_label"] == pick]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for ax, col, title in zip(axes, ["spend_mean", "net_benefit_mean", "roi_percent_mean"], ["Total spend", "Net benefit", "ROI %"]):
        ax.bar(d["policy"], d[col].fillna(0)); ax.set_title(title); ax.tick_params(axis="x", rotation=30, labelsize=7)
    plt.tight_layout()
    st.pyplot(fig)
    st.warning("These are SIMULATED results from the supplied simulator (20 paired runs, six months, 5,000 customers). "
               "They are not measured historical outcomes. Historical interventions are observational and do not set the simulated effects.")
    st.write("**Recommendation:** pilot SMS to high-risk customers first (highest net benefit with low spend), "
             "with a hold-out group. Stop the pilot if, after two months, the treated group's retained contribution is not above "
             "the hold-out group by more than the spend.")
