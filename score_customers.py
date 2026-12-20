"""Scoring command: loads the SAVED models and scores all 5,000 customers at month 22.
Run:  python score_customers.py        (no training happens here)"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from models import get_prob
from segmentation import assign_segments, profile_segments, name_segments
from hmm import STATES, forward_scaled, greedy_path, viterbi_path, SIGNAL_CODE
from starter import load

OUT, MODELS = ROOT / "outputs", ROOT / "models"
feats = pd.read_csv(OUT / "features.csv")
now = feats[feats["snapshot"] == 22].reset_index(drop=True)

churn_model = joblib.load(MODELS / "churn_model.joblib")
purchase_model = joblib.load(MODELS / "purchase_model.joblib")
now["churn_prob"] = get_prob(churn_model, now)
now["buy_prob"] = get_prob(purchase_model, now)
now["risk"] = np.where(now["churn_prob"] < 0.30, 0, np.where(now["churn_prob"] < 0.60, 1, 2))
now["risk_level"] = now["risk"].map({0: "Low", 1: "Medium", 2: "High"})
now["hidden_state"] = pd.Series(now[["hmm_engaged", "hmm_neutral", "hmm_at_risk"]].to_numpy().argmax(axis=1)).map(dict(enumerate(STATES)))
now["flag_churn"] = (now["churn_prob"] >= churn_model["threshold"]).astype(int)

labels, _ = assign_segments(now)                       # frozen scaler / PCA / K-Means
profile = profile_segments(now, labels)
names = name_segments(profile)
now["segment"] = labels
now["segment_name"] = now["segment"].map(names)
profile.insert(0, "segment_name", profile.index.map(names))
profile.to_csv(OUT / "segment_profile.csv")
now.to_csv(OUT / "scores_month22.csv", index=False)

# HMM demo: greedy vs Viterbi on the first 12 months of customer 1
beh = load()["behavior"]
c1 = beh[(beh["customer_id"] == 1) & (beh["month"] <= 12)].sort_values("month")
obs = c1["signal"].map(SIGNAL_CODE).tolist()
filtered, loglik = forward_scaled(obs)
demo = pd.DataFrame({"month": c1["month"].values, "signal": c1["signal"].values,
                     "greedy": [STATES[i] for i in greedy_path(obs)],
                     "viterbi": [STATES[i] for i in viterbi_path(obs)]})
demo["paths_agree"] = demo["greedy"] == demo["viterbi"]
demo.to_csv(OUT / "hmm_demo.csv", index=False)
print("HMM demo loglik:", round(loglik, 3), " paths agree in", int(demo["paths_agree"].sum()), "of", len(demo), "months")

print(now["risk_level"].value_counts().to_dict(), " flagged churn:", int(now["flag_churn"].sum()))
print("mean churn prob:", now["churn_prob"].mean().round(3), " mean buy prob:", now["buy_prob"].mean().round(3))
print(profile.T)
