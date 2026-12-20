"""Step 3: customer segments with Standardization -> PCA (90% variance) -> K-Means."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parent.parent
OUT, MODELS = ROOT / "outputs", ROOT / "models"
SEG_COLS = ["recency", "freq_last6", "revenue_last6", "contribution_last6", "visits_last3",
            "visits_trend", "complaints_total", "contacts_total", "tenure_months", "hmm_at_risk"]
FIT_SNAPSHOT = 18      # segments are learned at the end of development (month 18)


def fit_segments(feats):
    """Fit scaler, PCA and K-Means on month 18 customers only (frozen afterwards)."""
    train = feats[feats["snapshot"] == FIT_SNAPSHOT]
    X = train[SEG_COLS].fillna(0)
    scaler = StandardScaler().fit(X)                       # standardize: mean 0, std 1
    Xs = scaler.transform(X)
    pca_full = PCA().fit(Xs)
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp = int(np.argmax(cum >= 0.90) + 1)               # smallest number reaching 90%
    pca = PCA(n_components=n_comp, random_state=0).fit(Xs)
    Z = pca.transform(Xs)

    # silhouette on a seeded sample of 2000 customers for k = 2..6
    rng = np.random.default_rng(0)
    sample = rng.choice(len(Z), size=2000, replace=False)
    results = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Z)
        score = silhouette_score(Z[sample], km.labels_[sample])
        results.append(dict(k=k, silhouette=round(score, 4), inertia=round(km.inertia_, 1)))
    results = pd.DataFrame(results)
    best_k = int(results.sort_values("silhouette", ascending=False).iloc[0]["k"])
    kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=0).fit(Z)
    joblib.dump(dict(scaler=scaler, pca=pca, kmeans=kmeans, cols=SEG_COLS), MODELS / "segments.joblib")
    results.to_csv(OUT / "segment_k_scores.csv", index=False)
    pd.DataFrame(dict(component=range(1, len(cum) + 1), cumulative_variance=cum.round(4))).to_csv(
        OUT / "segment_pca_variance.csv", index=False)
    return n_comp, cum, results, best_k


def assign_segments(feats_one_snapshot):
    """Use the FROZEN scaler/PCA/K-Means to give any customer table a segment number."""
    s = joblib.load(MODELS / "segments.joblib")
    X = feats_one_snapshot[s["cols"]].fillna(0)
    Z = s["pca"].transform(s["scaler"].transform(X))
    return s["kmeans"].predict(Z), Z


def name_segments(profile):
    """Give each segment a simple business name using its average numbers."""
    names = {}
    for seg, row in profile.iterrows():
        if row["freq_last6"] >= profile["freq_last6"].quantile(0.75) or row["revenue_last6"] == profile["revenue_last6"].max():
            names[seg] = "Loyal high-value"
        elif row["recency"] == profile["recency"].max():
            names[seg] = "Lapsing / dormant"
        elif row["hmm_at_risk"] == profile["hmm_at_risk"].max():
            names[seg] = "At-risk low engagement"
        else:
            names[seg] = "Regular steady"
    # make sure names are unique
    seen = {}
    for seg in names:
        seen[names[seg]] = seen.get(names[seg], 0) + 1
        if seen[names[seg]] > 1:
            names[seg] = names[seg] + " " + str(seen[names[seg]])
    return names


def profile_segments(feats22, seg_labels):
    """Average of each feature per segment, in original business units."""
    df = feats22.copy()
    df["segment"] = seg_labels
    cols = ["recency", "freq_last6", "revenue_last6", "contribution_last6", "visits_last3",
            "complaints_total", "contacts_total", "tenure_months", "hmm_at_risk", "churn_prob", "buy_prob"]
    cols = [c for c in cols if c in df.columns]
    prof = df.groupby("segment")[cols].mean().round(2)
    prof.insert(0, "customers", df.groupby("segment").size())
    return prof
