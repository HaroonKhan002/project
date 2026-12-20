"""Step 5: explain the selected churn model: permutation importance, partial dependence, SHAP, LIME.
Permutation importance and PDP are written by hand (simple loops) so they work for any model."""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score
from models import get_prob
from data_features import FEATURES

ROOT = Path(__file__).resolve().parent.parent
OUT, MODELS = ROOT / "outputs", ROOT / "models"


def permutation_importance_table(model, data, target="churn", repeats=3, seed=0):
    """Shuffle one column at a time. If the score (average precision) drops a lot,
    the model relied on that column."""
    rng = np.random.default_rng(seed)
    base = average_precision_score(data[target], get_prob(model, data))
    rows = []
    for col in FEATURES:
        drops = []
        for _ in range(repeats):
            shuffled = data.copy()
            shuffled[col] = rng.permutation(shuffled[col].to_numpy())
            drops.append(base - average_precision_score(data[target], get_prob(model, shuffled)))
        rows.append(dict(feature=col, importance=np.mean(drops), std=np.std(drops)))
    return pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)


def partial_dependence(model, data, feature, points=20):
    """Average predicted churn probability when everyone is given the same value of one feature."""
    values = np.unique(np.percentile(data[feature].dropna(), np.linspace(5, 95, points)))
    avg = []
    for v in values:
        temp = data.copy()
        temp[feature] = v
        avg.append(get_prob(model, temp).mean())
    return pd.DataFrame(dict(value=values, avg_churn_prob=avg))


def background_sample(data, n=100):
    """Small seeded background sample (missing values filled with the median)."""
    sample = data[FEATURES].sample(n=min(n, len(data)), random_state=0)
    return sample.fillna(data[FEATURES].median())


def shap_values(model, rows, background):
    """SHAP values (impact of each feature on the churn probability) for the given rows."""
    import shap
    f = lambda X: get_prob(model, pd.DataFrame(X, columns=FEATURES))
    explainer = shap.Explainer(f, background.to_numpy())
    result = explainer(rows[FEATURES].fillna(background.median()).to_numpy())
    return result.values


def lime_explanation(model, row, background, num_features=10):
    """LIME: fits a small linear model around ONE customer. Returns list of (rule, weight)."""
    from lime.lime_tabular import LimeTabularExplainer
    def predict_fn(arr):
        p = get_prob(model, pd.DataFrame(arr, columns=FEATURES))
        return np.column_stack([1 - p, p])
    explainer = LimeTabularExplainer(background.to_numpy(), feature_names=FEATURES,
                                     class_names=["stays", "churns"], mode="classification", random_state=0)
    x = row[FEATURES].fillna(background.median()).to_numpy(dtype=float)
    return explainer.explain_instance(x, predict_fn, num_features=num_features, num_samples=1000).as_list()


def run_explanations():
    model = joblib.load(MODELS / "churn_model.joblib")
    feats = pd.read_csv(OUT / "features.csv")
    test = feats[feats["snapshot"].isin([21, 22])].sample(n=2000, random_state=0)
    dev = feats[feats["snapshot"] <= 18]

    imp = permutation_importance_table(model, test)
    imp.to_csv(OUT / "perm_importance.csv", index=False)
    top = imp["feature"].head(3).tolist()
    pdp = pd.concat([partial_dependence(model, test, f).assign(feature=f) for f in top])
    pdp.to_csv(OUT / "pdp.csv", index=False)
    print("Top permutation features:", top)

    fig, ax = plt.subplots(figsize=(7, 4))
    imp.head(10).iloc[::-1].plot.barh(x="feature", y="importance", ax=ax, legend=False)
    ax.set_title("Permutation importance (drop in average precision)")
    plt.tight_layout(); plt.savefig(OUT / "fig_perm_importance.png", dpi=110); plt.close()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, f in zip(axes, top):
        d = pdp[pdp["feature"] == f]
        ax.plot(d["value"], d["avg_churn_prob"], marker="o"); ax.set_title("PDP: " + f)
        ax.set_ylabel("average churn probability")
    plt.tight_layout(); plt.savefig(OUT / "fig_pdp.png", dpi=110); plt.close()

    bg = background_sample(dev)
    one = test.iloc[:100]
    try:
        sv = shap_values(model, one, bg)
        pd.DataFrame(dict(feature=FEATURES, mean_abs_shap=np.abs(sv).mean(axis=0))).sort_values(
            "mean_abs_shap", ascending=False).to_csv(OUT / "shap_global.csv", index=False)
        print("SHAP done")
    except ImportError:
        print("shap is not installed: run  pip install -r requirements.txt")
    try:
        print(lime_explanation(model, test.iloc[0], bg)[:3])
    except ImportError:
        print("lime is not installed: run  pip install -r requirements.txt")


if __name__ == "__main__":
    run_explanations()
