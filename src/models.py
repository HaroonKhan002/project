"""Step 4: churn (4 models) and purchase prediction with nested forward validation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
                             recall_score, f1_score, confusion_matrix)
from data_features import FEATURES

ROOT = Path(__file__).resolve().parent.parent
OUT, MODELS = ROOT / "outputs", ROOT / "models"
FP_COST, FN_COST = 2, 9
SAMPLE_ROWS = 3000                  # training sample for slow models inside comparisons
GRIDS = {"logistic": [{"C": 0.1}, {"C": 1.0}],
         "tree": [{"max_depth": 3}, {"max_depth": 6}],
         "forest": [{"max_depth": 6}, {"max_depth": 12}],
         "svm": [{"C": 0.5}, {"C": 2.0}]}
# (last training snapshot, validation snapshot)
OUTER = [(12, 15, [(6, 9), (9, 12)]),
         (15, 18, [(6, 9), (9, 12), (12, 15)])]
ALL_PAIRS = [(6, 9), (9, 12), (12, 15), (15, 18)]


def make_pipe(family, params):
    """Imputer + scaler + model. All three are fitted ONLY on the training rows."""
    if family == "logistic":
        model = LogisticRegression(C=params["C"], max_iter=500)
    elif family == "tree":
        model = DecisionTreeClassifier(max_depth=params["max_depth"], min_samples_leaf=50, random_state=0)
    elif family == "forest":
        model = RandomForestClassifier(n_estimators=80, max_depth=params["max_depth"],
                                       min_samples_leaf=20, random_state=0, n_jobs=1)
    else:
        model = SVC(C=params["C"], kernel="rbf", gamma="scale")
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", model)])


def take_sample(df, target, n, seed=0):
    """Reproducible stratified sample (keeps the churn / no-churn mix)."""
    if n is None or len(df) <= n:
        return df
    frac = n / len(df)
    return df.groupby(target, group_keys=False).sample(frac=frac, random_state=seed)


def fit_model(family, params, train, target, sample=None):
    """Train one model. Returns a dict: {'pipe': ..., 'cal': ...}.
    For SVM we turn the decision score into a probability with a small logistic
    calibrator trained on the LATEST training snapshot (past data only)."""
    if family != "svm":
        d = take_sample(train, target, sample)
        pipe = make_pipe(family, params).fit(d[FEATURES], d[target])
        return {"pipe": pipe, "cal": None, "family": family}
    last = train["snapshot"].max()
    if train["snapshot"].nunique() > 1:
        fit_part, cal_part = train[train["snapshot"] < last], train[train["snapshot"] == last]
    else:                                   # only one snapshot: hold out part of it
        d = take_sample(train, target, SAMPLE_ROWS)
        fit_part, cal_part = d, train.drop(d.index)
    fit_part = take_sample(fit_part, target, SAMPLE_ROWS)
    pipe = make_pipe("svm", params).fit(fit_part[FEATURES], fit_part[target])
    score = pipe.decision_function(cal_part[FEATURES]).reshape(-1, 1)
    cal = LogisticRegression().fit(score, cal_part[target])
    return {"pipe": pipe, "cal": cal, "family": family}


def get_prob(model, X):
    """Probability of the positive class for any model dict."""
    if model["cal"] is not None:
        score = model["pipe"].decision_function(X[FEATURES]).reshape(-1, 1)
        return model["cal"].predict_proba(score)[:, 1]
    return model["pipe"].predict_proba(X[FEATURES])[:, 1]


def forward_score(family, params, df, target, train_end, val_snap, sample):
    """Train on snapshots 6..train_end, test on snapshot val_snap. Returns y, probability."""
    train = df[(df["snapshot"] >= 6) & (df["snapshot"] <= train_end)]
    val = df[df["snapshot"] == val_snap]
    model = fit_model(family, params, train, target, sample)
    return val[target].to_numpy(), get_prob(model, val)


def metric_row(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(threshold=round(thr, 2), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred), f1=f1_score(y, pred), roc_auc=roc_auc_score(y, p),
                avg_precision=average_precision_score(y, p), tn=tn, fp=fp, fn=fn, tp=tp,
                cost=FP_COST * fp + FN_COST * fn)


def best_threshold(y, p):
    """Pick the threshold with the lowest cost = 2*FP + 9*FN."""
    grid = np.arange(0.05, 0.96, 0.01)
    costs = []
    for t in grid:
        pred = p >= t
        fp = int(((pred) & (y == 0)).sum())
        fn = int(((~pred) & (y == 1)).sum())
        costs.append(FP_COST * fp + FN_COST * fn)
    return float(grid[int(np.argmin(costs))]), pd.DataFrame(dict(threshold=grid, cost=costs))


def tune_all_pairs(family, df, target):
    """Pick the best setting using the 4 forward pairs. Returns best params, table, pooled y/p."""
    sample = SAMPLE_ROWS if family in ("forest", "svm") else None
    rows, pooled = [], {}
    for i, params in enumerate(GRIDS[family]):
        aps, ys, ps = [], [], []
        for a, b in ALL_PAIRS:
            y, p = forward_score(family, params, df, target, a, b, sample)
            aps.append(average_precision_score(y, p))
            ys.append(y)
            ps.append(p)
        rows.append(dict(family=family, params=json.dumps(params), mean_ap=np.mean(aps)))
        pooled[i] = (np.concatenate(ys), np.concatenate(ps))
    table = pd.DataFrame(rows)
    best = int(table["mean_ap"].idxmax())
    return GRIDS[family][best], table, pooled[best]


def nested_selection(df, target="churn"):
    """Nested forward validation: inner pairs pick the setting, outer folds pick the family."""
    inner_rows, outer_rows = [], []
    for family in GRIDS:
        sample = SAMPLE_ROWS if family in ("forest", "svm") else None
        for train_end, val_snap, inner_pairs in OUTER:
            best_params, best_ap = None, -1
            for params in GRIDS[family]:
                aps = []
                for a, b in inner_pairs:
                    y, p = forward_score(family, params, df, target, a, b, sample)
                    aps.append(average_precision_score(y, p))
                inner_rows.append(dict(family=family, outer_fold=f"train<= {train_end}, val {val_snap}",
                                       params=json.dumps(params), mean_inner_ap=np.mean(aps)))
                if np.mean(aps) > best_ap:
                    best_ap, best_params = np.mean(aps), params
            y, p = forward_score(family, best_params, df, target, train_end, val_snap, sample)
            outer_rows.append(dict(family=family, outer_fold=f"train<= {train_end}, val {val_snap}",
                                   chosen_params=json.dumps(best_params), outer_ap=average_precision_score(y, p)))
    inner, outer = pd.DataFrame(inner_rows), pd.DataFrame(outer_rows)
    summary = outer.groupby("family")["outer_ap"].mean().sort_values(ascending=False)
    return inner, outer, summary


def run_training():
    feats = pd.read_csv(OUT / "features.csv")
    dev = feats[feats["snapshot"] <= 18]
    test = feats[feats["snapshot"].isin([21, 22])]

    # ---------- churn ----------
    inner, outer, summary = nested_selection(dev, "churn")
    inner.to_csv(OUT / "model_selection_inner.csv", index=False)
    outer.to_csv(OUT / "model_selection_outer.csv", index=False)
    chosen_family = summary.index[0]
    print("Outer AP by family:\n", summary.round(4))

    # retune every family on all four pairs and compare them on pooled forward validation
    comp, conf, tuned = [], {}, {}
    for family in GRIDS:
        params, table, (y, p) = tune_all_pairs(family, dev, "churn")
        thr, _ = best_threshold(y, p)
        tuned[family] = (params, y, p)
        for name, t in [("0.50", 0.5), ("cost-based", thr)]:
            row = metric_row(y, p, t)
            comp.append(dict(family=family, params=json.dumps(params), rule=name, **row))
    comp = pd.DataFrame(comp)
    comp.insert(3, "outer_ap", comp["family"].map(summary))
    comp.to_csv(OUT / "model_comparison.csv", index=False)

    # threshold for the chosen family
    params, y, p = tuned[chosen_family]
    thr, curve = best_threshold(y, p)
    curve.to_csv(OUT / "threshold_curve.csv", index=False)
    print("Chosen family:", chosen_family, params, " threshold:", round(thr, 2))

    # final refit on all development rows, then ONE look at the test set
    sample = SAMPLE_ROWS if chosen_family == "svm" else None
    churn_model = fit_model(chosen_family, params, dev, "churn", sample)
    churn_model.update(params=params, threshold=thr, features=FEATURES)
    joblib.dump(churn_model, MODELS / "churn_model.joblib")
    p_test = get_prob(churn_model, test)
    y_test = test["churn"].to_numpy()
    test_rows = [dict(task="churn", rule="0.50", **metric_row(y_test, p_test, 0.5)),
                 dict(task="churn", rule="cost-based", **metric_row(y_test, p_test, thr))]

    # ---------- purchase (separate model, same family, tuned the same way) ----------
    pparams, ptable, (py, pp) = tune_all_pairs(chosen_family, dev, "buy_next")
    ptable.to_csv(OUT / "purchase_tuning.csv", index=False)
    purchase_model = fit_model(chosen_family, pparams, dev, "buy_next", sample)
    purchase_model.update(params=pparams, threshold=0.5, features=FEATURES)
    joblib.dump(purchase_model, MODELS / "purchase_model.joblib")
    pp_test = get_prob(purchase_model, test)
    test_rows.append(dict(task="purchase", rule="0.50", **metric_row(test["buy_next"].to_numpy(), pp_test, 0.5)))
    test_rows.append(dict(task="purchase (validation)", rule="0.50", **metric_row(py, pp, 0.5)))
    pd.DataFrame(test_rows).to_csv(OUT / "test_metrics.csv", index=False)
    print(pd.DataFrame(test_rows).round(3).to_string())
    return chosen_family


if __name__ == "__main__":
    run_training()
