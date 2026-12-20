"""Step 1 and 2: load data, audit it, and build one snapshot per customer per month."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from starter import load            # supplied loader (also checks row counts and keys)
from hmm import forward_many, SIGNAL_CODE

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
N_MONTHS = 24
FIRST_SNAP, LAST_SNAP = 6, 22


def month_matrix(df, value=None):
    """Aggregate an event table by customer and month -> matrix [5000 customers, 24 months].
    If value is None we count rows, otherwise we add up that column."""
    if value is None:
        grouped = df.groupby(["customer_id", "month"]).size()
    else:
        grouped = df.groupby(["customer_id", "month"])[value].sum()
    table = grouped.unstack(fill_value=0)                       # missing group = 0 events
    table = table.reindex(index=range(1, 5001), columns=range(1, N_MONTHS + 1), fill_value=0)
    return table.to_numpy(dtype=float)


def prepare_tables(tables, minutes_cap=None):
    """Join transactions with products and add revenue and gross contribution.
    Returns the transaction table and the cap used for extreme minutes."""
    tx = tables["transactions"].merge(tables["products"], on="product_id", how="left")
    tx["revenue"] = tx["price"] * tx["quantity"]
    tx["contribution"] = (tx["price"] - tx["unit_cost"]) * tx["quantity"]
    beh = tables["behavior"]
    if minutes_cap is None:
        # extreme minutes: cap at Q3 + 3*IQR, computed on development months only (1-18)
        dev = beh.loc[beh["month"] <= 18, "minutes"].dropna()
        q1, q3 = dev.quantile(0.25), dev.quantile(0.75)
        minutes_cap = q3 + 3 * (q3 - q1)
    return tx, minutes_cap


def build_features(tables, snapshots=range(FIRST_SNAP, LAST_SNAP + 1), minutes_cap=None):
    """One row per customer per snapshot month t, using only events with month <= t."""
    tx, cap = prepare_tables(tables, minutes_cap)
    cust = tables["customers"].sort_values("customer_id").reset_index(drop=True)
    assert (cust["customer_id"].to_numpy() == np.arange(1, 5001)).all()

    # monthly matrices (rows = customers, columns = months 1..24)
    buys = month_matrix(tx)
    revenue = month_matrix(tx, "revenue")
    contrib = month_matrix(tx, "contribution")
    complaints = month_matrix(tables["complaints"])
    contacts = month_matrix(tables["interventions"])
    beh = tables["behavior"].copy()
    beh["minutes"] = beh["minutes"].clip(upper=cap)            # treat extreme values
    visits = beh.pivot(index="customer_id", columns="month", values="visits").to_numpy(float)
    minutes = beh.pivot(index="customer_id", columns="month", values="minutes").to_numpy(float)
    signals = beh.pivot(index="customer_id", columns="month", values="signal")
    signal_codes = signals.apply(lambda col: col.map(SIGNAL_CODE)).to_numpy(int)
    hmm_post = forward_many(signal_codes)                      # filtered probs, uses past only

    rows = []
    for t in snapshots:
        c = t                                                  # columns 0..t-1 are months 1..t
        known = slice(0, c)
        f = pd.DataFrame({"customer_id": cust["customer_id"], "snapshot": t})
        # --- recency, frequency, monetary ---
        bought = buys[:, known] > 0
        last_month = np.where(bought.any(axis=1), c - 1 - np.argmax(bought[:, ::-1], axis=1) + 1, 0)
        f["never_purchased"] = (last_month == 0).astype(int)
        f["recency"] = np.where(last_month == 0, t, t - last_month)   # no history -> t months
        f["freq_last3"] = buys[:, c - 3:c].sum(axis=1)
        f["freq_last6"] = buys[:, c - 6:c].sum(axis=1)
        f["freq_total"] = buys[:, known].sum(axis=1)
        f["revenue_last6"] = revenue[:, c - 6:c].sum(axis=1)
        f["revenue_total"] = revenue[:, known].sum(axis=1)
        f["contribution_last6"] = contrib[:, c - 6:c].sum(axis=1)
        f["contribution_total"] = contrib[:, known].sum(axis=1)
        # --- engagement trend ---
        f["visits_last3"] = visits[:, c - 3:c].mean(axis=1)
        f["visits_prev3"] = visits[:, c - 6:c - 3].mean(axis=1)
        f["visits_trend"] = f["visits_last3"] - f["visits_prev3"]
        last_minutes = minutes[:, c - 3:c]
        f["minutes_missing_last3"] = np.isnan(last_minutes).sum(axis=1)
        all_missing = np.isnan(last_minutes).all(axis=1)
        last_minutes_filled = np.where(all_missing[:, None], 0, last_minutes)
        f["minutes_last3"] = np.where(all_missing, np.nan, np.nanmean(last_minutes_filled, axis=1))
        # --- complaints and interventions ---
        f["complaints_total"] = complaints[:, known].sum(axis=1)
        f["complaints_last3"] = complaints[:, c - 3:c].sum(axis=1)
        f["contacts_total"] = contacts[:, known].sum(axis=1)
        f["contacts_last3"] = contacts[:, c - 3:c].sum(axis=1)
        contacted = contacts[:, known] > 0
        last_contact = np.where(contacted.any(axis=1), c - np.argmax(contacted[:, ::-1], axis=1), 0)
        f["months_since_contact"] = np.where(last_contact == 0, t, t - last_contact)
        # --- hidden engagement (HMM filtered probabilities at month t) ---
        f["hmm_engaged"] = hmm_post[:, c - 1, 0]
        f["hmm_neutral"] = hmm_post[:, c - 1, 1]
        f["hmm_at_risk"] = hmm_post[:, c - 1, 2]
        # --- customer profile and calendar ---
        f["tenure_months"] = cust["tenure_start"].to_numpy() + t
        f["member"] = cust["member"].to_numpy()
        for region in sorted(cust["region"].unique()):
            f["region_" + region] = (cust["region"] == region).astype(int).to_numpy()
        f["next_is_december"] = int((t + 1) % 12 == 0)         # calendar is known in advance
        # --- targets (use FUTURE months, never used as features) ---
        if t + 2 <= N_MONTHS:
            nxt1 = buys[:, t] > 0                              # month t+1 is column t
            nxt2 = buys[:, t + 1] > 0
            f["buy_next"] = nxt1.astype(int)
            f["churn"] = ((~nxt1) & (~nxt2)).astype(int)
        rows.append(f)
    return pd.concat(rows, ignore_index=True)


FEATURES = ["never_purchased", "recency", "freq_last3", "freq_last6", "freq_total",
            "revenue_last6", "revenue_total", "contribution_last6", "contribution_total",
            "visits_last3", "visits_prev3", "visits_trend", "minutes_last3", "minutes_missing_last3",
            "complaints_total", "complaints_last3", "contacts_total", "contacts_last3",
            "months_since_contact", "hmm_engaged", "hmm_neutral", "hmm_at_risk",
            "tenure_months", "member", "region_East", "region_North",
            "region_South", "region_West", "next_is_december"]


def audit(tables, feats):
    """Data audit: missing values, duplicates, IQR outliers, reconciliation, leakage checks."""
    from sklearn.metrics import roc_auc_score
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1) shapes, missing values, duplicates
    info = []
    for name, df in tables.items():
        key = ["event_id"] if "event_id" in df else (["customer_id", "month"] if name == "behavior" else [df.columns[0]])
        info.append(dict(table=name, rows=len(df), columns=df.shape[1],
                         missing_cells=int(df.isna().sum().sum()),
                         duplicate_keys=int(df.duplicated(key).sum()),
                         full_row_duplicates=int(df.drop(columns=[c for c in ["event_id"] if c in df]).duplicated().sum())))
    info = pd.DataFrame(info)
    info.to_csv(OUT / "audit_tables.csv", index=False)

    # 2) extreme values by IQR
    ext = []
    for name, col in [("behavior", "visits"), ("behavior", "minutes"), ("transactions", "quantity")]:
        s = tables[name][col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        fence = q3 + 1.5 * (q3 - q1)
        ext.append(dict(table=name, column=col, upper_fence=round(fence, 2), max=s.max(),
                        rows_above_fence=int((s > fence).sum())))
    pd.DataFrame(ext).to_csv(OUT / "audit_extremes.csv", index=False)

    # 3) reconciliation of totals (source vs aggregated matrices)
    tx, cap = prepare_tables(tables)
    rec = pd.DataFrame([
        dict(check="transactions rows", source=len(tables["transactions"]), aggregated=int(month_matrix(tx).sum())),
        dict(check="revenue", source=float(tx["revenue"].sum()), aggregated=float(month_matrix(tx, "revenue").sum())),
        dict(check="contribution", source=float(tx["contribution"].sum()), aggregated=float(month_matrix(tx, "contribution").sum())),
        dict(check="complaints rows", source=len(tables["complaints"]), aggregated=int(month_matrix(tables["complaints"]).sum())),
        dict(check="interventions rows", source=len(tables["interventions"]), aggregated=int(month_matrix(tables["interventions"]).sum())),
        dict(check="transactions with missing product", source=0, aggregated=int(tx["price"].isna().sum())),
    ])
    rec["match"] = (rec["source"] - rec["aggregated"]).abs() < 1e-6
    rec.to_csv(OUT / "audit_reconciliation.csv", index=False)

    # 4) leakage checks
    # (a) features at month 12 must be identical if we delete every event after month 12
    cut = {k: (v[v["month"] <= 12] if "month" in v and k != "behavior" else v) for k, v in tables.items()}
    cut["behavior"] = tables["behavior"].copy()
    cut["behavior"].loc[cut["behavior"]["month"] > 12, ["visits", "minutes"]] = np.nan
    cut["behavior"].loc[cut["behavior"]["month"] > 12, "signal"] = "M"
    small = build_features(cut, snapshots=[12], minutes_cap=cap)
    full = feats[feats["snapshot"] == 12]
    same = np.allclose(small[FEATURES].fillna(-1).to_numpy(), full[FEATURES].fillna(-1).to_numpy())
    # (b) a deliberately leaky feature (purchases in t+1) gives a perfect score
    next_buys = month_matrix(tx)
    sub = feats.dropna(subset=["buy_next"]).sort_values(["snapshot", "customer_id"])
    leaky = np.concatenate([next_buys[:, t] > 0 for t in sorted(sub["snapshot"].unique())])
    leak_auc = roc_auc_score(sub["buy_next"], leaky)
    legit_auc = roc_auc_score(sub["buy_next"], sub["freq_last6"])
    leak = pd.DataFrame([dict(check="features at month 12 unchanged when later events are deleted", result=bool(same)),
                         dict(check="AUC of a deliberately leaky feature (purchases in t+1)", result=round(leak_auc, 3)),
                         dict(check="AUC of a legitimate feature (purchases in last 6 months)", result=round(legit_auc, 3))])
    leak.to_csv(OUT / "audit_leakage.csv", index=False)

    # 5) class balance, seasonality, correlations
    bal = feats.dropna(subset=["churn"]).groupby("snapshot")[["buy_next", "churn"]].mean().round(3)
    bal.to_csv(OUT / "audit_class_balance.csv")
    corr = feats[FEATURES + ["churn", "buy_next"]].corr().round(2)
    corr.to_csv(OUT / "audit_correlations.csv")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    tx.groupby("month").size().plot(ax=ax[0], marker="o")
    ax[0].set_title("Purchases per month (December spikes)")
    bal.plot(ax=ax[1], marker="o")
    ax[1].set_title("Share of customers by snapshot: buy_next and churn")
    plt.tight_layout()
    plt.savefig(OUT / "fig_seasonality_balance.png", dpi=110)
    plt.close()
    return info, ext, rec, leak, bal


if __name__ == "__main__":
    tables = load()
    feats = build_features(tables)
    feats.to_csv(OUT / "features.csv", index=False)
    info, ext, rec, leak, bal = audit(tables, feats)
    print(info, "\n", pd.DataFrame(ext), "\n", rec, "\n", leak, "\n", bal.T)
    print("features:", feats.shape, " missing minutes_last3:", feats["minutes_last3"].isna().sum())
