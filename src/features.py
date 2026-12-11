"""Build client-level features from X5 RetailHero raw tables.

All purchases in the dataset happened before the SMS campaign
(2018-11-21 .. 2019-03-18), so every feature here is pre-treatment
and cannot leak the outcome.

Usage:
    python src/features.py --data-dir data --out data/features.parquet
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Last day of purchase history; the campaign starts right after it.
REF_DATE = pd.Timestamp("2019-03-19")


def load_purchases(path: Path) -> pd.DataFrame:
    cols = [
        "client_id", "transaction_id", "transaction_datetime",
        "regular_points_received", "express_points_received",
        "regular_points_spent", "express_points_spent",
        "purchase_sum", "store_id", "product_id", "product_quantity",
    ]
    # Stream the 4 GB csv in batches with dictionary-encoded ids:
    # 45M rows of Python strings do not fit into memory.
    import pyarrow as pa
    import pyarrow.csv as pv

    id_cols = ["client_id", "transaction_id", "store_id", "product_id"]
    types = {c: pa.dictionary(pa.int32(), pa.string()) for c in id_cols}
    types.update({c: pa.float32() for c in cols if c not in id_cols and c != "transaction_datetime"})
    types["transaction_datetime"] = pa.timestamp("s")
    reader = pv.open_csv(
        path,
        read_options=pv.ReadOptions(block_size=64 << 20),
        convert_options=pv.ConvertOptions(include_columns=cols, column_types=types),
    )
    batches = [b for b in reader]
    table = pa.Table.from_batches(batches).unify_dictionaries()
    del batches
    df = table.to_pandas()
    del table
    df["transaction_datetime"] = pd.to_datetime(df["transaction_datetime"])
    return df


def transaction_level(p: pd.DataFrame) -> pd.DataFrame:
    """Collapse product rows into one row per receipt."""
    agg = p.groupby("transaction_id", sort=False, observed=True).agg(
        client_id=("client_id", "first"),
        dt=("transaction_datetime", "first"),
        purchase_sum=("purchase_sum", "first"),
        store_id=("store_id", "first"),
        regular_points_received=("regular_points_received", "first"),
        express_points_received=("express_points_received", "first"),
        regular_points_spent=("regular_points_spent", "first"),
        express_points_spent=("express_points_spent", "first"),
        n_products=("product_id", "nunique"),
        n_items=("product_quantity", "sum"),
    )
    return agg.reset_index(drop=True)


def purchase_features(tr: pd.DataFrame) -> pd.DataFrame:
    tr = tr.copy()
    tr["days_before"] = (REF_DATE - tr["dt"]).dt.total_seconds() / 86400
    tr["hour"] = tr["dt"].dt.hour
    tr["weekend"] = (tr["dt"].dt.dayofweek >= 5).astype(np.int8)
    tr["used_points"] = ((tr["regular_points_spent"] < 0) | (tr["express_points_spent"] < 0)).astype(np.int8)
    tr["got_express"] = (tr["express_points_received"] > 0).astype(np.int8)

    tr["client_id"] = tr["client_id"].astype(str)
    tr["store_id"] = tr["store_id"].astype(str)
    g = tr.groupby("client_id")
    f = pd.DataFrame({
        "n_trans": g.size(),
        "sum_total": g["purchase_sum"].sum(),
        "check_mean": g["purchase_sum"].mean(),
        "check_median": g["purchase_sum"].median(),
        "check_std": g["purchase_sum"].std(),
        "check_max": g["purchase_sum"].max(),
        "recency_days": g["days_before"].min(),
        "first_purchase_days": g["days_before"].max(),
        "n_stores": g["store_id"].nunique(),
        "products_per_trans": g["n_products"].mean(),
        "items_per_trans": g["n_items"].mean(),
        "regular_points_received": g["regular_points_received"].sum(),
        "express_points_received": g["express_points_received"].sum(),
        "regular_points_spent": -g["regular_points_spent"].sum(),
        "express_points_spent": -g["express_points_spent"].sum(),
        "share_trans_with_points_spent": g["used_points"].mean(),
        "share_trans_with_express": g["got_express"].mean(),
        "hour_mean": g["hour"].mean(),
        "share_weekend": g["weekend"].mean(),
    })
    span = (f["first_purchase_days"] - f["recency_days"]).clip(lower=1)
    f["avg_days_between"] = span / (f["n_trans"] - 1).clip(lower=1)

    # Activity in recent windows: trend matters for a reaction to an offer.
    for w in (7, 14, 30, 60):
        m = tr["days_before"] <= w
        gw = tr[m].groupby("client_id")
        f[f"n_trans_{w}d"] = gw.size()
        f[f"sum_{w}d"] = gw["purchase_sum"].sum()
    win_cols = [f"{k}_{w}d" for k in ("n_trans", "sum") for w in (7, 14, 30, 60)]
    f[win_cols] = f[win_cols].fillna(0)
    f["trend_30_vs_prev"] = f["sum_30d"] / (f["sum_60d"] - f["sum_30d"] + 1)

    # Share of spend in the favourite store: loyalty to one location.
    by_store = tr.groupby(["client_id", "store_id"])["purchase_sum"].sum()
    f["top_store_share"] = by_store.groupby(level=0).max() / f["sum_total"].replace(0, np.nan)
    return f


def client_features(clients: pd.DataFrame) -> pd.DataFrame:
    c = clients.set_index("client_id").copy()
    issue = pd.to_datetime(c["first_issue_date"])
    redeem = pd.to_datetime(c["first_redeem_date"])
    out = pd.DataFrame(index=c.index)
    out["age"] = c["age"].where(c["age"].between(14, 100))  # raw data has -7491 and 1901
    out["gender"] = c["gender"].astype("category")
    out["card_age_days"] = (REF_DATE - issue).dt.days
    out["days_to_first_redeem"] = (redeem - issue).dt.days
    out["has_redeemed"] = redeem.notna().astype(np.int8)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("data/features.parquet"))
    args = ap.parse_args()

    train = pd.read_csv(args.data_dir / "uplift_train.csv.gz")
    clients = pd.read_csv(args.data_dir / "clients.csv.gz")
    purchases = load_purchases(args.data_dir / "purchases.csv.gz")
    purchases = purchases[purchases["client_id"].isin(train["client_id"])].copy()
    for c in ("client_id", "transaction_id", "store_id", "product_id"):
        purchases[c] = purchases[c].cat.remove_unused_categories()

    tr = transaction_level(purchases)
    feats = (
        train.set_index("client_id")
        .join(client_features(clients))
        .join(purchase_features(tr))
    )
    feats["gender"] = feats["gender"].astype(str)
    stats = {"mean_receipt_rub": round(float(tr["purchase_sum"].mean()), 2),
             "median_receipt_rub": round(float(tr["purchase_sum"].median()), 2),
             "n_receipts": int(len(tr))}
    (args.out.parent / "purchase_stats.json").write_text(json.dumps(stats, indent=2))
    print(stats)
    feats.reset_index().to_parquet(args.out, index=False)
    print(f"saved {feats.shape} to {args.out}")


if __name__ == "__main__":
    main()
