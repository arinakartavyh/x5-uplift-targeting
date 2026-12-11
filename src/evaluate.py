"""Compare uplift models with cross-validation, then check the best ones
on a holdout that was never used for model selection.

Usage:
    python src/evaluate.py --features data/features.parquet --out reports
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklift.metrics import qini_auc_score, uplift_at_k, uplift_auc_score

from models import MODELS, prepare_X

SEED = 42


def metrics(y, t, uplift) -> dict:
    return {
        "qini_auc": qini_auc_score(y, uplift, t),
        "uplift_auc": uplift_auc_score(y, uplift, t),
        "uplift@10%": uplift_at_k(y, uplift, t, strategy="overall", k=0.1),
        "uplift@30%": uplift_at_k(y, uplift, t, strategy="overall", k=0.3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, default=Path("data/features.parquet"))
    ap.add_argument("--out", type=Path, default=Path("reports"))
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.features)
    # Stratify by treatment x target so every part keeps the same 4 groups.
    strata = df["treatment_flg"].astype(str) + df["target"].astype(str)
    dev, hold = train_test_split(df, test_size=0.3, stratify=strata, random_state=SEED)
    dev, hold = dev.reset_index(drop=True), hold.reset_index(drop=True)
    print(f"dev {len(dev)}, holdout {len(hold)}")

    # 1. Cross-validation on dev: model selection only.
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=SEED)
    strata_dev = dev["treatment_flg"].astype(str) + dev["target"].astype(str)
    rows = []
    for fold, (tr_idx, va_idx) in enumerate(skf.split(dev, strata_dev)):
        tr, va = dev.iloc[tr_idx], dev.iloc[va_idx]
        Xtr, Xva = prepare_X(tr), prepare_X(va)
        for name, cls in MODELS.items():
            m = cls(seed=SEED + fold).fit(Xtr, tr["target"].values, tr["treatment_flg"].values)
            u = m.predict_uplift(Xva)
            rows.append({"model": name, "fold": fold,
                         **metrics(va["target"].values, va["treatment_flg"].values, u)})
            print(fold, name, round(rows[-1]["qini_auc"], 4))
    cv = pd.DataFrame(rows)
    cv.to_csv(args.out / "cv_folds.csv", index=False)
    summary = cv.groupby("model").agg(["mean", "std"]).drop(columns="fold")
    summary = summary.sort_values(("qini_auc", "mean"), ascending=False)
    print(summary.round(4).to_string())
    summary.round(4).to_csv(args.out / "cv_summary.csv")

    # 2. Refit every model on all of dev, score the untouched holdout.
    Xdev, Xh = prepare_X(dev), prepare_X(hold)
    scores = pd.DataFrame({"client_id": hold["client_id"],
                           "treatment_flg": hold["treatment_flg"],
                           "target": hold["target"]})
    hold_rows = []
    for name, cls in MODELS.items():
        m = cls(seed=SEED).fit(Xdev, dev["target"].values, dev["treatment_flg"].values)
        u = m.predict_uplift(Xh)
        scores[name] = u
        hold_rows.append({"model": name, **metrics(hold["target"].values, hold["treatment_flg"].values, u)})
        if name == "S-learner":
            imp = pd.Series(m.m.booster_.feature_importance("gain"), index=m.m.booster_.feature_name())
            (imp / imp.sum()).sort_values(ascending=False).round(4).rename("gain_share").to_csv(
                args.out / "feature_importance_s_learner.csv")
    holdout = pd.DataFrame(hold_rows).set_index("model").round(4)
    print(holdout.to_string())
    holdout.to_csv(args.out / "holdout_metrics.csv")
    scores.to_parquet(args.out / "holdout_scores.parquet", index=False)

    overall = (hold.loc[hold.treatment_flg == 1, "target"].mean()
               - hold.loc[hold.treatment_flg == 0, "target"].mean())
    json.dump({"n_dev": len(dev), "n_holdout": len(hold), "holdout_ate": overall},
              open(args.out / "split_info.json", "w"), indent=2)


if __name__ == "__main__":
    main()
