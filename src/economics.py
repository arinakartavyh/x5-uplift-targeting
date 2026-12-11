"""From uplift scores to roubles: whom to send the SMS and what it earns.

1. Out-of-fold scores on dev choose the share of clients to contact.
2. That share is then applied to the untouched holdout, and the profit
   there is reported with a bootstrap confidence interval.

Economic inputs are assumptions, listed in ASSUMPTIONS and in the README.

Usage:
    python src/economics.py --features data/features.parquet --out reports
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklift.metrics import qini_curve

from models import MODELS, prepare_X

SEED = 42
FINAL_MODEL = "S-learner"  # best mean Qini AUC in cross-validation
SHARES = np.round(np.arange(0.05, 1.0001, 0.05), 2)

# Colours: validated categorical slots + neutral grey for the random baseline.
C = {"S-learner": "#257de0", "X-learner": "#f47230", "Class transformation": "#00b894",
     "T-learner": "#f2a600", "Response model (not uplift)": "#ee7fac", "random": "#8c8c8c"}


def assumptions(trans_check_mean: float) -> dict:
    return {
        "check_rub": round(trans_check_mean, 1),  # mean receipt of the 200k campaign clients
        "gross_margin": 0.25,                     # typical for grocery retail; assumption
        "contact_cost_rub": 3.0,                  # SMS + share of offer cost; assumption
        "base_clients": 1_000_000,                # size of the campaign base for scaling
    }


def incremental_rate(y, t) -> float:
    """Treated conversion minus control conversion in a group of clients."""
    return y[t == 1].mean() - y[t == 0].mean()


def profit_curve(y, t, score, value, cost, shares=SHARES) -> pd.DataFrame:
    """Profit per contacted base if we send SMS to the top `share` by score."""
    order = np.argsort(-score, kind="stable")
    y, t = y[order], t[order]
    n = len(y)
    rows = []
    for s in shares:
        k = int(round(s * n))
        d = incremental_rate(y[:k], t[:k])
        rows.append({"share": s, "incr_rate": d, "profit_per_client": s * (d * value - cost)})
    return pd.DataFrame(rows)


def oof_scores(dev: pd.DataFrame, model_name: str) -> np.ndarray:
    strata = dev["treatment_flg"].astype(str) + dev["target"].astype(str)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(dev))
    for fold, (tr, va) in enumerate(skf.split(dev, strata)):
        m = MODELS[model_name](seed=SEED + fold)
        m.fit(prepare_X(dev.iloc[tr]), dev["target"].values[tr], dev["treatment_flg"].values[tr])
        oof[va] = m.predict_uplift(prepare_X(dev.iloc[va]))
    return oof


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, default=Path("data/features.parquet"))
    ap.add_argument("--out", type=Path, default=Path("reports"))
    ap.add_argument("--stats", type=Path, default=Path("data/purchase_stats.json"),
                    help="receipt statistics written by src/features.py")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    fig_dir = args.out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    A = assumptions(json.loads(args.stats.read_text())["mean_receipt_rub"])
    value = A["check_rub"] * A["gross_margin"]
    cost = A["contact_cost_rub"]

    df = pd.read_parquet(args.features)
    strata = df["treatment_flg"].astype(str) + df["target"].astype(str)
    dev, hold = train_test_split(df, test_size=0.3, stratify=strata, random_state=SEED)
    dev, hold = dev.reset_index(drop=True), hold.reset_index(drop=True)

    # Step 1: choose the share on out-of-fold predictions (no holdout involved).
    oof = oof_scores(dev, FINAL_MODEL)
    cur_dev = profit_curve(dev["target"].values, dev["treatment_flg"].values, oof, value, cost)
    best_share = float(cur_dev.loc[cur_dev["profit_per_client"].idxmax(), "share"])
    cur_dev.to_csv(args.out / "profit_curve_dev_oof.csv", index=False)

    # Step 2: apply the chosen share to the holdout.
    scores = pd.read_parquet(args.out / "holdout_scores.parquet")
    assert (scores["client_id"].values == hold["client_id"].values).all()
    y, t, u = scores["target"].values, scores["treatment_flg"].values, scores[FINAL_MODEL].values
    cur_h = profit_curve(y, t, u, value, cost)
    cur_h.to_csv(args.out / "profit_curve_holdout.csv", index=False)

    def strategy_profits(idx):
        yy, tt, uu = y[idx], t[idx], u[idx]
        model = profit_curve(yy, tt, uu, value, cost, shares=[best_share]).iloc[0]["profit_per_client"]
        everyone = incremental_rate(yy, tt) * value - cost
        return model, everyone

    model_p, all_p = strategy_profits(np.arange(len(y)))
    rng = np.random.default_rng(SEED)
    boot = np.array([strategy_profits(rng.integers(0, len(y), len(y))) for _ in range(args.n_boot)])
    diff = boot[:, 0] - boot[:, 1]

    top = np.argsort(-u)[: int(round(best_share * len(u)))]
    res = {
        "assumptions": A,
        "value_per_incremental_buyer_rub": round(value, 2),
        "final_model": FINAL_MODEL,
        "share_chosen_on_dev_oof": best_share,
        "holdout_overall_uplift": round(incremental_rate(y, t), 4),
        "holdout_uplift_in_selected": round(incremental_rate(y[top], t[top]), 4),
        "profit_per_base_client_rub": {
            "model_targeting": round(model_p, 3),
            "send_to_everyone": round(all_p, 3),
            "model_minus_everyone": round(model_p - all_p, 3),
            "model_minus_everyone_95ci": [round(np.percentile(diff, 2.5), 3), round(np.percentile(diff, 97.5), 3)],
            "share_of_bootstrap_where_model_wins": round(float((diff > 0).mean()), 3),
        },
        "per_1m_clients_rub": {
            "model_targeting": round(model_p * A["base_clients"]),
            "send_to_everyone": round(all_p * A["base_clients"]),
            "sms_sent_model": int(best_share * A["base_clients"]),
            "sms_sent_everyone": A["base_clients"],
        },
    }

    # Sensitivity: does the conclusion survive other cost / margin assumptions?
    sens = []
    for margin in (0.15, 0.25, 0.35):
        for c in (1.0, 2.0, 3.0, 5.0):
            v = A["check_rub"] * margin
            cd = profit_curve(dev["target"].values, dev["treatment_flg"].values, oof, v, c)
            s = float(cd.loc[cd["profit_per_client"].idxmax(), "share"])
            mh = profit_curve(y, t, u, v, c, shares=[s]).iloc[0]["profit_per_client"]
            ah = incremental_rate(y, t) * v - c
            sens.append({"gross_margin": margin, "contact_cost_rub": c, "share_chosen": s,
                         "model_rub_per_1m": round(mh * 1e6), "everyone_rub_per_1m": round(ah * 1e6),
                         "gain_rub_per_1m": round((mh - max(ah, 0)) * 1e6)})
    pd.DataFrame(sens).to_csv(args.out / "sensitivity.csv", index=False)
    json.dump(res, open(args.out / "economics.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print(pd.DataFrame(sens).to_string(index=False))

    plot_qini(scores, fig_dir / "qini_holdout.png")
    plot_profit(cur_h, incremental_rate(y, t) * value - cost, best_share, A, fig_dir / "profit_holdout.png")
    plot_deciles(y, t, u, fig_dir / "uplift_by_decile.png")


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb")
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors="#555555")
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_qini(scores, path):
    y, t = scores["target"].values, scores["treatment_flg"].values
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    n = len(y)
    for name in MODELS:
        x, q = qini_curve(y, scores[name].values, t)
        ax.plot(x / n, q, color=C[name], lw=2, label=name)
    x, q = qini_curve(y, np.random.default_rng(0).random(n), t)
    ax.plot([0, 1], [0, q[-1]], color=C["random"], lw=1.5, ls="--", label="Random targeting")
    ax.set_xlabel("Share of holdout clients contacted, sorted by score")
    ax.set_ylabel("Incremental buyers (Qini)")
    ax.set_title("Qini curves on the holdout (60,012 clients)", loc="left", fontsize=11)
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_profit(cur, all_profit, best_share, A, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    scale = A["base_clients"] / 1e6
    ax.plot(np.r_[0, cur["share"]], np.r_[0, cur["profit_per_client"]] * scale, color=C["S-learner"], lw=2, marker="o", ms=4,
            label="S-learner targeting")
    ax.plot([0, 1], [0, all_profit * scale], color=C["random"], lw=1.5, ls="--", label="Random targeting")
    ax.axvline(best_share, color="#555555", lw=0.8, ls=":")
    ax.text(best_share + 0.01, ax.get_ylim()[1] * 0.95, f"chosen on dev: {best_share:.0%}",
            fontsize=8, color="#555555", va="top")
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.set_xlabel("Share of clients who receive the SMS")
    ax.set_ylabel("Profit, million RUB per 1M clients")
    ax.set_title(f"Campaign profit on the holdout (margin {A['gross_margin']:.0%}, "
                 f"contact cost {A['contact_cost_rub']:.0f} RUB)", loc="left", fontsize=11)
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_deciles(y, t, u, path):
    dec = pd.qcut(pd.Series(-u).rank(method="first"), 10, labels=False)
    rows = [incremental_rate(y[dec == d], t[dec == d]) for d in range(10)]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    ax.bar(np.arange(1, 11), np.array(rows) * 100, color=C["S-learner"], width=0.7)
    ax.axhline(incremental_rate(y, t) * 100, color=C["random"], ls="--", lw=1.2)
    ax.text(10.4, incremental_rate(y, t) * 100, " average", fontsize=8, color="#555555", va="center")
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Decile of predicted uplift (1 = highest)")
    ax.set_ylabel("Observed uplift, p.p.")
    ax.set_title("Observed uplift by decile on the holdout, S-learner", loc="left", fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
