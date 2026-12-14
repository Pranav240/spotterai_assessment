"""EDA figures used in the report (reports/figures/*.png) + key data-quality counts.

Usage:  python scripts/eda.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import lightgbm as lgb  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from freight.data import Cleaner, city_table, daily_market_table, load_raw  # noqa: E402
from freight.features import FEATURE_SETS, LINEAR_TERMS, STRUCTURAL, build_features  # noqa: E402
from freight.model import find_label_outliers, log_target  # noqa: E402

FIG = ROOT / "reports" / "figures"
TEAL, ORANGE, GREY = "#064A56", "#E07A1F", "#9DAFB3"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E3E9EA", linewidth=0.8)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    train, validation, _ = load_raw()
    cities, daily = city_table(train, validation), daily_market_table(train, validation)
    tr = Cleaner().fit(train).transform(train, cities, daily)
    X, y = build_features(tr), log_target(tr)
    outlier = find_label_outliers(X[FEATURE_SETS["core+seasonal+t"]], y)

    # 1. corrupted labels
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    ax.scatter(tr.distance[~outlier], tr.posted_rate[~outlier], s=2, alpha=0.15, color=TEAL, label="clean")
    ax.scatter(tr.distance[outlier], tr.posted_rate[outlier], s=6, color=ORANGE,
               label=f"corrupted label ({outlier.sum()}, {outlier.mean():.1%})")
    ax.set_yscale("log"); ax.set_xlabel("distance (mi)"); ax.set_ylabel("posted_rate ($, log)")
    ax.set_title("Label outliers: rates scaled x2-x5 or x0.2-x0.5", loc="left", fontweight="bold")
    ax.legend(markerscale=3, frameon=False); style(ax); fig.tight_layout()
    fig.savefig(FIG / "outliers.png"); plt.close(fig)

    # 2. time structure: daily rate level after removing lane/weight/equipment effects
    ok = ~outlier
    g = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, objective="huber", alpha=0.05,
                          verbose=-1).fit(X.loc[ok, STRUCTURAL], y[ok])
    resid = (y - g.predict(X[STRUCTURAL]))[ok]
    level = resid.groupby(tr.date[ok]).mean()
    D = build_features(pd.DataFrame({  # daily frame Jan-Dec for the linear part
        "date": daily.index, "market_index": daily.mi_day.values, "mi_day": daily.mi_day.values,
        "quote_signal": daily.qs_day.values, "qs_day": daily.qs_day.values, "distance": 1.0,
        "equipment": "Dry Van", "weight": 30000.0, "weight_capped": 0, "pickup_lat": 0.0,
        "pickup_lon": 0.0, "delivery_lat": 0.0, "delivery_lon": 0.0}).set_index(daily.index))
    Z = np.c_[np.ones(len(D)), D[LINEAR_TERMS]]
    in_train = D.index <= tr.date.max()
    beta = np.linalg.lstsq(Z[in_train], level.reindex(D.index[in_train]).values, rcond=None)[0]
    fitted = pd.Series(Z @ beta, index=D.index)
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    for q_end in pd.to_datetime(["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]):
        ax.axvspan(q_end - pd.Timedelta(days=27), q_end + pd.Timedelta(days=1), color=ORANGE, alpha=0.08)
    ax.plot(level.index, level.values, color=GREY, lw=1, label="observed daily rate level (train)")
    ax.plot(fitted.index[in_train], fitted[in_train], color=TEAL, lw=2,
            label="linear part: 0.14*log(market_index) + quarter-end ramp + trend")
    ax.plot(fitted.index[~in_train], fitted[~in_train], color=TEAL, lw=2, ls="--",
            label="same, extrapolated to Nov-Dec (market_index from validation.csv)")
    ax.axvline(pd.Timestamp("2025-11-01"), color="black", lw=0.8)
    ax.text(pd.Timestamp("2025-11-03"), ax.get_ylim()[1] * 0.9, "forecast period", fontsize=9)
    ax.set_ylabel("log rate-per-mile vs lane baseline")
    ax.set_title("Time structure: weekly market cycle, quarter-end ramps (shaded), upward trend",
                 loc="left", fontweight="bold", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower right"); style(ax); fig.tight_layout()
    fig.savefig(FIG / "time_structure.png"); plt.close(fig)

    # 3. split diagram
    folds = [("Fold 1", "2025-01-01", "2025-05-01", "2025-07-01"),
             ("Fold 2", "2025-01-01", "2025-07-01", "2025-09-01"),
             ("Fold 3", "2025-01-01", "2025-09-01", "2025-11-01"),
             ("Final", "2025-01-01", "2025-11-01", "2026-01-01")]
    fig, ax = plt.subplots(figsize=(9, 2.6), dpi=150)
    for i, (name, a, b, c) in enumerate(folds[::-1]):
        a, b, c = map(pd.Timestamp, (a, b, c))
        ax.barh(i, (b - a).days, left=a, color=TEAL, height=0.55)
        ax.barh(i, (c - b).days, left=b, color=ORANGE if name != "Final" else "#B0413E", height=0.55)
    ax.set_yticks(range(4)); ax.set_yticklabels([f[0] for f in folds[::-1]])
    from matplotlib.patches import Patch
    handles = [Patch(color=TEAL, label="train (expanding window)"),
               Patch(color=ORANGE, label="backtest (next 2 months)"),
               Patch(color="#B0413E", label="final: predict validation.csv (Nov-Dec)")]
    ax.legend(handles=handles, frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.25))
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
    fig.savefig(FIG / "split.png"); plt.close(fig)

    stats = {"label_outliers": int(outlier.sum()), "linear_fit_daily": dict(zip(["c"] + LINEAR_TERMS, beta.round(4)))}
    (ROOT / "reports" / "eda_stats.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main()
