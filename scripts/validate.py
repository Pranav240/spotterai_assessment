"""Time-based validation of the development data (train_test.csv).

The final task is to predict Nov-Dec 2025 from Jan-Oct 2025, i.e. a 2-month-ahead
forecast. Random K-fold would leak future market states into training, so we use
rolling-origin (expanding window) backtests with a 2-month horizon:

    fold 1: train Jan-Apr -> test May-Jun
    fold 2: train Jan-Jun -> test Jul-Aug
    fold 3: train Jan-Aug -> test Sep-Oct   (Sep is a quarter-end month, like December)

Fold 3 is repeated with 8 cities removed from training (12% of validation loads touch
cities never seen in training), to measure how well the model generalises to new cities.

Metrics are reported on clean test labels (corrupted labels can't be predicted by any
model) and on all test labels.

Usage:  python scripts/validate.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from freight.data import Cleaner, city_table, daily_market_table, load_raw  # noqa: E402
from freight.features import (  # noqa: E402
    ENSEMBLE_MEMBERS, FEATURE_SETS, LINEAR_TERMS, build_features,
)
from freight.model import (  # noqa: E402
    EnsembleRateModel, HybridRateModel, RateModel, find_label_outliers, log_target, metrics,
)

REPORTS = ROOT / "reports"
FOLDS = [
    ("F1 May-Jun", "2025-05-01", "2025-07-01"),
    ("F2 Jul-Aug", "2025-07-01", "2025-09-01"),
    ("F3 Sep-Oct", "2025-09-01", "2025-11-01"),
]


def prepare():
    train, validation, december = load_raw()
    cities = city_table(train, validation)
    daily = daily_market_table(train, validation)
    cleaner = Cleaner().fit(train)
    clean = cleaner.transform(train, cities, daily)
    X = build_features(clean)
    y = log_target(clean)
    return clean, X, y


def baseline_predict(train_frame, y_train, test_frame):
    """Median rate-per-mile per equipment x distance band."""
    bands = [0, 250, 500, 1000, 1500, 2000, 5000]
    key_tr = train_frame["equipment"] + pd.cut(train_frame["distance"], bands).astype(str)
    key_te = test_frame["equipment"] + pd.cut(test_frame["distance"], bands).astype(str)
    table = np.exp(y_train).groupby(key_tr).median()
    return key_te.map(table).to_numpy() * test_frame["distance"].to_numpy()


def run(quick: bool) -> pd.DataFrame:
    clean, X, y = prepare()
    seeds = (0,) if quick else (0, 1, 2)
    t_start = time.time()
    outlier = find_label_outliers(X[FEATURE_SETS["core+seasonal+t"]], y)
    print(f"label outliers flagged: {outlier.sum()} ({outlier.mean():.2%})  [{time.time()-t_start:.0f}s]")

    variants = {
        "Baseline: median $/mile by equipment x distance band": None,
        "GBM only, no calendar features": lambda: RateModel(FEATURE_SETS["core"], seeds=seeds),
        "GBM only + calendar + time index": lambda: RateModel(FEATURE_SETS["core+seasonal+t"], seeds=seeds),
        "Hybrid (linear market/ramp/trend + GBM)": lambda: HybridRateModel(
            ENSEMBLE_MEMBERS["struct+qs"], LINEAR_TERMS, seeds=seeds),
        "FINAL: hybrid ensemble (4 members)": lambda: EnsembleRateModel(
            ENSEMBLE_MEMBERS, LINEAR_TERMS, seeds=seeds),
    }

    rows = []
    rng = np.random.default_rng(7)
    all_cities = sorted(set(clean["pickup"]) | set(clean["delivery"]))
    held_cities = list(rng.choice(all_cities, size=8, replace=False))

    scenarios = [(name, s, e, None) for name, s, e in FOLDS]
    scenarios.append(("F3 unseen cities", "2025-09-01", "2025-11-01", held_cities))

    for name, start, end, holdout in scenarios:
        tr_mask = clean["date"] < start
        te_mask = (clean["date"] >= start) & (clean["date"] < end)
        if holdout is not None:
            touches = clean["pickup"].isin(holdout) | clean["delivery"].isin(holdout)
            tr_mask &= ~touches
            te_mask &= touches
        fit_mask = tr_mask & ~outlier
        te_clean = te_mask & ~outlier
        actual_all = clean.loc[te_mask, "posted_rate"].to_numpy()
        actual_clean = clean.loc[te_clean, "posted_rate"].to_numpy()

        for vname, make in variants.items():
            t0 = time.time()
            if make is None:
                pred = baseline_predict(clean[fit_mask], y[fit_mask], clean[te_mask])
            else:
                model = make().fit(X[fit_mask], y[fit_mask])
                pred = model.predict_rate(X[te_mask])
            pred = pd.Series(pred, index=clean.index[te_mask])
            m_clean = metrics(actual_clean, pred[te_clean[te_mask]].to_numpy())
            m_all = metrics(actual_all, pred.to_numpy())
            row = {"fold": name, "model": vname, "n_test": int(te_mask.sum()),
                   **{f"clean_{k}": v for k, v in m_clean.items()},
                   **{f"all_{k}": v for k, v in m_all.items()}}
            rows.append(row)
            print(f"{name:18s} | {vname:52s} | clean MAE {m_clean['MAE']:7.2f}  MAPE {m_clean['MAPE_%']:5.2f}%"
                  f"  bias {m_clean['bias_%']:+5.2f}% | all MAE {m_all['MAE']:7.2f}  [{time.time()-t0:.0f}s]")

    # Effect of label cleaning on the main fold (same model, trained with vs without outliers).
    tr_mask = clean["date"] < "2025-09-01"
    te_mask = (clean["date"] >= "2025-09-01") & ~outlier
    for label, mask, objective in [("with outliers, L2 loss", tr_mask, "regression"),
                                   ("with outliers, Huber loss", tr_mask, "huber"),
                                   ("outliers removed, Huber loss", tr_mask & ~outlier, "huber")]:
        m = HybridRateModel(ENSEMBLE_MEMBERS["struct+qs"], LINEAR_TERMS, seeds=seeds)
        m.params["objective"] = objective
        m.fit(X[mask], y[mask])
        met = metrics(clean.loc[te_mask, "posted_rate"], m.predict_rate(X[te_mask]))
        rows.append({"fold": "F3 cleaning ablation", "model": label, "n_test": int(te_mask.sum()),
                     **{f"clean_{k}": v for k, v in met.items()}})
        print(f"cleaning ablation | {label:32s} | clean MAE {met['MAE']:7.2f} MAPE {met['MAPE_%']:5.2f}%")

    out = pd.DataFrame(rows)
    REPORTS.mkdir(exist_ok=True)
    out.to_csv(REPORTS / "backtest_results.csv", index=False)
    meta = {"outliers_flagged": int(outlier.sum()), "outlier_share": float(outlier.mean()),
            "held_out_cities": held_cities}
    (REPORTS / "backtest_meta.json").write_text(json.dumps(meta, indent=2))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="single seed")
    run(parser.parse_args().quick)
