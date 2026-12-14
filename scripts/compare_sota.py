"""Compare the final model with recent state-of-the-art tabular learners on the same backtests.

Literature basis
* TabArena (NeurIPS 2025 D&B): tuned CatBoost is the strongest single GBDT; tuned + ensembled
  TabM / RealMLP match or beat GBDTs; TabPFN-2.5/3 lead overall but target <=50k rows and need a GPU.
* TabM (Gorishniy et al., ICLR 2025): MLP + parameter-efficient ensembling.
* TabReD (Rubachev et al., ICLR 2025): on time-based splits most new architectures show no clear gain.

Each learner replaces LightGBM as the residual learner inside the same hybrid (identical linear
market/ramp/trend part, features, cleaning and folds), so only the learner differs.

Usage:  python scripts/compare_sota.py [--tabm]   -> reports/sota_results.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from validate import FOLDS, prepare  # noqa: E402
from freight.features import ENSEMBLE_MEMBERS, FEATURE_SETS, LINEAR_TERMS  # noqa: E402
from freight.model import EnsembleRateModel, HybridRateModel, find_label_outliers, metrics  # noqa: E402


def main(with_tabm: bool) -> None:
    clean, X, y = prepare()
    outlier = find_label_outliers(X[FEATURE_SETS["core+seasonal+t"]], y)
    rng = np.random.default_rng(7)
    all_cities = sorted(set(clean["pickup"]) | set(clean["delivery"]))
    held = list(rng.choice(all_cities, size=8, replace=False))
    scenarios = [(n, s, e, None) for n, s, e in FOLDS] + [("F3 unseen cities", "2025-09-01", "2025-11-01", held)]

    rows = []
    for name, start, end, holdout in scenarios:
        tr = clean["date"] < start
        te = (clean["date"] >= start) & (clean["date"] < end)
        if holdout is not None:
            touches = clean["pickup"].isin(holdout) | clean["delivery"].isin(holdout)
            tr &= ~touches
            te &= touches
        fit, tc = tr & ~outlier, te & ~outlier
        actual, dist = clean.loc[tc, "posted_rate"].to_numpy(), X.loc[tc, "distance"].to_numpy()

        logp = {}
        t0 = time.time()
        logp["FINAL: hybrid ensemble, LightGBM (4 members)"] = EnsembleRateModel(
            ENSEMBLE_MEMBERS, LINEAR_TERMS).fit(X[fit], y[fit]).predict_log_rpm(X[tc])
        logp["Hybrid with CatBoost (3 seeds)"] = HybridRateModel(
            ENSEMBLE_MEMBERS["struct+qs"], LINEAR_TERMS, learner="catboost").fit(X[fit], y[fit]).predict_log_rpm(X[tc])
        if with_tabm and name == "F3 Sep-Oct":
            logp["Hybrid with TabM (ICLR 2025, 1 seed)"] = HybridRateModel(
                ENSEMBLE_MEMBERS["struct+qs"], LINEAR_TERMS, seeds=(0,), learner="tabm").fit(X[fit], y[fit]).predict_log_rpm(X[tc])
        fin, cat = logp["FINAL: hybrid ensemble, LightGBM (4 members)"], logp["Hybrid with CatBoost (3 seeds)"]
        logp["Blend: final + CatBoost as 5th member"] = (4 * fin + cat) / 5
        logp["Blend: final 50% + CatBoost 50%"] = (fin + cat) / 2

        for model, lp in logp.items():
            m = metrics(actual, np.exp(lp) * dist)
            rows.append({"fold": name, "model": model, **{f"clean_{k}": v for k, v in m.items()}})
            print(f"{name:17s} | {model:46s} | MAE {m['MAE']:6.2f} MAPE {m['MAPE_%']:5.3f}% bias {m['bias_%']:+5.2f}%",
                  flush=True)
        print(f"  [{time.time()-t0:.0f}s]", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "reports" / "sota_results.csv", index=False)
    piv = out[out.fold.isin([f[0] for f in FOLDS])].pivot(index="model", columns="fold", values="clean_MAPE_%")
    piv["mean_3_folds"] = piv.mean(axis=1)
    print(piv.round(3).sort_values("mean_3_folds").to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tabm", action="store_true", help="also run TabM on fold 3 (~6 min on CPU)")
    main(parser.parse_args().tabm)
