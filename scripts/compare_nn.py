"""Neural-network comparison on the same time-based backtest folds as validate.py.

A multilayer perceptron (scikit-learn MLPRegressor, ReLU, Adam, early stopping) is trained
on standardised features to predict log(rate/mile), using the same cleaning, outlier removal,
folds and metrics as the main model. Two variants:

    MLP (all features)    - same information as the final model, incl. market_index,
                            quarter-end ramp and time trend terms
    MLP (no trend term)   - without the linear time index

Usage:  python scripts/compare_nn.py     -> reports/nn_results.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from validate import FOLDS, prepare  # noqa: E402
from freight.features import FEATURE_SETS, LINEAR_TERMS  # noqa: E402
from freight.model import find_label_outliers, metrics  # noqa: E402

NUMERIC_ALL = [c for c in FEATURE_SETS["core+seasonal"] if c != "equipment"] + LINEAR_TERMS
VARIANTS = {
    "Neural net (MLP), all features incl. trend": NUMERIC_ALL,
    "Neural net (MLP), no trend term": [c for c in NUMERIC_ALL if c != "t100"],
}
SEEDS = (0, 1, 2)


def make_mlp(numeric: list[str], seed: int):
    pre = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("eq", OneHotEncoder(), ["equipment"]),
    ])
    mlp = MLPRegressor(hidden_layer_sizes=(128, 64, 32), activation="relu", alpha=1e-4,
                       learning_rate_init=1e-3, batch_size=256, max_iter=200,
                       early_stopping=True, validation_fraction=0.1, n_iter_no_change=12,
                       random_state=seed)
    return make_pipeline(pre, mlp)


def main() -> None:
    clean, X, y = prepare()
    outlier = find_label_outliers(X[FEATURE_SETS["core+seasonal+t"]], y)
    rng = np.random.default_rng(7)  # same held-out cities as validate.py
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
        fit, te_clean = tr & ~outlier, te & ~outlier
        for vname, numeric in VARIANTS.items():
            t0 = time.time()
            cols = numeric + ["equipment"]
            log_pred = np.mean([make_mlp(numeric, s).fit(X.loc[fit, cols], y[fit]).predict(X.loc[te_clean, cols])
                                for s in SEEDS], axis=0)
            pred = np.exp(log_pred) * X.loc[te_clean, "distance"].to_numpy()
            m = metrics(clean.loc[te_clean, "posted_rate"], pred)
            rows.append({"fold": name, "model": vname, **{f"clean_{k}": v for k, v in m.items()}})
            print(f"{name:17s} | {vname:44s} | MAE {m['MAE']:6.2f} MAPE {m['MAPE_%']:5.2f}% "
                  f"bias {m['bias_%']:+5.2f}% [{time.time()-t0:.0f}s]", flush=True)

    pd.DataFrame(rows).to_csv(ROOT / "reports" / "nn_results.csv", index=False)


if __name__ == "__main__":
    main()
