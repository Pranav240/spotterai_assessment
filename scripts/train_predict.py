"""Train the final model on all clean development data and write every output file.

Outputs
    validation_predictions.csv            load_id,predicted_rate (12,000 rows)
    data/december_chart_inputs.csv        predicted_rate column filled (31 rows)
    reports/model_summary.json            coefficients, feature importance, data-quality counts

Usage:  python scripts/train_predict.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from freight.data import (  # noqa: E402
    DECEMBER_FILE, TEMPLATE_FILE, Cleaner, city_table, daily_market_table, load_raw,
)
from freight.features import ENSEMBLE_MEMBERS, FEATURE_SETS, LINEAR_TERMS, build_features  # noqa: E402
from freight.model import EnsembleRateModel, find_label_outliers, log_target  # noqa: E402

OUT_PREDICTIONS = ROOT / "validation_predictions.csv"
REPORTS = ROOT / "reports"


def main() -> None:
    train, validation, december = load_raw()

    # Lookups built from feature columns only (no labels): city coordinates and the
    # daily market_index / quote_signal level for every date (Jan-Dec 2025).
    cities = city_table(train, validation)
    daily = daily_market_table(train, validation)

    cleaner = Cleaner().fit(train)
    tr = cleaner.transform(train, cities, daily)
    va = cleaner.transform(validation, cities, daily)
    de = cleaner.transform(december.drop(columns="predicted_rate"), cities, daily)

    X_tr, X_va, X_de = build_features(tr), build_features(va), build_features(de)
    y_tr = log_target(tr)

    # 1) drop corrupted labels (x2-x5 / x0.2-x0.5 scaling errors) found by an out-of-fold screen
    outlier = find_label_outliers(X_tr[FEATURE_SETS["core+seasonal+t"]], y_tr)
    print(f"label outliers removed: {outlier.sum()} of {len(outlier)} ({outlier.mean():.2%})")

    # 2) fit the final ensemble on all clean Jan-Oct loads
    model = EnsembleRateModel(ENSEMBLE_MEMBERS, LINEAR_TERMS).fit(X_tr[~outlier], y_tr[~outlier])

    # 3) validation predictions, in template order
    pred_va = pd.Series(model.predict_rate(X_va), index=validation["load_id"])
    template = pd.read_csv(TEMPLATE_FILE)
    template["predicted_rate"] = template["load_id"].map(pred_va).round(2)
    assert len(template) == 12_000 and template["predicted_rate"].notna().all()
    assert (template["predicted_rate"] > 0).all()
    template[["load_id", "predicted_rate"]].to_csv(OUT_PREDICTIONS, index=False)
    print(f"wrote {OUT_PREDICTIONS.name}: {len(template):,} rows, "
          f"rate range {template.predicted_rate.min():.2f}-{template.predicted_rate.max():.2f}")

    # 4) December chart: fixed lane, only the date changes. Missing market_index /
    #    quote_signal are the observed same-date daily means from validation.csv.
    december["predicted_rate"] = np.round(model.predict_rate(X_de), 2)
    december["date"] = december["date"].dt.strftime("%Y-%m-%d")
    december.to_csv(DECEMBER_FILE, index=False)
    print(f"wrote {DECEMBER_FILE.relative_to(ROOT)}: "
          f"{december.predicted_rate.min():.2f}-{december.predicted_rate.max():.2f}")

    # 5) summary for the report
    importance = pd.concat(
        {n: m.feature_importance() for n, m in model.models_.items()}, axis=1
    ).mean(axis=1).sort_values(ascending=False)
    summary = {
        "n_train_rows": int(len(tr)),
        "n_label_outliers_removed": int(outlier.sum()),
        "data_quality": {
            "negative_weight_train": int(tr["weight_negative"].sum()),
            "missing_weight_train": int(tr["weight_missing"].sum()),
            "missing_market_index_train": int(tr["market_index_missing"].sum()),
            "negative_weight_validation": int(va["weight_negative"].sum()),
            "missing_weight_validation": int(va["weight_missing"].sum()),
            "missing_market_index_validation": int(va["market_index_missing"].sum()),
            "validation_loads_with_unseen_city": int(
                (~validation["pickup"].isin(set(train.pickup) | set(train.delivery))
                 | ~validation["delivery"].isin(set(train.pickup) | set(train.delivery))).sum()),
        },
        "linear_coefficients": model.coefficients().round(5).to_dict(),
        "gbm_feature_importance": importance.round(4).to_dict(),
        "december_predictions": december[["date", "predicted_rate"]].to_dict("records"),
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "model_summary.json").write_text(json.dumps(summary, indent=2))
    print(model.coefficients().round(4))


if __name__ == "__main__":
    main()
