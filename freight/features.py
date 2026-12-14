"""Feature engineering.

City identity is deliberately NOT used as a categorical feature: 8 cities in the
validation file (12% of its loads) never appear in training. Regional price
effects are learned from coordinates instead, which generalise to new cities.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

START = pd.Timestamp("2025-01-01")
EARTH_RADIUS_MI = 3958.8

EQUIPMENT_CODES = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_MI * np.arcsin(np.sqrt(a))


def calendar_features(dates: pd.Series) -> pd.DataFrame:
    dates = pd.to_datetime(dates)
    quarter_start = dates.dt.to_period("Q").dt.start_time
    quarter_end = dates.dt.to_period("Q").dt.end_time.dt.normalize()
    return pd.DataFrame(
        {
            "dow": dates.dt.dayofweek,
            "dom": dates.dt.day,
            "month_of_quarter": (dates.dt.month - 1) % 3 + 1,
            "day_of_quarter": (dates - quarter_start).dt.days,
            "days_to_quarter_end": (quarter_end - dates).dt.days,
            "t": (dates - START).dt.days,
        },
        index=dates.index,
    )


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Model matrix from a cleaned frame (see data.Cleaner)."""
    f = pd.DataFrame(index=frame.index)
    f["distance"] = frame["distance"]
    f["log_distance"] = np.log(frame["distance"])
    f["equipment"] = frame["equipment"].map(EQUIPMENT_CODES).astype(int)
    f["weight"] = frame["weight"]
    f["weight_capped"] = frame["weight_capped"]

    f["market_index"] = frame["market_index"]
    f["mi_day"] = frame["mi_day"]
    f["quote_signal"] = frame["quote_signal"]
    f["qs_day"] = frame["qs_day"]
    f["qs_dev"] = frame["quote_signal"] - frame["qs_day"]

    for col in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        f[col] = frame[col]
    straight = haversine(frame["pickup_lat"], frame["pickup_lon"], frame["delivery_lat"], frame["delivery_lon"])
    f["circuity"] = frame["distance"] / np.maximum(straight, 1.0)
    f["d_lat"] = frame["delivery_lat"] - frame["pickup_lat"]
    f["d_lon"] = frame["delivery_lon"] - frame["pickup_lon"]

    f = f.join(calendar_features(frame["date"]))
    # Linear-part terms (see HybridRateModel)
    f["log_mi"] = np.log(frame["market_index"])
    f["log_mi_day"] = np.log(frame["mi_day"])
    f["qend_ramp"] = np.clip((RAMP_DAYS - f["days_to_quarter_end"]) / RAMP_DAYS, 0, None)
    f["qend_ramp_sq"] = f["qend_ramp"] ** 2
    f["t100"] = f["t"] / 100.0
    return f


RAMP_DAYS = 28  # rates climb over the last ~4 weeks of each quarter (found in EDA)

# ---- final model specification -------------------------------------------------------
# Linear (extrapolating) part: market level, quarter-end ramp, time trend.
LINEAR_TERMS = ["log_mi", "qend_ramp", "qend_ramp_sq", "t100"]
# GBM part: lane geometry, distance, equipment, weight. No date / trend features.
STRUCTURAL = [
    "distance", "log_distance", "equipment", "weight", "weight_capped",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "circuity", "d_lat", "d_lon",
]
# Ensemble members differ only in how quote_signal / market context enters the GBM;
# averaging them was the most stable choice across the three backtest folds.
ENSEMBLE_MEMBERS = {
    "struct": STRUCTURAL,
    "struct+qs": STRUCTURAL + ["quote_signal"],
    "struct+qs_dev": STRUCTURAL + ["qs_dev"],
    "struct+qs+market+dow+ramp": STRUCTURAL + ["quote_signal", "market_index", "dow", "qend_ramp"],
}


# Feature sets compared in validation. "core" has no calendar trend terms.
CORE = [
    "distance", "log_distance", "equipment", "weight", "weight_capped",
    "market_index", "quote_signal",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "circuity", "d_lat", "d_lon",
    "dow",
]
SEASONAL = ["month_of_quarter", "day_of_quarter", "days_to_quarter_end", "dom"]
FEATURE_SETS = {
    "core": CORE,
    "core+seasonal": CORE + SEASONAL,
    "core+seasonal+t": CORE + SEASONAL + ["t"],
    "core+seasonal+daily": CORE + SEASONAL + ["mi_day", "qs_day"],
}
