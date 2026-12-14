"""Loading and cleaning of the raw load files.

Data-quality issues handled here (all found during EDA, see scripts/eda.py):

* ``weight`` has ~0.6% negative values whose magnitudes follow the normal weight
  distribution -> sign-entry errors, fixed with ``abs()``.
* ``weight`` has ~0.6% missing values -> imputed with the training median per
  equipment type (a flag column is kept).
* ``weight`` is clipped to [5,000, 47,500] lb by the source system; values are kept
  as-is (a capped flag is kept) because the cap is applied consistently everywhere.
* ``market_index`` has ~0.8% missing values. The index is a daily market level
  (std of daily means 0.17 vs within-day std 0.025), so missing values are imputed
  from the mean of all loads on the same date (features only, never labels).
* Rows in the December chart file carry no coordinates / market_index /
  quote_signal; they are filled from a city lookup table and same-date daily means.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

TRAIN_FILE = DATA_DIR / "train_test.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"
TEMPLATE_FILE = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_FILE = DATA_DIR / "december_chart_inputs.csv"

TARGET = "posted_rate"
WEIGHT_CAP = 47_500.0
WEIGHT_FLOOR = 5_000.0


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)
    december = pd.read_csv(DECEMBER_FILE)
    for frame in (train, validation, december):
        frame["date"] = pd.to_datetime(frame["date"])
    return train, validation, december


def city_table(*frames: pd.DataFrame) -> pd.DataFrame:
    """One row per city with its (fixed) coordinates, built from any frames that carry them."""
    parts = []
    for frame in frames:
        if "pickup_lat" not in frame:
            continue
        parts.append(frame[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1))
        parts.append(frame[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    cities = pd.concat(parts).drop_duplicates("city").set_index("city")
    return cities


def daily_market_table(*frames: pd.DataFrame) -> pd.DataFrame:
    """Daily mean market_index and quote_signal across every load observed that day.

    Uses feature columns only (no labels), so it is safe to build it from the
    validation file as well: these are values known at prediction time.
    """
    stacked = pd.concat([f[["date", "market_index", "quote_signal"]] for f in frames if "market_index" in f])
    daily = stacked.groupby("date").agg(
        mi_day=("market_index", "mean"),
        qs_day=("quote_signal", "mean"),
    )
    return daily


@dataclass
class Cleaner:
    """Fit-on-train / apply-anywhere cleaning so no statistic leaks from evaluation rows."""

    weight_median: dict | None = None

    def fit(self, train: pd.DataFrame) -> "Cleaner":
        weight = train["weight"].abs()
        self.weight_median = weight.groupby(train["equipment"]).median().to_dict()
        return self

    def transform(self, frame: pd.DataFrame, cities: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()

        # --- coordinates (December file has none) ---
        for side in ("pickup", "delivery"):
            if f"{side}_lat" not in out:
                out[f"{side}_lat"] = out[side].map(cities["lat"])
                out[f"{side}_lon"] = out[side].map(cities["lon"])
        if out[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].isna().any().any():
            raise ValueError("unknown city without coordinates")

        # --- weight ---
        raw_weight = out["weight"].astype(float)
        out["weight_missing"] = raw_weight.isna().astype(int)
        out["weight_negative"] = (raw_weight < 0).astype(int)
        weight = raw_weight.abs()
        weight = weight.fillna(out["equipment"].map(self.weight_median))
        out["weight"] = weight
        out["weight_capped"] = (weight >= WEIGHT_CAP).astype(int)

        # --- daily market context + market_index / quote_signal imputation ---
        out = out.join(daily, on="date")
        if "market_index" not in out:
            out["market_index"] = np.nan
        if "quote_signal" not in out:
            out["quote_signal"] = np.nan
        out["market_index_missing"] = out["market_index"].isna().astype(int)
        out["market_index"] = out["market_index"].fillna(out["mi_day"])
        out["quote_signal"] = out["quote_signal"].fillna(out["qs_day"])
        if out[["market_index", "quote_signal"]].isna().any().any():
            raise ValueError("market_index/quote_signal could not be imputed for some dates")
        return out
