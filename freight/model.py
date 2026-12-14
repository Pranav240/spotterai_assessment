"""Model: label-outlier filtering + LightGBM on log rate-per-mile with an optional linear trend."""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

# |log(actual / predicted)| above this marks a corrupted label. Clean residual std is
# ~0.017 (about 24 sigma away); corrupted rows are scaled by x2-x5 or x0.2-x0.5.
OUTLIER_LOG_THRESHOLD = np.log(1.5)

LGB_PARAMS = dict(
    objective="huber",
    alpha=0.05,
    learning_rate=0.03,
    n_estimators=2500,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
    n_jobs=-1,
)


def log_target(frame: pd.DataFrame) -> pd.Series:
    """Log rate-per-mile: removes the dominant distance scale so trees model the residual price structure."""
    return np.log(frame["posted_rate"] / frame["distance"])


def find_label_outliers(X: pd.DataFrame, y: pd.Series, seed: int = 0) -> pd.Series:
    """Out-of-fold residual screen. Returns a boolean mask of rows with corrupted labels."""
    oof = pd.Series(np.nan, index=y.index)
    params = {**LGB_PARAMS, "n_estimators": 800, "learning_rate": 0.05, "random_state": seed}
    for fit_idx, pred_idx in KFold(5, shuffle=True, random_state=seed).split(X):
        model = lgb.LGBMRegressor(**params).fit(X.iloc[fit_idx], y.iloc[fit_idx])
        oof.iloc[pred_idx] = model.predict(X.iloc[pred_idx])
    return (y - oof).abs() > OUTLIER_LOG_THRESHOLD


@dataclass
class RateModel:
    """LightGBM on log(rate/mile). With ``trend=True`` a linear time trend (feature ``t``) is
    estimated by backfitting and added back at prediction time, so the model can extrapolate
    the upward drift past the training window (trees alone would freeze it at the last level)."""

    features: list[str]
    trend: bool = False
    seeds: tuple[int, ...] = (0, 1, 2)
    params: dict = field(default_factory=lambda: dict(LGB_PARAMS))

    def _fit_gbm(self, X: pd.DataFrame, y: pd.Series) -> list[lgb.LGBMRegressor]:
        return [lgb.LGBMRegressor(**{**self.params, "random_state": s}).fit(X[self.features], y) for s in self.seeds]

    def _predict_gbm(self, models, X: pd.DataFrame) -> np.ndarray:
        return np.mean([m.predict(X[self.features]) for m in models], axis=0)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RateModel":
        self.slope_ = 0.0
        self.t0_ = float(X["t"].mean())
        if self.trend:
            # Backfitting: GBM on detrended target <-> OLS of GBM residuals on t.
            for _ in range(3):
                target = y - self.slope_ * (X["t"] - self.t0_)
                models = self._fit_gbm(X, target)
                resid = y - self._predict_gbm(models, X)
                self.slope_ = float(np.polyfit(X["t"] - self.t0_, resid, 1)[0])
            target = y - self.slope_ * (X["t"] - self.t0_)
        else:
            target = y
        self.models_ = self._fit_gbm(X, target)
        return self

    def predict_log_rpm(self, X: pd.DataFrame) -> np.ndarray:
        return self._predict_gbm(self.models_, X) + self.slope_ * (X["t"] - self.t0_)

    def predict_rate(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log_rpm(X)) * X["distance"].to_numpy()

    def feature_importance(self) -> pd.Series:
        gain = np.mean([m.booster_.feature_importance("gain") for m in self.models_], axis=0)
        return pd.Series(gain / gain.sum(), index=self.features).sort_values(ascending=False)


@dataclass
class HybridRateModel:
    """log(rate/mile) = Z @ beta  +  GBM(structural features)

    Z (linear, extrapolates beyond the training window):
        log(market_index), quarter-end ramp (+ square), linear time trend t.
    GBM: lane geometry, distance, equipment, weight, quote_signal ... (no time features,
    so it cannot absorb / freeze the trend).
    Fitted by backfitting: alternate OLS on (y - GBM) and GBM on (y - Z beta).
    """

    features: list[str]
    linear: list[str]
    seeds: tuple[int, ...] = (0, 1, 2)
    n_iter: int = 3
    params: dict = field(default_factory=lambda: dict(LGB_PARAMS))

    def _Z(self, X: pd.DataFrame) -> np.ndarray:
        return np.c_[np.ones(len(X)), X[self.linear].to_numpy(float)]

    def _fit_gbm(self, X, target):
        return [lgb.LGBMRegressor(**{**self.params, "random_state": s}).fit(X[self.features], target) for s in self.seeds]

    def _gbm(self, models, X):
        return np.mean([m.predict(X[self.features]) for m in models], axis=0)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "HybridRateModel":
        Z = self._Z(X)
        y = y.to_numpy(float)
        self.beta_ = np.linalg.lstsq(Z, y, rcond=None)[0]
        quick = {**self.params, "n_estimators": 600, "learning_rate": 0.08}
        for _ in range(self.n_iter):
            g = lgb.LGBMRegressor(**{**quick, "random_state": 0}).fit(X[self.features], y - Z @ self.beta_)
            self.beta_ = np.linalg.lstsq(Z, y - g.predict(X[self.features]), rcond=None)[0]
        self.models_ = self._fit_gbm(X, y - Z @ self.beta_)
        return self

    def predict_log_rpm(self, X: pd.DataFrame) -> np.ndarray:
        return self._Z(X) @ self.beta_ + self._gbm(self.models_, X)

    def predict_rate(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log_rpm(X)) * X["distance"].to_numpy()

    def coefficients(self) -> pd.Series:
        return pd.Series(self.beta_, index=["intercept"] + self.linear)

    def feature_importance(self) -> pd.Series:
        gain = np.mean([m.booster_.feature_importance("gain") for m in self.models_], axis=0)
        return pd.Series(gain / gain.sum(), index=self.features).sort_values(ascending=False)


@dataclass
class EnsembleRateModel:
    """Average (in log space) of HybridRateModels that differ in their GBM feature sets."""

    members: dict[str, list[str]]
    linear: list[str]
    seeds: tuple[int, ...] = (0, 1, 2)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "EnsembleRateModel":
        self.models_ = {
            name: HybridRateModel(features=feats, linear=self.linear, seeds=self.seeds).fit(X, y)
            for name, feats in self.members.items()
        }
        return self

    def predict_log_rpm(self, X: pd.DataFrame) -> np.ndarray:
        return np.mean([m.predict_log_rpm(X) for m in self.models_.values()], axis=0)

    def predict_rate(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log_rpm(X)) * X["distance"].to_numpy()

    def coefficients(self) -> pd.DataFrame:
        return pd.DataFrame({n: m.coefficients() for n, m in self.models_.items()})


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual = np.asarray(actual, float)
    predicted = np.asarray(predicted, float)
    err = predicted - actual
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE_%": float(np.mean(np.abs(err) / actual) * 100),
        "MedAPE_%": float(np.median(np.abs(err) / actual) * 100),
        "bias_%": float((np.median(predicted / actual) - 1) * 100),
    }
