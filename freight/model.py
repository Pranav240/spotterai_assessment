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


class CatBoostLearner:
    """CatBoost (tuned-GBDT leader on TabArena, NeurIPS 2025) as a drop-in residual learner."""

    def __init__(self, seed: int = 0):
        from catboost import CatBoostRegressor

        self.model = CatBoostRegressor(iterations=3000, learning_rate=0.05, depth=6, l2_leaf_reg=3,
                                       loss_function="RMSE", random_seed=seed, verbose=0, thread_count=-1,
                                       allow_writing_files=False)

    def fit(self, X: pd.DataFrame, y) -> "CatBoostLearner":
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)


class TabMLearner:
    """TabM (Gorishniy et al., ICLR 2025): an MLP with parameter-efficient BatchEnsemble of k heads and
    piecewise-linear numeric embeddings. Trained with AdamW + early stopping on a 10% holdout."""

    def __init__(self, seed: int = 0, k: int = 16, d_block: int = 256, n_blocks: int = 2,
                 epochs: int = 80, patience: int = 8, batch_size: int = 256):
        self.seed, self.k, self.d_block, self.n_blocks = seed, k, d_block, n_blocks
        self.epochs, self.patience, self.batch_size = epochs, patience, batch_size

    def _tensors(self, X: pd.DataFrame):
        import torch

        num = X.drop(columns=["equipment"]).to_numpy(np.float32)
        num = (num - self.mu_) / self.sd_
        return torch.tensor(num), torch.tensor(X[["equipment"]].to_numpy(np.int64))

    def fit(self, X: pd.DataFrame, y) -> "TabMLearner":
        import rtdl_num_embeddings
        import tabm
        import torch

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        num = X.drop(columns=["equipment"]).to_numpy(np.float32)
        self.mu_, self.sd_ = num.mean(0), num.std(0) + 1e-6
        y = np.asarray(y, np.float32)
        self.y_mu_, self.y_sd_ = float(y.mean()), float(y.std())
        x_num, x_cat = self._tensors(X)
        target = torch.tensor((y - self.y_mu_) / self.y_sd_)
        idx = rng.permutation(len(y))
        n_val = len(y) // 10
        val, tr = idx[:n_val], idx[n_val:]
        bins = rtdl_num_embeddings.compute_bins(x_num[tr], n_bins=32)
        self.model = tabm.TabM.make(
            n_num_features=x_num.shape[1], cat_cardinalities=[3], d_out=1, k=self.k,
            n_blocks=self.n_blocks, d_block=self.d_block,
            num_embeddings=rtdl_num_embeddings.PiecewiseLinearEmbeddings(bins, d_embedding=16, activation=False, version="B"),
        )
        opt = torch.optim.AdamW(self.model.parameters(), lr=2e-3, weight_decay=3e-4)
        best, best_state, bad = np.inf, None, 0
        tr_t = torch.tensor(tr)
        for _ in range(self.epochs):
            self.model.train()
            for batch in tr_t[torch.randperm(len(tr_t))].split(self.batch_size):
                pred = self.model(x_num[batch], x_cat[batch]).squeeze(-1)  # (B, k)
                loss = torch.nn.functional.mse_loss(pred, target[batch].unsqueeze(1).expand_as(pred))
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.model.eval()
            with torch.no_grad():
                v = self.model(x_num[val], x_cat[val]).squeeze(-1).mean(1)
                v_loss = float(torch.mean((v - target[val]) ** 2))
            if v_loss < best - 1e-5:
                best, bad = v_loss, 0
                best_state = {k: t.clone() for k, t in self.model.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.model.load_state_dict(best_state)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        import torch

        x_num, x_cat = self._tensors(X)
        self.model.eval()
        with torch.no_grad():
            out = torch.cat([self.model(a, b).squeeze(-1).mean(1)
                             for a, b in zip(x_num.split(4096), x_cat.split(4096))])
        return out.numpy() * self.y_sd_ + self.y_mu_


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
    learner: str = "lgbm"  # residual learner for the final fit: lgbm | catboost | tabm

    def _Z(self, X: pd.DataFrame) -> np.ndarray:
        return np.c_[np.ones(len(X)), X[self.linear].to_numpy(float)]

    def _fit_gbm(self, X, target):
        if self.learner == "catboost":
            return [CatBoostLearner(s).fit(X[self.features], target) for s in self.seeds]
        if self.learner == "tabm":
            return [TabMLearner(s).fit(X[self.features], target) for s in self.seeds]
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
