"""Realized volatility estimators (Garman-Klass OHLC & Close-to-Close) and
leak-free Panel Ridge volatility forecaster with SVD chronological cross-validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

VOL_EPSILON = 1e-6


@dataclass
class ForecastMetrics:
    """Out-of-sample chronological volatility forecast evaluation metrics."""

    mode: str
    estimator: str
    horizon: int
    best_alpha: float
    rmse_daily: float
    mae_daily: float
    qlike: float
    r2_log_global: float
    r2_level_global: float
    baseline_rmse_daily: float
    baseline_qlike: float
    baseline_r2_level_global: float
    n_train: int
    n_test: int


def _finalize_vol_matrix(daily_cols: dict[str, pd.Series]) -> pd.DataFrame:
    vol_df = pd.DataFrame(daily_cols).sort_index()
    vol_df.index.name = "date"
    valid_mask = vol_df.notna().sum(axis=1) >= int(0.8 * vol_df.shape[1])
    vol_df = vol_df.loc[valid_mask].ffill().bfill()
    return vol_df.clip(lower=VOL_EPSILON)


def compute_close_to_close_rv(
    close_hourly: pd.DataFrame,
    include_overnight: bool = True,
    min_bars_per_day: int = 4,
) -> pd.DataFrame:
    """Compute daily realized volatility from hourly close-to-close log-returns."""
    daily_cols: dict[str, pd.Series] = {}
    for col in close_hourly.columns:
        prices = close_hourly[col].dropna()
        prices = prices[prices > 0]
        log_ret = np.log(prices / prices.shift(1)).dropna()
        dates = log_ret.index.normalize().tz_localize(None)
        if not include_overnight:
            same_day = dates == pd.Series(dates, index=log_ret.index).shift(1)
            log_ret = log_ret[same_day]
            dates = log_ret.index.normalize().tz_localize(None)
        grouped = (log_ret ** 2).groupby(dates)
        rv = np.sqrt(grouped.sum())
        counts = grouped.size()
        req = min_bars_per_day if include_overnight else max(3, min_bars_per_day - 1)
        daily_cols[col] = rv[counts >= req]
    return _finalize_vol_matrix(daily_cols)


def compute_garman_klass_rv(
    ohlc: dict[str, pd.DataFrame],
    include_overnight: bool = True,
    min_bars_per_day: int = 4,
    max_wick_ratio: float | None = None,
) -> pd.DataFrame:
    """Compute daily realized volatility via hourly Garman-Klass OHLC variance (+ overnight gap).

    For each hourly bar tau:
        v_GK(tau) = max(0, 0.5 * ln(H/L)^2 - (2*ln(2) - 1) * ln(C/O)^2)
    For equity sessions with overnight closures, adds ln(Open_{t,first} / Close_{t-1,last})^2.
    """
    gk_coeff = 2.0 * np.log(2.0) - 1.0
    open_df, high_df, low_df, close_df = ohlc["Open"], ohlc["High"], ohlc["Low"], ohlc["Close"]
    daily_cols: dict[str, pd.Series] = {}

    for col in close_df.columns:
        sub = pd.DataFrame(
            {"O": open_df[col], "H": high_df[col], "L": low_df[col], "C": close_df[col]}
        ).dropna()
        sub = sub[(sub["O"] > 0) & (sub["H"] > 0) & (sub["L"] > 0) & (sub["C"] > 0) & (sub["H"] >= sub["L"])]

        if max_wick_ratio is not None:
            body_hi = np.maximum(sub["O"], sub["C"])
            body_lo = np.minimum(sub["O"], sub["C"])
            eff_h = np.minimum(sub["H"], body_hi * max_wick_ratio)
            eff_l = np.maximum(sub["L"], body_lo / max_wick_ratio)
        else:
            eff_h, eff_l = sub["H"], sub["L"]

        bar_var = np.maximum(
            0.5 * (np.log(eff_h / eff_l) ** 2) - gk_coeff * (np.log(sub["C"] / sub["O"]) ** 2),
            0.0,
        )
        dates = sub.index.normalize().tz_localize(None)
        grouped = bar_var.groupby(dates)
        intra_var = grouped.sum()
        counts = grouped.size()

        if include_overnight:
            first_open = sub["O"].groupby(dates).first()
            last_close = sub["C"].groupby(dates).last()
            overnight_ret = np.log(first_open / last_close.shift(1))
            total_var = (intra_var + overnight_ret ** 2).dropna()
            counts = counts.reindex(total_var.index)
            daily_cols[col] = np.sqrt(total_var[counts >= min_bars_per_day])
        else:
            daily_cols[col] = np.sqrt(intra_var[counts >= min_bars_per_day])

    return _finalize_vol_matrix(daily_cols)


def build_lagged_windows(
    vol_df: pd.DataFrame,
    n_lags: int = 20,
    horizon: int = 1,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex, np.ndarray]:
    """Build supervised windows of `n_lags` past volatility periods -> J+horizon RMS volatility target.

    Returns:
        X_windows: (N, n_lags, K) where lag 0 is decision day t and lag n_lags-1 is t-(n_lags-1).
        Y_targets: (N, K) where Y[k] = sqrt(mean(vol[t+1 .. t+horizon]^2)).
        decision_dates: DatetimeIndex of decision dates t (length N).
        X_latest: (1, n_lags, K) window ending at the last observed day T to forecast T+1..T+horizon.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    values = vol_df.to_numpy(dtype=np.float64)
    n_days, n_assets = values.shape
    if n_days <= n_lags + horizon:
        raise ValueError(f"Insufficient history ({n_days} days) for n_lags={n_lags}, horizon={horizon}.")

    n_samples = n_days - n_lags - horizon + 1
    X_windows = np.empty((n_samples, n_lags, n_assets), dtype=np.float64)
    Y_targets = np.empty((n_samples, n_assets), dtype=np.float64)

    for k in range(n_samples):
        X_windows[k] = values[k : k + n_lags][::-1]
        fut = values[k + n_lags : k + n_lags + horizon]
        Y_targets[k] = fut[0] if horizon == 1 else np.sqrt(np.mean(fut ** 2, axis=0))

    decision_dates = vol_df.index[n_lags - 1 : n_days - horizon]
    X_latest = values[-n_lags:][::-1][np.newaxis, :, :]
    return X_windows, Y_targets, decision_dates, X_latest


def select_alpha_svd(
    folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    alphas: np.ndarray,
) -> float:
    """Fast exact Ridge hyperparameter selection via one thin SVD per chronological CV fold."""
    total_sse = np.zeros(len(alphas), dtype=np.float64)

    for X_tr, Y_tr, X_val, Y_val in folds:
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_val_s = scaler.transform(X_val)

        y_mean = np.mean(Y_tr, axis=0, keepdims=True)
        Y_tr_c = Y_tr - y_mean

        U, s, Vt = np.linalg.svd(X_tr_s, full_matrices=False)
        UtY = U.T @ Y_tr_c
        X_val_V = X_val_s @ Vt.T
        s2 = s ** 2

        for idx, alpha in enumerate(alphas):
            shrink = s / (s2 + alpha)
            Y_hat = y_mean + (X_val_V * shrink[np.newaxis, :]) @ UtY
            total_sse[idx] += float(np.sum((Y_val - Y_hat) ** 2))

    return float(alphas[int(np.argmin(total_sse))])


class PanelVolatilityForecaster:
    """Multi-output log-volatility Ridge forecaster with chronological purged CV and Duan smearing.

    Input:  X_windows of shape (N, n_lags, K) — past `n_lags` volatility periods for K assets.
    Output: predicted volatilities of shape (N, K) for all K assets simultaneously.

    Modes:
      - "panel" (default): pooled panel Ridge using each asset's `n_lags` own log-volatilities
        plus the cross-sectional market mean `n_lags` log-volatilities.
      - "joint": direct multivariate Ridge mapping (n_lags * K) -> K.
      - "own_only": pooled panel Ridge using strictly each asset's own `n_lags` log-volatilities.
    """

    def __init__(
        self,
        mode: str = "panel",
        alphas: Iterable[float] | None = None,
        n_cv_splits: int = 5,
        purge_gap: int = 0,
    ) -> None:
        if mode not in {"panel", "joint", "own_only"}:
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.alphas = np.logspace(-1, 5, 35) if alphas is None else np.asarray(list(alphas), dtype=float)
        self.n_cv_splits = n_cv_splits
        self.purge_gap = purge_gap

        self.best_alpha_: float | None = None
        self._pipeline: Pipeline | None = None
        self._smearing_factors: np.ndarray | None = None
        self._n_assets: int = 0

    @staticmethod
    def _to_log(arr: np.ndarray) -> np.ndarray:
        return np.log(np.clip(arr, VOL_EPSILON, None))

    def _build_panel_matrix(self, log_windows: np.ndarray) -> np.ndarray:
        _, _, n_assets = log_windows.shape
        mkt_lags = log_windows.mean(axis=2)
        blocks = []
        for i in range(n_assets):
            own_lags = log_windows[:, :, i]
            blocks.append(np.hstack([own_lags, mkt_lags]) if self.mode == "panel" else own_lags)
        return np.vstack(blocks)

    def _predict_log_internal(self, log_windows: np.ndarray) -> np.ndarray:
        assert self._pipeline is not None
        n_days, _, n_assets = log_windows.shape
        if self.mode == "joint":
            return self._pipeline.predict(log_windows.reshape(n_days, -1))
        pred_flat = self._pipeline.predict(self._build_panel_matrix(log_windows))
        return pred_flat.reshape(n_assets, n_days).T

    def fit(self, X_windows: np.ndarray, Y_targets: np.ndarray) -> "PanelVolatilityForecaster":
        log_X = self._to_log(X_windows)
        log_Y = self._to_log(Y_targets)
        n_days, _, n_assets = log_X.shape
        self._n_assets = n_assets

        tscv = TimeSeriesSplit(n_splits=self.n_cv_splits, gap=self.purge_gap)
        folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for tr_idx, val_idx in tscv.split(np.arange(n_days)):
            if len(tr_idx) < 20 or len(val_idx) < 5:
                continue
            if self.mode == "joint":
                folds.append(
                    (
                        log_X[tr_idx].reshape(len(tr_idx), -1),
                        log_Y[tr_idx],
                        log_X[val_idx].reshape(len(val_idx), -1),
                        log_Y[val_idx],
                    )
                )
            else:
                folds.append(
                    (
                        self._build_panel_matrix(log_X[tr_idx]),
                        log_Y[tr_idx].T.reshape(-1, 1),
                        self._build_panel_matrix(log_X[val_idx]),
                        log_Y[val_idx].T.reshape(-1, 1),
                    )
                )

        self.best_alpha_ = select_alpha_svd(folds, self.alphas) if folds else 1000.0
        self._pipeline = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=self.best_alpha_))])

        if self.mode == "joint":
            self._pipeline.fit(log_X.reshape(n_days, -1), log_Y)
        else:
            self._pipeline.fit(self._build_panel_matrix(log_X), log_Y.T.reshape(-1))

        residuals = log_Y - self._predict_log_internal(log_X)
        self._smearing_factors = np.mean(np.exp(residuals), axis=0)
        return self

    def predict_log(self, X_windows: np.ndarray) -> np.ndarray:
        if self._pipeline is None:
            raise RuntimeError("Call fit() before predict_log().")
        return self._predict_log_internal(self._to_log(X_windows))

    def predict(self, X_windows: np.ndarray) -> np.ndarray:
        if self._smearing_factors is None:
            raise RuntimeError("Call fit() before predict().")
        return np.exp(self.predict_log(X_windows)) * self._smearing_factors[np.newaxis, :]


def compute_qlike(y_true_vol: np.ndarray, y_pred_vol: np.ndarray) -> float:
    """Patton (2011) QLIKE volatility loss (lower is better)."""
    var_true = np.clip(y_true_vol, VOL_EPSILON, None) ** 2
    var_pred = np.clip(y_pred_vol, VOL_EPSILON, None) ** 2
    ratio = var_true / var_pred
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def evaluate_forecaster(
    vol_df: pd.DataFrame,
    n_lags: int = 20,
    horizon: int = 1,
    mode: str = "panel",
    estimator_name: str = "gk",
    test_ratio: float = 0.2,
) -> ForecastMetrics:
    """Evaluate volatility forecasts on a strictly purged chronological train/test split."""
    X_windows, Y_targets, _, _ = build_lagged_windows(vol_df, n_lags=n_lags, horizon=horizon)
    n_samples = X_windows.shape[0]
    split_idx = int(n_samples * (1.0 - test_ratio))
    purge = max(0, horizon - 1)
    train_end = split_idx - purge

    X_train, X_test = X_windows[:train_end], X_windows[split_idx:]
    Y_train, Y_test = Y_targets[:train_end], Y_targets[split_idx:]

    model = PanelVolatilityForecaster(mode=mode, purge_gap=purge).fit(X_train, Y_train)
    Y_pred = model.predict(X_test)
    log_pred = model.predict_log(X_test)
    Y_base = X_test.mean(axis=1)

    return ForecastMetrics(
        mode=mode,
        estimator=estimator_name,
        horizon=horizon,
        best_alpha=float(model.best_alpha_ or 0.0),
        rmse_daily=float(root_mean_squared_error(Y_test, Y_pred)),
        mae_daily=float(mean_absolute_error(Y_test, Y_pred)),
        qlike=compute_qlike(Y_test, Y_pred),
        r2_log_global=float(r2_score(np.log(Y_test).ravel(), log_pred.ravel())),
        r2_level_global=float(r2_score(Y_test.ravel(), Y_pred.ravel())),
        baseline_rmse_daily=float(root_mean_squared_error(Y_test, Y_base)),
        baseline_qlike=compute_qlike(Y_test, Y_base),
        baseline_r2_level_global=float(r2_score(Y_test.ravel(), Y_base.ravel())),
        n_train=train_end,
        n_test=n_samples - split_idx,
    )
