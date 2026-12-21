"""Unit tests for realized volatility estimators, SVD Ridge CV, Duan smearing, and LSE sanitizer."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from volalpha.data import sanitize_lse_gbx_gbp
from volalpha.volatility import (
    PanelVolatilityForecaster,
    build_lagged_windows,
    compute_garman_klass_rv,
    compute_qlike,
    select_alpha_svd,
)


def test_qlike_minimum_at_true_volatility() -> None:
    rng = np.random.default_rng(42)
    true_vol = rng.uniform(0.005, 0.05, size=(100, 5))
    assert compute_qlike(true_vol, true_vol) == 0.0
    assert compute_qlike(true_vol, true_vol * 1.2) > 0.0
    assert compute_qlike(true_vol, true_vol * 0.8) > 0.0


def test_svd_ridge_matches_sklearn_ridge_exactly() -> None:
    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(120, 15))
    Y_tr = rng.normal(size=(120, 4))
    X_val = rng.normal(size=(30, 15))
    Y_val = rng.normal(size=(30, 4))
    alphas = np.array([0.1, 1.0, 10.0, 100.0, 1000.0])

    # Compute exact validation SSE via sklearn Ridge for each alpha
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)
    sk_sse = []
    for a in alphas:
        pred = Ridge(alpha=float(a)).fit(X_tr_s, Y_tr).predict(X_val_s)
        sk_sse.append(float(np.sum((Y_val - pred) ** 2)))
    expected_alpha = float(alphas[int(np.argmin(sk_sse))])

    chosen = select_alpha_svd([(X_tr, Y_tr, X_val, Y_val)], alphas)
    assert chosen == expected_alpha


def test_garman_klass_nonnegative_and_positive_forecasts() -> None:
    rng = np.random.default_rng(123)
    idx = pd.date_range("2025-01-02 09:00", periods=9 * 120, freq="h", tz="Europe/Paris")
    # Keep 9 trading hours per day (09:00..17:00)
    idx = idx[(idx.hour >= 9) & (idx.hour <= 17)]
    n = len(idx)
    rets = rng.normal(0.0, 0.004, size=(n, 4))
    closes = 100.0 * np.exp(np.cumsum(rets, axis=0))
    opens = closes * np.exp(rng.normal(0.0, 0.001, size=(n, 4)))
    highs = np.maximum(opens, closes) * np.exp(np.abs(rng.normal(0.0, 0.002, size=(n, 4))))
    lows = np.minimum(opens, closes) * np.exp(-np.abs(rng.normal(0.0, 0.002, size=(n, 4))))

    cols = ["A", "B", "C", "D"]
    ohlc = {
        "Open": pd.DataFrame(opens, index=idx, columns=cols),
        "High": pd.DataFrame(highs, index=idx, columns=cols),
        "Low": pd.DataFrame(lows, index=idx, columns=cols),
        "Close": pd.DataFrame(closes, index=idx, columns=cols),
    }
    vol_df = compute_garman_klass_rv(ohlc, include_overnight=True, min_bars_per_day=4)
    assert (vol_df.to_numpy() > 0).all()

    Xw, Yt, _, Xlat = build_lagged_windows(vol_df, n_lags=10, horizon=1)
    for mode in ("panel", "joint", "own_only"):
        model = PanelVolatilityForecaster(mode=mode, n_cv_splits=3).fit(Xw, Yt)
        pred = model.predict(Xlat)
        assert pred.shape == (1, 4)
        assert np.all(np.isfinite(pred)) and np.all(pred > 0)


def test_lse_gbx_gbp_sanitizer_fixes_isolated_spike_and_persistent_100x_shift() -> None:
    idx = pd.date_range("2025-01-02 08:00", periods=100, freq="h", tz="Europe/London")
    base = np.linspace(500.0, 520.0, 100)
    df = pd.DataFrame({"Open": base, "High": base * 1.005, "Low": base * 0.995, "Close": base}, index=idx)

    # Inject 1 isolated 100x spike at bar 20 and a persistent GBP (0.01x) shift starting at bar 60
    df.iloc[20] *= 100.0
    df.iloc[60:] /= 100.0

    cleaned, n_bad = sanitize_lse_gbx_gbp(df, ticker="TEST.L")
    assert n_bad == 1
    assert len(cleaned) == 99
    # After normalization, all prices should remain smoothly near 500-520p with no >5% jumps
    max_jump = float(np.log(cleaned["Close"] / cleaned["Close"].shift(1)).abs().max())
    assert max_jump < 0.05
