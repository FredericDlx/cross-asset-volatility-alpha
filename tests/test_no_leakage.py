"""Strict causal invariance tests proving ZERO look-ahead bias across the entire pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from volalpha.backtest import generate_walkforward_forecasts, simulate_portfolio
from volalpha.portfolio import build_crypto_strategies, build_equity_strategies
from volalpha.universes import FeeRegime, MARKETS


def _make_synthetic_market(n_days: int = 160, n_assets: int = 15, seed: int = 99) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    cols = ["BTC"] + [f"AST{i}" for i in range(1, n_assets)]
    rets = rng.normal(0.0004, 0.018, size=(n_days, n_assets))
    prices = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=cols)
    # Persistent log-volatility process
    log_v = np.zeros((n_days, n_assets))
    log_v[0] = np.log(0.015)
    for t in range(1, n_days):
        log_v[t] = 0.7 * log_v[t - 1] + 0.3 * np.log(0.015) + rng.normal(0.0, 0.2, size=n_assets)
    vol = pd.DataFrame(np.exp(log_v), index=dates, columns=cols)
    return prices, vol


def test_walkforward_forecasts_have_zero_lookahead_bias() -> None:
    """Massively corrupting volatilities strictly after date t_cut must leave all
    forecasts on or before t_cut bit-for-bit identical."""
    _, vol = _make_synthetic_market(n_days=140, n_assets=8, seed=11)
    t_cut_idx = 110
    t_cut = vol.index[t_cut_idx]

    pred_clean = generate_walkforward_forecasts(vol, n_lags=10, horizon=5, min_train_days=75, refit_every=10)

    vol_corrupted = vol.copy()
    vol_corrupted.iloc[t_cut_idx + 1 :] *= 50.0  # Massive future shock strictly after t_cut
    pred_corrupted = generate_walkforward_forecasts(vol_corrupted, n_lags=10, horizon=5, min_train_days=75, refit_every=10)

    np.testing.assert_allclose(
        pred_clean.loc[:t_cut].to_numpy(),
        pred_corrupted.loc[:t_cut].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )


def test_equity_and_crypto_weights_have_zero_lookahead_bias() -> None:
    """Corrupting future prices and volatilities strictly after t_cut must leave all
    target portfolio weights on or before t_cut identical."""
    prices, vol = _make_synthetic_market(n_days=150, n_assets=15, seed=21)
    t_cut_idx = 125
    t_cut = vol.index[t_cut_idx]

    pred_clean = generate_walkforward_forecasts(vol, n_lags=10, horizon=5, min_train_days=80, refit_every=15)
    w_eq_clean = build_equity_strategies(MARKETS["cac40"], prices, vol, pred_clean, rebal_freq=5)
    w_cr_clean = build_crypto_strategies(MARKETS["crypto"], prices, vol, pred_clean, rebal_freq=5)

    prices_corrupt = prices.copy()
    vol_corrupt = vol.copy()
    prices_corrupt.iloc[t_cut_idx + 1 :] *= 10.0
    vol_corrupt.iloc[t_cut_idx + 1 :] *= 20.0

    pred_corrupt = generate_walkforward_forecasts(vol_corrupt, n_lags=10, horizon=5, min_train_days=80, refit_every=15)
    w_eq_corrupt = build_equity_strategies(MARKETS["cac40"], prices_corrupt, vol_corrupt, pred_corrupt, rebal_freq=5)
    w_cr_corrupt = build_crypto_strategies(MARKETS["crypto"], prices_corrupt, vol_corrupt, pred_corrupt, rebal_freq=5)

    for name in w_eq_clean:
        np.testing.assert_allclose(
            w_eq_clean[name].loc[:t_cut].to_numpy(),
            w_eq_corrupt[name].loc[:t_cut].to_numpy(),
            equal_nan=True,
            atol=1e-12,
        )
    for name in w_cr_clean:
        np.testing.assert_allclose(
            w_cr_clean[name].loc[:t_cut].to_numpy(),
            w_cr_corrupt[name].loc[:t_cut].to_numpy(),
            equal_nan=True,
            atol=1e-12,
        )


def test_simulator_never_leaks_future_day_returns_backward() -> None:
    """Target weights chosen at close of day t must earn day t+1 returns, never day t returns."""
    dates = pd.bdate_range("2025-01-02", periods=6)
    rets = pd.DataFrame({"A": [0.0, 0.10, -0.05, 0.02, 0.03, 0.01]}, index=dates)
    # Enter 100% long A only at close of day 2 (index 2)
    weights = pd.DataFrame({"A": [0.0, 0.0, 1.0, np.nan, np.nan, np.nan]}, index=dates)

    res = simulate_portfolio("TEST", "DelayCheck", weights, rets, FeeRegime("Gross"), trading_days_per_year=252)
    # Realized dates are dates[1:] = [day1, day2, day3, day4, day5]
    # Day 1 & Day 2 must earn 0.0 (not exposed yet); Day 3 earns +0.02!
    expected = np.array([0.0, 0.0, 0.02, 0.03, 0.01])
    np.testing.assert_allclose(res.daily_returns.to_numpy(), expected, atol=1e-12)
