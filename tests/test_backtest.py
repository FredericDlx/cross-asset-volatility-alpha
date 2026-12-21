"""Unit tests for transaction taxes (French TTF, UK SDRT), weight drift, funding, and Min-Variance."""

from __future__ import annotations

import numpy as np
import pandas as pd

from volalpha.backtest import simulate_portfolio
from volalpha.portfolio import solve_min_variance
from volalpha.universes import CAC40_TTF_EXEMPT, FTSE100_SDRT_EXEMPT, FeeRegime


def test_french_ttf_applies_only_to_net_purchases_of_french_stocks() -> None:
    dates = pd.bdate_range("2025-01-02", periods=4)
    rets = pd.DataFrame({"MC.PA": [0.0, 0.0, 0.0, 0.0], "AIR.PA": [0.0, 0.0, 0.0, 0.0]}, index=dates)
    # Day 0: buy 100% MC.PA (French -> pays 40 bps TTF + 5 bps broker = 45 bps)
    # Day 1: sell 100% MC.PA (sale -> 0 TTF, 5 bps broker) & buy 100% AIR.PA (Dutch HQ -> exempt TTF, 5 bps broker)
    # Day 2: hold (NaN -> 0 cost)
    weights = pd.DataFrame(
        {"MC.PA": [1.0, 0.0, np.nan, np.nan], "AIR.PA": [0.0, 1.0, np.nan, np.nan]},
        index=dates,
    )
    regime = FeeRegime("Cash FR", broker_bps=5.0, buy_tax_bps=40.0)
    res = simulate_portfolio("CAC40", "TTFTest", weights, rets, regime, tax_exempt_tickers=CAC40_TTF_EXEMPT)

    expected = np.array([-0.0045, -0.0010, 0.0])
    np.testing.assert_allclose(res.daily_returns.to_numpy(), expected, atol=1e-12)


def test_uk_sdrt_exempts_jersey_incorporated_glencore() -> None:
    dates = pd.bdate_range("2025-01-02", periods=3)
    rets = pd.DataFrame({"AZN.L": [0.0, 0.0, 0.0], "GLEN.L": [0.0, 0.0, 0.0]}, index=dates)
    w_taxed = pd.DataFrame({"AZN.L": [1.0, np.nan, np.nan], "GLEN.L": [0.0, np.nan, np.nan]}, index=dates)
    w_exempt = pd.DataFrame({"AZN.L": [0.0, np.nan, np.nan], "GLEN.L": [1.0, np.nan, np.nan]}, index=dates)

    regime = FeeRegime("UK Cash", broker_bps=5.0, buy_tax_bps=50.0)
    r_tax = simulate_portfolio("FTSE", "Taxed", w_taxed, rets, regime, tax_exempt_tickers=FTSE100_SDRT_EXEMPT)
    r_ex = simulate_portfolio("FTSE", "Exempt", w_exempt, rets, regime, tax_exempt_tickers=FTSE100_SDRT_EXEMPT)

    np.testing.assert_allclose(r_tax.daily_returns.iloc[0], -0.0055, atol=1e-12)
    np.testing.assert_allclose(r_ex.daily_returns.iloc[0], -0.0005, atol=1e-12)


def test_buy_and_hold_drift_is_exact_and_funding_does_not_inflate_leverage() -> None:
    dates = pd.date_range("2025-01-01", periods=50, freq="D")
    rets = pd.DataFrame({"BTC": [0.0] + [0.01] * 49}, index=dates)
    weights = pd.DataFrame({"BTC": [1.0] + [np.nan] * 49}, index=dates)

    res_spot = simulate_portfolio("CRYPTO", "BH", weights, rets, FeeRegime("Gross"), trading_days_per_year=365)
    np.testing.assert_allclose(res_spot.equity_curve.iloc[-1], 1.01 ** 49, rtol=1e-10)
    assert res_spot.turnover_ann_pct > 0.0  # initial entry only

    res_perp = simulate_portfolio(
        "CRYPTO", "BH_Perp", weights, rets, FeeRegime("Perp", broker_bps=0.0, funding_ann_pct=10.0), trading_days_per_year=365
    )
    # Gross exposure must remain strictly 1.0 (no artificial leverage creep from funding deductions)
    np.testing.assert_allclose(res_perp.avg_gross_exposure, 1.0, atol=1e-10)


def test_min_variance_optimizer_satisfies_constraints_and_beats_equal_weight_variance() -> None:
    rng = np.random.default_rng(5)
    A = rng.normal(size=(20, 20))
    vols = np.linspace(0.008, 0.04, 20)
    corr = A @ A.T
    d = np.sqrt(np.diag(corr))
    corr = corr / np.outer(d, d)
    sigma = np.outer(vols, vols) * corr

    w_mv = solve_min_variance(sigma, max_weight=0.12)
    w_ew = np.full(20, 1.0 / 20.0)

    assert np.isclose(w_mv.sum(), 1.0, atol=1e-9)
    assert np.all(w_mv >= -1e-9) and np.all(w_mv <= 0.12 + 1e-9)
    assert float(w_mv @ sigma @ w_mv) < float(w_ew @ sigma @ w_ew)
