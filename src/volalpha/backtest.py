"""Strictly causal expanding walk-forward forecaster and drift-exact portfolio backtester."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from volalpha.data import compute_daily_closes, load_hourly_ohlc
from volalpha.portfolio import build_crypto_strategies, build_equity_strategies
from volalpha.universes import FeeRegime, MARKETS, MarketSpec
from volalpha.volatility import (
    PanelVolatilityForecaster,
    build_lagged_windows,
    compute_garman_klass_rv,
)


@dataclass
class BacktestResult:
    """Comprehensive out-of-sample risk, return, alpha, and cost metrics."""

    market: str
    strategy: str
    fee_regime: str
    cagr_pct: float
    vol_ann_pct: float
    sharpe: float
    sortino: float
    max_dd_pct: float
    calmar: float
    alpha_ann_pct: float
    alpha_tstat: float
    beta: float
    info_ratio: float
    turnover_ann_pct: float
    avg_gross_exposure: float
    equity_curve: pd.Series
    daily_returns: pd.Series


def generate_walkforward_forecasts(
    vol_df: pd.DataFrame,
    n_lags: int = 20,
    horizon: int = 5,
    mode: str = "panel",
    min_train_days: int = 220,
    refit_every: int = 20,
) -> pd.DataFrame:
    """Generate strictly causal expanding walk-forward volatility forecasts.

    At decision day index d (date t):
      - Training targets use ONLY windows whose entire target horizon ends on or before day d
        (i.e. k + n_lags + horizon - 1 <= d).
      - Input features X_now use strictly vol[d - n_lags + 1 : d + 1].
    """
    X_all, Y_all, _, _ = build_lagged_windows(vol_df, n_lags=n_lags, horizon=horizon)
    values = vol_df.to_numpy(dtype=np.float64)
    n_days = values.shape[0]
    purge = max(0, horizon - 1)

    if min_train_days < n_lags + horizon + 40:
        raise ValueError("min_train_days too small for reliable walk-forward estimation.")

    pred_rows: list[np.ndarray] = []
    pred_dates: list[pd.Timestamp] = []
    model: PanelVolatilityForecaster | None = None
    last_fit = -10**9

    for d in range(min_train_days, n_days):
        max_k = d - n_lags - horizon + 1
        if model is None or (d - last_fit) >= refit_every:
            model = PanelVolatilityForecaster(mode=mode, purge_gap=purge)
            model.fit(X_all[: max_k + 1], Y_all[: max_k + 1])
            last_fit = d
        x_now = values[d - n_lags + 1 : d + 1][::-1][np.newaxis, :, :]
        pred_rows.append(model.predict(x_now)[0])
        pred_dates.append(vol_df.index[d])

    return pd.DataFrame(pred_rows, index=pd.DatetimeIndex(pred_dates, name="date"), columns=vol_df.columns)


def simulate_portfolio(
    market_name: str,
    strategy_name: str,
    target_weights_df: pd.DataFrame,
    daily_returns_df: pd.DataFrame,
    fee_regime: FeeRegime,
    trading_days_per_year: int = 252,
    tax_exempt_tickers: frozenset[str] = frozenset(),
    benchmark_returns: pd.Series | None = None,
) -> BacktestResult:
    """Simulate a portfolio day by day with exact weight drift, brokerage, purchase tax, and funding.

    Decision weights at close of day t are applied strictly to the next day's return (t -> t+1).
    Rows of NaN represent non-rebalance days (weights drift organically at zero trading cost).
    """
    tickers = list(target_weights_df.columns)
    taxable_mask = np.array([t not in tax_exempt_tickers for t in tickers], dtype=bool)
    broker_rate = fee_regime.broker_bps / 10_000.0
    buy_tax_rate = fee_regime.buy_tax_bps / 10_000.0
    daily_funding = (fee_regime.funding_ann_pct / 100.0) / trading_days_per_year

    decision_dates = target_weights_df.index
    all_dates = daily_returns_df.index

    ret_vals: list[float] = []
    ret_dates: list[pd.Timestamp] = []
    turnovers: list[float] = []
    gross_exps: list[float] = []
    current_w = np.zeros(len(tickers), dtype=np.float64)

    for idx_t, dt in enumerate(decision_dates):
        pos = all_dates.get_loc(dt)
        if not isinstance(pos, int) or pos + 1 >= len(all_dates):
            break
        next_dt = all_dates[pos + 1]
        next_ret = daily_returns_df.iloc[pos + 1][tickers].to_numpy(dtype=np.float64)

        target_row = target_weights_df.iloc[idx_t].to_numpy(dtype=np.float64)
        cost = 0.0
        turnover = 0.0
        if not np.all(np.isnan(target_row)):
            dw = target_row - current_w
            turnover = 0.5 * float(np.sum(np.abs(dw)))
            broker_cost = broker_rate * float(np.sum(np.abs(dw)))

            long_before = np.maximum(current_w, 0.0)
            long_after = np.maximum(target_row, 0.0)
            net_buys = np.maximum(long_after - long_before, 0.0)
            tax_cost = buy_tax_rate * float(np.sum(net_buys[taxable_mask]))

            cost = broker_cost + tax_cost
            current_w = target_row.copy()

        net_exp = float(np.sum(current_w))
        funding_drag = net_exp * daily_funding
        gross_ret = float(np.dot(current_w, next_ret))
        net_ret = (1.0 - cost) * (1.0 + gross_ret - funding_drag) - 1.0

        ret_vals.append(net_ret)
        ret_dates.append(next_dt)
        turnovers.append(turnover)
        gross_exps.append(float(np.sum(np.abs(current_w))))

        equity_mult = max(1.0 + gross_ret - funding_drag, 1e-6)
        current_w = current_w * (1.0 + next_ret - daily_funding) / equity_mult

    ret_s = pd.Series(ret_vals, index=pd.DatetimeIndex(ret_dates, name="date"), name=strategy_name)
    equity = (1.0 + ret_s).cumprod()
    n_days = len(ret_s)
    ann = trading_days_per_year

    cagr = float(equity.iloc[-1] ** (ann / n_days) - 1.0)
    vol_ann = float(ret_s.std(ddof=1) * np.sqrt(ann))
    sharpe = float((ret_s.mean() / ret_s.std(ddof=1)) * np.sqrt(ann)) if vol_ann > 1e-12 else 0.0

    down = ret_s[ret_s < 0.0]
    down_vol = float(np.sqrt(np.mean(down ** 2)) * np.sqrt(ann)) if len(down) > 0 else 1e-12
    sortino = float((ret_s.mean() * ann) / down_vol) if down_vol > 1e-12 else 0.0

    max_dd = float((equity / equity.cummax() - 1.0).min())
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    alpha_ann, alpha_t, beta, info_ratio = 0.0, 0.0, 1.0, 0.0
    if benchmark_returns is not None:
        aligned = pd.concat([ret_s, benchmark_returns], axis=1).dropna()
        if len(aligned) > 20:
            y, x = aligned.iloc[:, 0].to_numpy(), aligned.iloc[:, 1].to_numpy()
            var_x = float(np.var(x, ddof=1))
            if var_x > 1e-12:
                beta = float(np.cov(x, y, ddof=1)[0, 1] / var_x)
                alpha_d = float(np.mean(y) - beta * np.mean(x))
                alpha_ann = alpha_d * ann
                resid = y - (alpha_d + beta * x)
                s2 = float(np.sum(resid ** 2) / max(len(y) - 2, 1))
                denom = max(float(np.sum((x - np.mean(x)) ** 2)), 1e-12)
                se_a = float(np.sqrt(s2 * (1.0 / len(y) + (np.mean(x) ** 2) / denom)))
                alpha_t = float(alpha_d / se_a) if se_a > 1e-12 else 0.0
            active = y - x
            te = float(np.std(active, ddof=1))
            info_ratio = float((np.mean(active) / te) * np.sqrt(ann)) if te > 1e-12 else 0.0

    return BacktestResult(
        market=market_name,
        strategy=strategy_name,
        fee_regime=fee_regime.name,
        cagr_pct=cagr * 100.0,
        vol_ann_pct=vol_ann * 100.0,
        sharpe=sharpe,
        sortino=sortino,
        max_dd_pct=max_dd * 100.0,
        calmar=calmar,
        alpha_ann_pct=alpha_ann * 100.0,
        alpha_tstat=alpha_t,
        beta=beta,
        info_ratio=info_ratio,
        turnover_ann_pct=float(np.mean(turnovers) * ann * 100.0),
        avg_gross_exposure=float(np.mean(gross_exps)),
        equity_curve=equity,
        daily_returns=ret_s,
    )


def run_market_backtest(
    market_key: str,
    horizon: int | None = None,
    rebal_freq: int | None = None,
    use_cache: bool = True,
) -> tuple[list[BacktestResult], pd.DataFrame]:
    """Run the full walk-forward backtest pipeline for a market across all its fee regimes."""
    spec: MarketSpec = MARKETS[market_key]
    h = spec.default_horizon if horizon is None else horizon
    rf = spec.default_rebal_freq if rebal_freq is None else rebal_freq

    ohlc, _ = load_hourly_ohlc(market_key, use_cache=use_cache)
    wick_cap = 1.12 if spec.key == "ftse100" else None
    vol_df = compute_garman_klass_rv(
        ohlc,
        include_overnight=spec.has_overnight_gap,
        min_bars_per_day=spec.min_bars_per_day,
        max_wick_ratio=wick_cap,
    )
    daily_prices = compute_daily_closes(ohlc["Close"]).reindex(vol_df.index).ffill()
    daily_returns = daily_prices.pct_change().fillna(0.0)

    pred_vol_df = generate_walkforward_forecasts(
        vol_df=vol_df,
        n_lags=20,
        horizon=h,
        mode="panel",
        min_train_days=spec.min_train_days,
        refit_every=20,
    )
    if spec.asset_class == "crypto":
        strat_weights = build_crypto_strategies(spec, daily_prices, vol_df, pred_vol_df, rebal_freq=rf)
    else:
        strat_weights = build_equity_strategies(spec, daily_prices, vol_df, pred_vol_df, rebal_freq=rf)

    all_results: list[BacktestResult] = []
    summary_rows: list[dict[str, object]] = []
    for regime in spec.fee_regimes:
        bench = simulate_portfolio(
            market_name=spec.display_name,
            strategy_name="Benchmark EW",
            target_weights_df=strat_weights["Benchmark EW"],
            daily_returns_df=daily_returns,
            fee_regime=regime,
            trading_days_per_year=spec.trading_days_per_year,
            tax_exempt_tickers=spec.tax_exempt_tickers,
            benchmark_returns=None,
        )
        for sname, wdf in strat_weights.items():
            res = bench if sname == "Benchmark EW" else simulate_portfolio(
                market_name=spec.display_name,
                strategy_name=sname,
                target_weights_df=wdf,
                daily_returns_df=daily_returns,
                fee_regime=regime,
                trading_days_per_year=spec.trading_days_per_year,
                tax_exempt_tickers=spec.tax_exempt_tickers,
                benchmark_returns=bench.daily_returns,
            )
            all_results.append(res)
            summary_rows.append(
                {
                    "market": spec.display_name,
                    "regime": regime.name,
                    "strategy": res.strategy,
                    "cagr_pct": res.cagr_pct,
                    "vol_ann_pct": res.vol_ann_pct,
                    "sharpe": res.sharpe,
                    "sortino": res.sortino,
                    "max_dd_pct": res.max_dd_pct,
                    "calmar": res.calmar,
                    "alpha_ann_pct": res.alpha_ann_pct,
                    "alpha_tstat": res.alpha_tstat,
                    "beta": res.beta,
                    "info_ratio": res.info_ratio,
                    "turnover_ann_pct": res.turnover_ann_pct,
                }
            )
    return all_results, pd.DataFrame(summary_rows)
