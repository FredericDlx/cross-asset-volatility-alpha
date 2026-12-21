"""Cross-Asset Intraday Volatility Forecasting & Walk-Forward Alpha Lab."""

from volalpha.backtest import BacktestResult, generate_walkforward_forecasts, run_market_backtest, simulate_portfolio
from volalpha.data import compute_daily_closes, load_hourly_ohlc, sanitize_lse_gbx_gbp
from volalpha.universes import MARKETS, FeeRegime, MarketSpec
from volalpha.volatility import (
    ForecastMetrics,
    PanelVolatilityForecaster,
    build_lagged_windows,
    compute_close_to_close_rv,
    compute_garman_klass_rv,
    compute_qlike,
    evaluate_forecaster,
)

__all__ = [
    "BacktestResult",
    "FeeRegime",
    "ForecastMetrics",
    "MARKETS",
    "MarketSpec",
    "PanelVolatilityForecaster",
    "build_lagged_windows",
    "compute_close_to_close_rv",
    "compute_daily_closes",
    "compute_garman_klass_rv",
    "compute_qlike",
    "evaluate_forecaster",
    "generate_walkforward_forecasts",
    "load_hourly_ohlc",
    "run_market_backtest",
    "sanitize_lse_gbx_gbp",
    "simulate_portfolio",
]
