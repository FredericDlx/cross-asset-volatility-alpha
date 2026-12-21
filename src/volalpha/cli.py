"""Command-line interface for forecasting, walk-forward backtesting, and figure generation."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from volalpha.backtest import run_market_backtest
from volalpha.data import load_hourly_ohlc
from volalpha.plotting import generate_all_figures
from volalpha.universes import MARKETS
from volalpha.volatility import (
    PanelVolatilityForecaster,
    build_lagged_windows,
    compute_close_to_close_rv,
    compute_garman_klass_rv,
    evaluate_forecaster,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)


def cmd_forecast(args: argparse.Namespace) -> None:
    spec = MARKETS[args.market]
    ohlc, names = load_hourly_ohlc(args.market, use_cache=args.use_cache)
    wick_cap = 1.12 if spec.key == "ftse100" else None

    if args.estimator == "gk":
        vol_df = compute_garman_klass_rv(
            ohlc,
            include_overnight=spec.has_overnight_gap,
            min_bars_per_day=spec.min_bars_per_day,
            max_wick_ratio=wick_cap,
        )
    else:
        vol_df = compute_close_to_close_rv(
            ohlc["Close"],
            include_overnight=spec.has_overnight_gap,
            min_bars_per_day=spec.min_bars_per_day,
        )

    metrics = evaluate_forecaster(
        vol_df,
        n_lags=args.lags,
        horizon=args.horizon,
        mode=args.mode,
        estimator_name=args.estimator,
    )
    print(
        f"\n=== {spec.display_name} OOS Volatility Forecast ({args.mode}, {args.estimator.upper()}, J+{args.horizon}) ===\n"
        f"  Model    : RMSE={metrics.rmse_daily*100:.4f}% | MAE={metrics.mae_daily*100:.4f}% "
        f"| QLIKE={metrics.qlike:.4f} | R²(log)={metrics.r2_log_global:.4f} | R²(lvl)={metrics.r2_level_global:.4f}\n"
        f"  Baseline : RMSE={metrics.baseline_rmse_daily*100:.4f}% | QLIKE={metrics.baseline_qlike:.4f}"
    )

    Xw, Yt, _, Xlat = build_lagged_windows(vol_df, n_lags=args.lags, horizon=args.horizon)
    model = PanelVolatilityForecaster(mode=args.mode, purge_gap=max(0, args.horizon - 1)).fit(Xw, Yt)
    pred = model.predict(Xlat)[0]
    ann = np.sqrt(spec.trading_days_per_year)

    table = pd.DataFrame(
        {
            "ticker": list(vol_df.columns),
            "name": [names.get(t, t) for t in vol_df.columns],
            "vol_last_pct": vol_df.iloc[-1].to_numpy() * 100.0,
            "vol_20d_mean_pct": vol_df.iloc[-args.lags:].mean().to_numpy() * 100.0,
            f"pred_j{args.horizon}_daily_pct": pred * 100.0,
            f"pred_j{args.horizon}_ann_pct": pred * ann * 100.0,
        }
    ).sort_values(f"pred_j{args.horizon}_ann_pct", ascending=False)

    with pd.option_context("display.max_rows", 120, "display.width", 120, "display.float_format", "{:.2f}".format):
        print(f"\n--- {len(table)} Predicted Volatilities (as of {vol_df.index[-1].strftime('%Y-%m-%d')}) ---")
        print(table.to_string(index=False))

    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.output_csv, index=False)
        print(f"\nSaved forecast CSV to {args.output_csv}")


def cmd_backtest(args: argparse.Namespace) -> None:
    _, summary_df = run_market_backtest(
        market_key=args.market,
        horizon=args.horizon,
        rebal_freq=args.rebal_freq,
        use_cache=args.use_cache,
    )
    for regime, grp in summary_df.groupby("regime", sort=False):
        print(f"\n--- {MARKETS[args.market].display_name} | {regime} ---")
        disp = grp.drop(columns=["market", "regime"])
        with pd.option_context("display.max_columns", 20, "display.width", 145, "display.float_format", "{:.2f}".format):
            print(disp.to_string(index=False))

    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(args.output_csv, index=False)
        print(f"\nSaved backtest summary to {args.output_csv}")


def cmd_report(args: argparse.Namespace) -> None:
    paths = generate_all_figures(fig_dir=args.fig_dir)
    print("\nGenerated publication figures:")
    for p in paths:
        print(f"  - {p}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="volalpha",
        description="Cross-Asset Intraday Volatility Forecasting & Walk-Forward Alpha Research Lab.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_f = sub.add_parser("forecast", help="Forecast J+1 or J+H volatilities for a market universe.")
    p_f.add_argument("--market", choices=list(MARKETS), default="cac40")
    p_f.add_argument("--estimator", choices=["gk", "close"], default="gk")
    p_f.add_argument("--mode", choices=["panel", "joint", "own_only"], default="panel")
    p_f.add_argument("--lags", type=int, default=20)
    p_f.add_argument("--horizon", type=int, default=1)
    p_f.add_argument("--use-cache", action="store_true")
    p_f.add_argument("--output-csv", type=Path, default=None)
    p_f.set_defaults(func=cmd_forecast)

    p_b = sub.add_parser("backtest", help="Run strictly causal walk-forward strategy backtests.")
    p_b.add_argument("--market", choices=list(MARKETS), default="cac40")
    p_b.add_argument("--horizon", type=int, default=None)
    p_b.add_argument("--rebal-freq", type=int, default=None)
    p_b.add_argument("--use-cache", action="store_true")
    p_b.add_argument("--output-csv", type=Path, default=None)
    p_b.set_defaults(func=cmd_backtest)

    p_r = sub.add_parser("report", help="Generate all 4 cross-market research figures into docs/figures/.")
    p_r.add_argument("--fig-dir", type=Path, default=Path("docs/figures"))
    p_r.set_defaults(func=cmd_report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
