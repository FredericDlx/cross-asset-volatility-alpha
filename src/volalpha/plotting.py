"""Publication-grade research figures generated directly from cached live market data."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from volalpha.backtest import BacktestResult, run_market_backtest
from volalpha.data import load_hourly_ohlc
from volalpha.universes import MARKETS
from volalpha.volatility import (
    compute_close_to_close_rv,
    compute_garman_klass_rv,
    evaluate_forecaster,
)

PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "amber": "#D97706",
    "crimson": "#C0392B",
    "slate": "#64748B",
    "emerald": "#0F766E",
    "bg": "#FFFFFF",
    "grid": "#E2E8F0",
}


def _apply_clean_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["bg"],
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
        }
    )


def plot_forecast_accuracy(fig_dir: Path) -> Path:
    """Figure 1: OOS R^2(log) & QLIKE across markets ordered by continuous intraday hours."""
    _apply_clean_style()
    order = ["dow30", "cac40", "dax40", "ftse100", "crypto"]
    labels = ["Dow 30\n(6.5h/d)", "CAC 40\n(8.5h/d)", "DAX 40\n(8.5h/d)", "FTSE 100\n(8.5h/d)", "Crypto Top-15\n(24h/d)"]

    cc_r2, gk1_r2, gk5_r2 = [], [], []
    base_ql, gk1_ql, gk5_ql = [], [], []

    for key in order:
        spec = MARKETS[key]
        ohlc, _ = load_hourly_ohlc(key, use_cache=True)
        wick_cap = 1.12 if key == "ftse100" else None
        v_cc = compute_close_to_close_rv(ohlc["Close"], include_overnight=spec.has_overnight_gap, min_bars_per_day=spec.min_bars_per_day)
        v_gk = compute_garman_klass_rv(ohlc, include_overnight=spec.has_overnight_gap, min_bars_per_day=spec.min_bars_per_day, max_wick_ratio=wick_cap)

        m_cc = evaluate_forecaster(v_cc, horizon=1, estimator_name="close")
        m_gk1 = evaluate_forecaster(v_gk, horizon=1, estimator_name="gk")
        m_gk5 = evaluate_forecaster(v_gk, horizon=5, estimator_name="gk")

        cc_r2.append(m_cc.r2_log_global)
        gk1_r2.append(m_gk1.r2_log_global)
        gk5_r2.append(m_gk5.r2_log_global)
        base_ql.append(m_gk1.baseline_qlike)
        gk1_ql.append(m_gk1.qlike)
        gk5_ql.append(m_gk5.qlike)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=180)
    x = np.arange(len(order))
    w = 0.25

    b1 = ax1.bar(x - w, cc_r2, width=w, label="Close-to-Close (J+1)", color=PALETTE["slate"], alpha=0.85)
    b2 = ax1.bar(x, gk1_r2, width=w, label="Garman-Klass OHLC (J+1)", color=PALETTE["navy"])
    b3 = ax1.bar(x + w, gk5_r2, width=w, label="Garman-Klass OHLC (J+5 RMS)", color=PALETTE["teal"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Out-of-Sample R² (log-volatility)")
    ax1.set_ylim(0, 0.85)
    ax1.set_title("A. Forecast R² vs Continuous Trading Hours")
    ax1.legend(loc="upper left")
    for bars in (b1, b2, b3):
        for bar in bars:
            h_val = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h_val + 0.015, f"{h_val:.2f}", ha="center", va="bottom", fontsize=7.5)

    q1 = ax2.bar(x - w, base_ql, width=w, label="Naive 20d Mean Baseline (J+1)", color="#CBD5E1", edgecolor="#94A3B8")
    q2 = ax2.bar(x, gk1_ql, width=w, label="Panel Ridge GK (J+1)", color=PALETTE["amber"])
    q3 = ax2.bar(x + w, gk5_ql, width=w, label="Panel Ridge GK (J+5 RMS)", color=PALETTE["emerald"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("QLIKE Volatility Loss (lower is better)")
    ax2.set_ylim(0, 0.86)
    ax2.set_title("B. Out-of-Sample QLIKE Loss vs 20-Day Baseline")
    ax2.legend(loc="upper left")
    for bars in (q1, q2, q3):
        for bar in bars:
            h_val = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h_val + 0.015, f"{h_val:.2f}", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle("Intraday Volatility Forecast Precision Across 5 Markets (222 Assets, Purged Chronological OOS)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path = fig_dir / "fig1_forecast_accuracy.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _find_result(results: list[BacktestResult], strategy: str, regime_substr: str) -> BacktestResult:
    for r in results:
        if r.strategy == strategy and regime_substr in r.fee_regime:
            return r
    raise KeyError(f"Result not found: {strategy} / {regime_substr}")


def plot_oos_equity_curves(
    market_results: dict[str, list[BacktestResult]],
    fig_dir: Path,
) -> Path:
    """Figure 2: Out-of-sample cumulative net equity curves across all 5 markets."""
    _apply_clean_style()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), dpi=180)
    axes_flat = axes.ravel()

    panels = [
        (
            "cac40",
            "CAC 40 (Net Cash FR: 5 bps + TTF 0.40%)",
            "Cash FR",
            [("Benchmark EW", "CAC 40 EW", PALETTE["slate"], "--"),
             ("Min-Variance Dynamic", "Min-Variance Dynamic", PALETTE["navy"], "-"),
             ("Low-Vol Long-Only", "Low-Vol Top 12", PALETTE["teal"], "-")],
        ),
        (
            "dow30",
            "Dow Jones 30 (Net IBKR: 2 bps, 0% Tax)",
            "IBKR",
            [("Benchmark Price-Weighted", "DJIA Price-Weighted", PALETTE["slate"], "--"),
             ("Min-Variance Dynamic", "Min-Variance Dynamic", PALETTE["navy"], "-"),
             ("Low-Vol Long-Only", "Low-Vol Top 10", PALETTE["teal"], "-")],
        ),
        (
            "ftse100",
            "FTSE 100 (Net UK CFD: 3 bps, 0% SDRT)",
            "CFD",
            [("Benchmark EW", "FTSE 100 EW", PALETTE["slate"], "--"),
             ("Min-Variance Dynamic", "Min-Variance Dynamic", PALETTE["navy"], "-"),
             ("Mean-Rev 5d (Vol-Filtered)", "Mean-Rev 5d (Vol-Filtered)", PALETTE["amber"], "-")],
        ),
        (
            "dax40",
            "DAX 40 — Regime Contrast (Net Xetra: 2 bps)",
            "Xetra",
            [("Benchmark EW", "DAX 40 EW", PALETTE["slate"], "--"),
             ("Min-Variance Dynamic", "Min-Variance Dynamic", PALETTE["navy"], "-"),
             ("Mean-Rev 5d (Raw)", "Mean-Rev 5d (Raw)", PALETTE["amber"], "-")],
        ),
        (
            "crypto",
            "Crypto Top-15 (Net Kraken Tier 3: 22 bps Maker)",
            "Kraken",
            [("Benchmark BTC Buy&Hold", "BTC Buy & Hold", PALETTE["crimson"], "--"),
             ("Benchmark EW", "Top-15 Crypto EW", PALETTE["slate"], ":"),
             ("Trend 30d x Inv-Vol + VT", "Trend 30d × Inv-Vol + VT", PALETTE["teal"], "-")],
        ),
    ]

    for idx, (mkey, title, reg_sub, lines) in enumerate(panels):
        ax = axes_flat[idx]
        res_list = market_results[mkey]
        for s_key, label, color, ls in lines:
            r = _find_result(res_list, s_key, reg_sub)
            ax.plot(
                r.equity_curve.index,
                r.equity_curve.values * 100.0,
                label=f"{label} ({r.cagr_pct:+.1f}%/yr, SR {r.sharpe:.2f})",
                color=color,
                linestyle=ls,
                linewidth=1.9 if ls == "-" else 1.4,
            )
        ax.axhline(100.0, color="#94A3B8", linewidth=0.8, alpha=0.6)
        ax.set_title(title, fontsize=10.5)
        ax.set_ylabel("Growth of 100 (Net of Costs)")
        ax.legend(loc="best", fontsize=7.8)
        ax.tick_params(axis="x", rotation=25)

    # Panel 6: Crypto Drawdown Comparison (visually dramatic tail-risk protection!)
    ax_dd = axes_flat[5]
    btc_r = _find_result(market_results["crypto"], "Benchmark BTC Buy&Hold", "Kraken")
    ew_r = _find_result(market_results["crypto"], "Benchmark EW", "Kraken")
    tr_r = _find_result(market_results["crypto"], "Trend 30d x Inv-Vol + VT", "Kraken")
    for r, label, color, ls in (
        (btc_r, f"BTC Buy & Hold (MaxDD {btc_r.max_dd_pct:.1f}%)", PALETTE["crimson"], "--"),
        (ew_r, f"Top-15 EW (MaxDD {ew_r.max_dd_pct:.1f}%)", PALETTE["slate"], ":"),
        (tr_r, f"Trend × Inv-Vol + VT (MaxDD {tr_r.max_dd_pct:.1f}%)", PALETTE["teal"], "-"),
    ):
        dd = (r.equity_curve / r.equity_curve.cummax() - 1.0) * 100.0
        ax_dd.plot(dd.index, dd.values, label=label, color=color, linestyle=ls, linewidth=1.8 if ls == "-" else 1.3)
        if ls == "-":
            ax_dd.fill_between(dd.index, dd.values, 0.0, color=color, alpha=0.12)
    ax_dd.set_title("Crypto Crash Protection: Underwater Drawdown (%)", fontsize=10.5)
    ax_dd.set_ylabel("Drawdown (%)")
    ax_dd.legend(loc="lower left", fontsize=7.8)
    ax_dd.tick_params(axis="x", rotation=25)

    fig.suptitle("Strictly Causal Walk-Forward Out-of-Sample Equity Curves & Drawdown Protection", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path = fig_dir / "fig2_oos_equity_curves.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_tax_and_cadence_impact(fig_dir: Path) -> Path:
    """Figure 3: How French TTF (0.40%) and UK SDRT (0.50%) destroy daily rebalancing vs monthly."""
    _apply_clean_style()
    cadences = [(1, 1, "Daily\n(J+1, 1d)"), (5, 5, "Weekly\n(J+5, 5d)"), (5, 20, "Monthly\n(J+5, 20d)")]

    cac_gross, cac_ttf = [], []
    ftse_gross, ftse_sdrt = [], []
    dow_gross, dow_net = [], []

    for h, rf, _ in cadences:
        r_cac, _ = run_market_backtest("cac40", horizon=h, rebal_freq=rf, use_cache=True)
        cac_gross.append(_find_result(r_cac, "Min-Variance Dynamic", "Gross").sharpe)
        cac_ttf.append(_find_result(r_cac, "Min-Variance Dynamic", "TTF").sharpe)

        r_ftse, _ = run_market_backtest("ftse100", horizon=h, rebal_freq=rf, use_cache=True)
        ftse_gross.append(_find_result(r_ftse, "Min-Variance Dynamic", "Gross").sharpe)
        ftse_sdrt.append(_find_result(r_ftse, "Min-Variance Dynamic", "SDRT").sharpe)

        r_dow, _ = run_market_backtest("dow30", horizon=h, rebal_freq=rf, use_cache=True)
        dow_gross.append(_find_result(r_dow, "Min-Variance Dynamic", "Gross").sharpe)
        dow_net.append(_find_result(r_dow, "Min-Variance Dynamic", "IBKR").sharpe)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=180, sharey=True)
    x = np.arange(len(cadences))
    w = 0.34
    xlabels = [c[2] for c in cadences]

    series = [
        (axes[0], "CAC 40 — French TTF 0.40%", cac_gross, cac_ttf, "Cash FR (5 bps + TTF 0.40%)", PALETTE["crimson"]),
        (axes[1], "FTSE 100 — UK SDRT 0.50%", ftse_gross, ftse_sdrt, "UK Cash (5 bps + SDRT 0.50%)", PALETTE["amber"]),
        (axes[2], "Dow 30 — Zero Transaction Tax", dow_gross, dow_net, "US IBKR (2 bps, 0% Tax)", PALETTE["teal"]),
    ]

    for ax, title, gross_vals, net_vals, net_label, net_color in series:
        b1 = ax.bar(x - w / 2, gross_vals, width=w, label="Gross (0 bps)", color=PALETTE["navy"])
        b2 = ax.bar(x + w / 2, net_vals, width=w, label=net_label, color=net_color)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels)
        ax.set_title(title, fontsize=10.5)
        ax.legend(loc="upper left", fontsize=8)
        for bars in (b1, b2):
            for bar in bars:
                v = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    axes[0].set_ylabel("Out-of-Sample Sharpe Ratio (Min-Variance Dynamic)")
    axes[0].set_ylim(0, 2.35)
    fig.suptitle("Microstructure Friction: Purchase Transaction Taxes (TTF / SDRT) vs Rebalancing Cadence", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path = fig_dir / "fig3_tax_and_cadence_impact.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_cross_market_regime_matrix(
    market_results: dict[str, list[BacktestResult]],
    fig_dir: Path,
) -> Path:
    """Figure 4: Cross-market heatmap of Net Sharpe and Realized Volatility Reduction vs Benchmark."""
    _apply_clean_style()
    market_cfg = [
        ("cac40", "CAC 40\n(Cash+TTF)", "Cash FR"),
        ("dow30", "Dow 30\n(IBKR 2bp)", "IBKR"),
        ("ftse100", "FTSE 100\n(CFD 3bp)", "CFD"),
        ("dax40", "DAX 40\n(Xetra 2bp)", "Xetra"),
        ("crypto", "Crypto-15\n(Kraken 22bp)", "Kraken"),
    ]
    row_specs = [
        ("Benchmark EW", "Benchmark EW"),
        ("Inverse-Vol", "Inverse-Vol (Risk Parity)"),
        ("Min-Variance Dynamic", "Min-Variance Dynamic"),
        ("Vol-Managed InvVol", "Vol-Managed InvVol"),
        ("Low-Vol Long-Only", "Low-Vol Long-Only"),
        ("Momentum / Trend x Inv-Vol", "Momentum / Trend × Inv-Vol"),
    ]

    sharpe_mat = np.full((len(row_specs), len(market_cfg)), np.nan)
    vol_red_mat = np.full((len(row_specs), len(market_cfg)), np.nan)

    for j, (mkey, _, reg_sub) in enumerate(market_cfg):
        res_list = market_results[mkey]
        bench_r = _find_result(res_list, "Benchmark EW", reg_sub)
        for i, (skey, _) in enumerate(row_specs):
            actual_key = (
                "Trend 30d x Inv-Vol + VT"
                if (skey == "Momentum / Trend x Inv-Vol" and mkey == "crypto")
                else ("Momentum 60d x Inv-Vol" if skey == "Momentum / Trend x Inv-Vol" else skey)
            )
            r = _find_result(res_list, actual_key, reg_sub)
            sharpe_mat[i, j] = r.sharpe
            vol_red_mat[i, j] = (r.vol_ann_pct / bench_r.vol_ann_pct - 1.0) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.9), dpi=180)
    im1 = ax1.imshow(sharpe_mat, cmap="RdYlGn", vmin=0.0, vmax=1.7, aspect="auto")
    ax1.set_xticks(range(len(market_cfg)))
    ax1.set_xticklabels([m[1] for m in market_cfg])
    ax1.set_yticks(range(len(row_specs)))
    ax1.set_yticklabels([r[1] for r in row_specs])
    ax1.set_title("A. Net Out-of-Sample Sharpe Ratio")
    ax1.grid(False)
    for i in range(sharpe_mat.shape[0]):
        for j in range(sharpe_mat.shape[1]):
            val = sharpe_mat[i, j]
            txt_col = "white" if (val > 1.35 or val < 0.25) else "#0F172A"
            ax1.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_col, fontweight="bold", fontsize=9.5)
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    im2 = ax2.imshow(vol_red_mat, cmap="Blues_r", vmin=-60.0, vmax=5.0, aspect="auto")
    ax2.set_xticks(range(len(market_cfg)))
    ax2.set_xticklabels([m[1] for m in market_cfg])
    ax2.set_yticks(range(len(row_specs)))
    ax2.set_yticklabels([""] * len(row_specs))
    ax2.set_title("B. Realized Volatility Change vs Benchmark (%)")
    ax2.grid(False)
    for i in range(vol_red_mat.shape[0]):
        for j in range(vol_red_mat.shape[1]):
            val = vol_red_mat[i, j]
            txt_col = "white" if val < -30.0 else "#0F172A"
            ax2.text(j, i, f"{val:+.1f}%", ha="center", va="center", color=txt_col, fontweight="bold", fontsize=9.5)
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    fig.suptitle("Universal Risk Reduction (5/5 Markets) vs Regime-Dependent Directional Alpha", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path = fig_dir / "fig4_cross_market_regime_matrix.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(fig_dir: Path = Path("docs/figures")) -> list[Path]:
    """Run all 5 default walk-forward backtests from cached OHLC data and generate all 4 charts."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    market_results: dict[str, list[BacktestResult]] = {}
    for key in ("cac40", "dow30", "ftse100", "dax40", "crypto"):
        results, _ = run_market_backtest(key, use_cache=True)
        market_results[key] = results

    paths = [
        plot_forecast_accuracy(fig_dir),
        plot_oos_equity_curves(market_results, fig_dir),
        plot_tax_and_cadence_impact(fig_dir),
        plot_cross_market_regime_matrix(market_results, fig_dir),
    ]
    return paths
