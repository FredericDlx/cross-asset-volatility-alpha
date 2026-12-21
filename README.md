**🇬🇧 English** | [🇫🇷 Version française](README.fr.md)

# Cross-Asset Intraday Volatility Forecasting & Walk-Forward Alpha Lab

[![CI](https://img.shields.io/badge/tests-pytest%20%2B%20no--leakage-brightgreen)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-slate)](LICENSE)

A production-structured quantitative research library that downloads **intraday hourly OHLC data** across **5 major global markets (222 assets)**, forecasts multi-asset realized volatility from the past 20 periods using **Garman-Klass OHLC variance + Purged Panel Ridge**, and evaluates whether volatility forecasts generate real out-of-sample risk-adjusted alpha after **exact market-specific transaction taxes (French TTF 0.40%, UK SDRT 0.50%), brokerage, slippage, and perpetual funding**.

---

## Key Empirical Findings

1. **Intraday Session Length Governs Forecastability** — Across 222 real assets, hourly Garman-Klass realized volatility ($R^2(\log)$ out-of-sample) scales monotonically with continuous intraday trading hours:
   - **Dow Jones 30** (6.5h/day NYSE): $R^2(\log) = 0.32$ (`J+1`) / $0.38$ (`J+5`)
   - **CAC 40, DAX 40, FTSE 100** (8.5h/day Europe/London): $R^2(\log) = 0.47\text{–}0.48$ (`J+1`) / $0.54\text{–}0.57$ (`J+5`)
   - **Top-15 Crypto** (24h/day continuous, zero overnight gap): $R^2(\log) = \mathbf{0.71}$ (`J+1`) / $\mathbf{0.66}$ (`J+5`)
2. **Universal Risk Reduction (5/5 Markets), Regime-Dependent Directional Alpha** — Forecast-driven covariance ($\hat{\Sigma}_t = D_{\text{pred},t}\,R_{\text{LW},t}\,D_{\text{pred},t}$) cuts realized portfolio volatility by **20%–37%** and slashes max drawdowns across **every single market**. However, directional outperformance over equal-weight indices is **regime-dependent**:
   - **CAC 40 & Dow 30**: Dynamic Min-Variance & Low-Vol outperform strongly (net Sharpe **1.22** vs 0.63 on CAC 40 even after French TTF; **1.04** vs 0.58 DJIA on Dow 30).
   - **FTSE 100**: Naive Low-Vol lags during a cyclical mining/bank rally, yet Dynamic Min-Variance still lifts net Sharpe (**1.66** vs 1.37 on CFD/swap).
   - **DAX 40**: Defensive tilts reduce volatility (-22%) but trail the defense/energy-led rally, where zero-TTF short-term Mean-Reversion outperforms (**Sharpe 0.94** vs 0.71).
   - **Crypto Top-15** (through a **-65% BTC / -73% altcoin drawdown**): Coupling a 30-day trend filter with $1/\hat{\sigma}$ sizing and volatility targeting delivers **+15.3% to +23.5% net CAGR** at realistic **Kraken Pro Maker fees (22 bps)** while cutting max drawdown from **-73.2% to -29% / -30%**.
3. **Purchase Transaction Taxes Destroy High-Frequency Equity Rebalancing** — Modeling exact French TTF (`0.40%` on French-HQ buys, exempting `AIR.PA`, `MT.AS`, `ENX.PA`, `ERF.PA`, `STLAP.PA`, `STMPA.PA`) and UK SDRT (`0.50%`) proves that daily rebalancing collapses CAC 40 Min-Variance Sharpe from **1.44 gross → 0.50 net**, whereas monthly (`20d`) rebalancing preserves **1.22 net Sharpe**.

![Forecast Precision Across 5 Markets](docs/figures/fig1_forecast_accuracy.png)

---

## Out-of-Sample Walk-Forward Results

All backtests use **strictly causal expanding walk-forward retraining** (re-fitted every 20 trading days with purged cross-validation), **exact inter-rebalance weight drift**, and **unit-tested look-ahead invariance** (`tests/test_no_leakage.py`).

![Out-of-Sample Equity Curves and Crypto Drawdown Protection](docs/figures/fig2_oos_equity_curves.png)

### Cross-Market Summary (Default Cadence, Net of Realistic Costs)

| Market (Assets) | OOS Window | Realistic Cost Model | Best Strategy (Net) | Net CAGR | Ann. Vol | **Net Sharpe** (vs Bench.) | Max DD (vs Bench.) |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **CAC 40** (40) | 2025-01 → 2026-12 (498d) | Cash FR (`5 bps + 0.40% TTF`) | Min-Variance Dynamic (`20d`) | **+14.42%** | 11.55% | **1.22** *(vs 0.63)* | **-9.86%** *(vs -15.34%)* |
| **Dow Jones 30** (30) | 2024-12 → 2026-12 (491d) | US IBKR (`2 bps, 0% Tax`) | Low-Vol Top 10 / Min-Var (`20d`) | **+13.66%** / **+12.58%** | 13.20% / 12.27% | **1.04** / **1.03** *(vs 0.58 DJIA)* | **-11.65%** *(vs -16.52%)* |
| **FTSE 100** (97) | 2025-01 → 2026-12 (498d) | UK CFD (`3 bps, 0% SDRT`) | Min-Variance Dynamic (`20d`) | **+18.28%** | 10.45% | **1.66** *(vs 1.37)* | **-10.80%** *(vs -13.67%)* |
| **DAX 40** (40) | 2025-01 → 2026-12 (498d) | Xetra (`2 bps, 0% Tax`) | Mean-Rev 5d Raw (`20d`) | **+16.84%** | 18.25% | **0.94** *(vs 0.71)* | -17.20% *(vs -15.06%)* |
| **Crypto Top-15** (15) | 2024-08 → 2026-12 (853d) | Kraken Pro Tier 3 (`22 bps Maker`) | Trend 30d × Inv-Vol + VT (`7d`) | **+15.31%** | 27.92% | **0.65** *(vs -0.01 BTC)* | **-30.49%** *(vs -65.44% BTC)* |

![Transaction Tax Friction vs Rebalancing Cadence](docs/figures/fig3_tax_and_cadence_impact.png)

![Cross-Market Net Sharpe and Volatility Reduction Matrix](docs/figures/fig4_cross_market_regime_matrix.png)

---

## Methodology & Engineering Highlights

### 1. Intraday Garman-Klass Realized Volatility
For each asset $i$ and trading session $t$, hourly OHLC bars $(O_\tau, H_\tau, L_\tau, C_\tau)$ are aggregated via the Garman-Klass (1980) range estimator plus overnight close-to-open variance (omitted for 24/7 crypto):

$$\sigma_{i,t}^{\text{GK}} = \sqrt{\mathbb{1}_{\text{eq}}\left(\ln\frac{O_{i,t,1}}{C_{i,t-1,\text{last}}}\right)^2 + \sum_{\tau \in t}\max\!\left(0,\ \frac{1}{2}\left(\ln\frac{H_{i,\tau}}{L_{i,\tau}}\right)^2 - (2\ln 2 - 1)\left(\ln\frac{C_{i,\tau}}{O_{i,\tau}}\right)^2\right)}$$

For multi-day horizon $H \in \{1, 5\}$, the target is the RMS daily volatility $\sigma_{i, t+1:t+H} = \sqrt{\frac{1}{H}\sum_{h=1}^H \sigma_{i,t+h}^2}$.

### 2. Multi-Output Panel Ridge with Purged SVD Cross-Validation
- **Features**: Strictly the 20 lagged log-volatilities of asset $i$ plus the 20 lagged cross-sectional market mean log-volatilities (`panel` mode), with optional direct multivariate `joint` ($20K \to K$) and `own_only` baselines.
- **Optimization**: One thin SVD per chronological `TimeSeriesSplit` fold (with `gap = horizon - 1` purging to prevent overlapping-target leakage) evaluates 35 regularization strengths $\alpha$ simultaneously in milliseconds.
- **Unbiased Level Recovery**: Non-parametric Duan smearing estimator $\hat{\sigma}_{i,t+H} = \exp(\hat{z}_{i,t+H})\cdot \frac{1}{N}\sum_{s=1}^N \exp(z_{i,s} - \hat{z}_{i,s})$ guarantees strictly positive forecasts and minimizes Patton's (2011) QLIKE loss.

### 3. Real-World Market Microstructure Data Hygiene
- **LSE `.L` Feed Sanitizer** (`sanitize_lse_gbx_gbp`): Automatically detects and normalizes Yahoo Finance's persistent 100× `GBX ↔ GBP` scale jumps (observed on `CCEP.L`, `CPG.L`, `IHG.L`) and caps LSE off-book opening/wick glitches (`HLN.L`, `LLOY.L`, `BA.L`).
- **Normalized SLSQP Optimizer**: Scales daily covariance matrices $\hat{\Sigma}_t = D_{\text{pred},t}\,R_{\text{LW},t}\,D_{\text{pred},t}$ by $10^4$ (to $\%^2$) so SLSQP converges reliably to machine tolerance (`ftol=1e-12`).
- **Exact Accounting**: Inter-rebalance weight drift, purchase-only TTF/SDRT with entity-level HQ exemptions, and pro-rata perpetual funding (eliminating artificial leverage creep on buy-and-hold benchmarks).

---

## Project Structure

```text
.
├── pyproject.toml                  # uv-managed dependencies & `volalpha` CLI entry point
├── .github/workflows/ci.yml        # Automated pytest CI on every push/PR
├── docs/figures/                   # Publication charts generated from live cached data
├── src/volalpha/
│   ├── universes.py                # 5 market definitions, tax exemptions, fee regimes
│   ├── data.py                     # Hourly OHLC loaders (yfinance, Binance, Wikipedia) + LSE sanitizer
│   ├── volatility.py               # Garman-Klass & Close-to-Close RV, Panel Ridge SVD-CV, QLIKE
│   ├── portfolio.py                # Dynamic Min-Variance, Risk Parity, Low-Vol, Trend/Mom, Mean-Rev
│   ├── backtest.py                 # Strictly causal walk-forward engine & exact fee/tax accounting
│   ├── plotting.py                 # Reproducible figure generation pipeline
│   └── cli.py                      # Unified CLI (`forecast`, `backtest`, `report`)
└── tests/
    ├── test_no_leakage.py          # Programmatic causal-invariance proof (zero look-ahead bias)
    ├── test_volatility.py          # SVD Ridge == sklearn Ridge, GK positivity, LSE 100x sanitizer
    └── test_backtest.py            # French TTF, UK SDRT, weight drift, funding, Min-Var constraints
```

---

## Quick Start

```bash
# 1. Install environment with uv
uv sync

# 2. Forecast J+1 volatilities for all 40 CAC 40 stocks (or dow30, dax40, ftse100, crypto)
uv run volalpha forecast --market cac40 --estimator gk --horizon 1

# 3. Run strictly causal walk-forward backtests
uv run volalpha backtest --market cac40 --horizon 5 --rebal-freq 20 --use-cache
uv run volalpha backtest --market crypto --horizon 5 --rebal-freq 7 --use-cache

# 4. Regenerate all 4 cross-market figures
uv run volalpha report

# 5. Run full unit & no-lookahead test suite
uv run pytest -v
```

---

## Honest Limitations & Next Research Extensions

- **Sample Horizon & Survivorship Bias**: Yahoo Finance caps `1h` equity history at ~720 trading days (~2 years OOS), and using current index rosters introduces mild retrospective survivorship bias on 2025–2026 reshuffles (e.g., `GOOGL` replacing `VZ` in DJIA, `ENX`/`FGR` entering CAC 40).
- **LSE Off-Book Prints**: Yahoo `.L` feeds mix LSE off-book prints into hourly `Open`/`High`/`Low`; production UK deployment should use a clean *SETS order-book only* feed.
- **Next Research Step — Pure Volatility Arbitrage (RV vs IV)**: On equities, volatility forecasts alone are regime-sensitive for directional alpha. The purest alpha extension is comparing our `J+5` realized volatility forecasts ($R^2 = 0.71$ on crypto) against ATM implied volatility (`DVOL` / CME `MBT` options / CBOE equity options) with band delta-hedging.

---

*Disclaimer: This repository is strictly for quantitative research and educational purposes and does not constitute investment advice.*
