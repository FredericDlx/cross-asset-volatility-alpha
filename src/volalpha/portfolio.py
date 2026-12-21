"""Volatility-driven portfolio construction strategies (equities & crypto)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from volalpha.universes import MarketSpec


def estimate_lw_correlation(hist_returns: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf shrunk correlation matrix estimated on standardized past returns."""
    n = hist_returns.shape[1]
    if hist_returns.shape[0] < 30:
        return np.eye(n, dtype=np.float64)
    std_h = np.std(hist_returns, axis=0, ddof=1)
    std_h = np.where(std_h > 1e-8, std_h, 1.0)
    z = (hist_returns - np.mean(hist_returns, axis=0)) / std_h
    cov = LedoitWolf().fit(z).covariance_
    diag = np.sqrt(np.clip(np.diag(cov), 1e-8, None))
    corr = np.clip(cov / np.outer(diag, diag), -0.99, 0.99)
    np.fill_diagonal(corr, 1.0)
    return corr


def solve_min_variance(sigma: np.ndarray, max_weight: float = 0.10) -> np.ndarray:
    """Long-only Minimum-Variance optimizer with (%)^2 scaling for tight SLSQP convergence."""
    n = sigma.shape[0]
    S = 0.5 * (sigma + sigma.T) * 1e4 + 1e-6 * np.eye(n)
    w0 = np.full(n, 1.0 / n, dtype=np.float64)
    res = minimize(
        lambda w: float(w @ S @ w),
        w0,
        jac=lambda w: 2.0 * (S @ w),
        method="SLSQP",
        bounds=[(0.0, max_weight)] * n,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not res.success or not np.all(np.isfinite(res.x)):
        return w0
    w = np.clip(res.x, 0.0, max_weight)
    return w / w.sum()


def estimate_portfolio_vol(weights: np.ndarray, pred_vol: np.ndarray, hist_returns: np.ndarray) -> float:
    """Forecasted daily portfolio volatility via Sigma_pred = D_pred @ R_LW @ D_pred."""
    corr = estimate_lw_correlation(hist_returns)
    sigma = np.outer(pred_vol, pred_vol) * corr
    return float(np.sqrt(max(float(weights @ sigma @ weights), 1e-12)))


def apply_trade_buffer(weights_df: pd.DataFrame, min_delta: float = 0.025) -> pd.DataFrame:
    """Suppress tiny weight adjustments (< min_delta) while still honoring full exits (target == 0)."""
    out = weights_df.copy()
    prev = np.zeros(weights_df.shape[1], dtype=np.float64)
    has_prev = False
    for i in range(len(out)):
        row = out.iloc[i].to_numpy(dtype=np.float64)
        if np.all(np.isnan(row)):
            continue
        if has_prev:
            diff = np.abs(row - prev)
            keep = (diff < min_delta) & (row > 0.0)
            row = np.where(keep, prev, row)
            if row.sum() > 1.0:
                row = row / row.sum()
        out.iloc[i] = row
        prev = row.copy()
        has_prev = True
    return out


def build_equity_strategies(
    spec: MarketSpec,
    prices_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    pred_vol_df: pd.DataFrame,
    rebal_freq: int | None = None,
) -> dict[str, pd.DataFrame]:
    """Build strictly causal target weight matrices for equity markets (CAC 40, DAX 40, Dow 30, FTSE 100)."""
    rebal = spec.default_rebal_freq if rebal_freq is None else rebal_freq
    tickers = list(pred_vol_df.columns)
    n = len(tickers)
    dates = pred_vol_df.index

    daily_prices = prices_df[tickers].reindex(vol_df.index).ffill()
    daily_rets = daily_prices.pct_change().fillna(0.0)
    mom_60_5 = daily_prices.shift(5) / daily_prices.shift(65) - 1.0
    ret_5d = daily_prices / daily_prices.shift(5) - 1.0
    vol_20d_mean = vol_df[tickers].rolling(20).mean()

    top_lv = max(10, min(20, int(round(n * 0.30)) if n <= 40 else n // 5))
    exit_lv = min(n - 1, int(round(top_lv * 1.33)))
    ls_k = max(8, min(20, n // 4 if n <= 40 else n // 5))
    mom_k = max(12, min(25, int(round(n * 0.375)) if n <= 40 else n // 4))
    mr_k = max(8, min(16, n // 4 if n <= 40 else n // 6))

    strategies: dict[str, list[np.ndarray]] = {
        "Benchmark EW": [],
        "Inverse-Vol": [],
        "Min-Variance Dynamic": [],
        "Min-Variance (Hist 60d LW)": [],
        "Vol-Managed InvVol": [],
        "Low-Vol Long-Only": [],
        "Low-Vol vs High-Vol (L/S)": [],
        "Momentum 60d (EW)": [],
        "Momentum 60d x Inv-Vol": [],
        "Mean-Rev 5d (Raw)": [],
        "Mean-Rev 5d (Vol-Filtered)": [],
    }
    if spec.key == "dow30":
        strategies["Benchmark Price-Weighted"] = []

    prev_lv_mask = np.zeros(n, dtype=bool)
    target_daily_vol = 0.12 / np.sqrt(spec.trading_days_per_year)
    mom_target_daily = 0.15 / np.sqrt(spec.trading_days_per_year)

    for step, dt in enumerate(dates):
        pos = vol_df.index.get_loc(dt)
        pred_v = pred_vol_df.loc[dt].to_numpy(dtype=np.float64)
        inv_v = 1.0 / np.clip(pred_v, 1e-6, None)
        hist_ret = daily_rets.iloc[max(0, pos - 60) : pos + 1].to_numpy(dtype=np.float64)

        is_bench = (step == 0) or (step % 20 == 0)
        is_rebal = (step == 0) or (step % rebal == 0)

        strategies["Benchmark EW"].append(np.full(n, 1.0 / n) if is_bench else np.full(n, np.nan))
        if "Benchmark Price-Weighted" in strategies:
            if is_bench:
                pv = daily_prices.loc[dt].to_numpy(dtype=np.float64)
                strategies["Benchmark Price-Weighted"].append(pv / pv.sum())
            else:
                strategies["Benchmark Price-Weighted"].append(np.full(n, np.nan))

        if not is_rebal:
            for name in strategies:
                if not name.startswith("Benchmark"):
                    strategies[name].append(np.full(n, np.nan))
            continue

        w_inv = inv_v / inv_v.sum()
        strategies["Inverse-Vol"].append(w_inv)

        corr = estimate_lw_correlation(hist_ret)
        strategies["Min-Variance Dynamic"].append(
            solve_min_variance(np.outer(pred_v, pred_v) * corr, max_weight=spec.max_mv_weight)
        )
        sig_hist = LedoitWolf().fit(hist_ret).covariance_ if hist_ret.shape[0] >= 30 else np.eye(n) * 1e-4
        strategies["Min-Variance (Hist 60d LW)"].append(
            solve_min_variance(sig_hist, max_weight=spec.max_mv_weight)
        )

        pvol = estimate_portfolio_vol(w_inv, pred_v, hist_ret)
        scale = float(np.clip(target_daily_vol / max(pvol, 1e-6), 0.25, 1.0))
        strategies["Vol-Managed InvVol"].append(w_inv * scale)

        order = np.argsort(pred_v)
        ranks = np.empty(n, dtype=int)
        ranks[order] = np.arange(n)
        if not prev_lv_mask.any():
            selected = ranks < top_lv
        else:
            keep = prev_lv_mask & (ranks < exit_lv)
            needed = max(0, top_lv - int(keep.sum()))
            candidates = [idx for idx in order if not keep[idx]][:needed]
            selected = keep.copy()
            selected[candidates] = True
        prev_lv_mask = selected
        w_lv = np.where(selected, inv_v, 0.0)
        strategies["Low-Vol Long-Only"].append(w_lv / w_lv.sum())

        w_ls = np.zeros(n)
        lo, hi = order[:ls_k], order[-ls_k:]
        w_ls[lo] = 0.5 * (inv_v[lo] / inv_v[lo].sum())
        w_ls[hi] = -0.5 * (inv_v[hi] / inv_v[hi].sum())
        strategies["Low-Vol vs High-Vol (L/S)"].append(w_ls)

        mom_vec = mom_60_5.loc[dt].to_numpy(dtype=np.float64)
        if np.all(np.isfinite(mom_vec)):
            pos_mom = [i for i in np.argsort(mom_vec)[-mom_k:] if mom_vec[i] > 0.0]
            if len(pos_mom) >= max(4, mom_k // 3):
                w_m_ew = np.zeros(n)
                w_m_ew[pos_mom] = 1.0 / len(pos_mom)
                w_m_iv = np.zeros(n)
                w_m_iv[pos_mom] = inv_v[pos_mom] / inv_v[pos_mom].sum()
                m_pvol = estimate_portfolio_vol(w_m_iv, pred_v, hist_ret)
                w_m_iv *= float(np.clip(mom_target_daily / max(m_pvol, 1e-6), 0.35, 1.0))
            else:
                w_m_ew = np.full(n, 0.5 / n)
                w_m_iv = w_inv * 0.5
        else:
            w_m_ew = np.full(n, 1.0 / n)
            w_m_iv = w_inv
        strategies["Momentum 60d (EW)"].append(w_m_ew)
        strategies["Momentum 60d x Inv-Vol"].append(w_m_iv)

        r5 = ret_5d.loc[dt].to_numpy(dtype=np.float64)
        v20 = vol_20d_mean.loc[dt].to_numpy(dtype=np.float64)
        vol_ratio = pred_v / np.clip(v20, 1e-6, None)

        w_mr_raw = np.zeros(n)
        w_mr_raw[np.argsort(r5)[:mr_k]] = 1.0 / mr_k

        calm_idx = np.where((vol_ratio < 1.15) & (ranks < int(0.8 * n)) & (r5 < 0.0))[0]
        if len(calm_idx) >= max(4, mr_k // 2):
            chosen = calm_idx[np.argsort(r5[calm_idx])[:mr_k]]
            w_mr_filt = np.zeros(n)
            w_mr_filt[chosen] = inv_v[chosen] / inv_v[chosen].sum()
        else:
            w_mr_filt = w_inv * 0.5
        strategies["Mean-Rev 5d (Raw)"].append(w_mr_raw)
        strategies["Mean-Rev 5d (Vol-Filtered)"].append(w_mr_filt)

    return {name: pd.DataFrame(rows, index=dates, columns=tickers) for name, rows in strategies.items()}


def build_crypto_strategies(
    spec: MarketSpec,
    prices_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    pred_vol_df: pd.DataFrame,
    rebal_freq: int | None = None,
    trade_buffer: float = 0.025,
) -> dict[str, pd.DataFrame]:
    """Build strictly causal target weight matrices for the Top-15 Crypto universe."""
    rebal = spec.default_rebal_freq if rebal_freq is None else rebal_freq
    coins = list(pred_vol_df.columns)
    n = len(coins)
    dates = pred_vol_df.index
    btc_idx = coins.index("BTC")

    daily_prices = prices_df[coins].reindex(vol_df.index).ffill()
    daily_rets = daily_prices.pct_change().fillna(0.0)
    sma_30 = daily_prices.rolling(30).mean()
    ret_30 = daily_prices / daily_prices.shift(30) - 1.0
    mom_30_3 = daily_prices.shift(3) / daily_prices.shift(33) - 1.0

    btc_target_daily = 0.40 / np.sqrt(spec.trading_days_per_year)
    port_target_daily = 0.35 / np.sqrt(spec.trading_days_per_year)

    strategies: dict[str, list[np.ndarray]] = {
        "Benchmark BTC Buy&Hold": [],
        "Benchmark EW": [],
        "Inverse-Vol": [],
        "Min-Variance Dynamic": [],
        "Vol-Managed BTC": [],
        "Vol-Managed InvVol": [],
        "Low-Vol Long-Only": [],
        "Trend 30d (EW)": [],
        "Trend 30d x Inv-Vol + VT": [],
        "Momentum L/S (Vol-Scaled)": [],
    }

    for step, dt in enumerate(dates):
        pos = vol_df.index.get_loc(dt)
        pred_v = pred_vol_df.loc[dt].to_numpy(dtype=np.float64)
        inv_v = 1.0 / np.clip(pred_v, 1e-6, None)
        hist_ret = daily_rets.iloc[max(0, pos - 60) : pos + 1].to_numpy(dtype=np.float64)

        if step == 0:
            w_btc = np.zeros(n)
            w_btc[btc_idx] = 1.0
            strategies["Benchmark BTC Buy&Hold"].append(w_btc)
        else:
            strategies["Benchmark BTC Buy&Hold"].append(np.full(n, np.nan))

        strategies["Benchmark EW"].append(
            np.full(n, 1.0 / n) if (step == 0 or step % 30 == 0) else np.full(n, np.nan)
        )

        if step != 0 and step % rebal != 0:
            for name in strategies:
                if not name.startswith("Benchmark"):
                    strategies[name].append(np.full(n, np.nan))
            continue

        w_inv = inv_v / inv_v.sum()
        strategies["Inverse-Vol"].append(w_inv)

        corr = estimate_lw_correlation(hist_ret)
        strategies["Min-Variance Dynamic"].append(
            solve_min_variance(np.outer(pred_v, pred_v) * corr, max_weight=spec.max_mv_weight)
        )

        w_vm_btc = np.zeros(n)
        w_vm_btc[btc_idx] = float(np.clip(btc_target_daily / max(pred_v[btc_idx], 1e-6), 0.15, 1.0))
        strategies["Vol-Managed BTC"].append(w_vm_btc)

        pvol = estimate_portfolio_vol(w_inv, pred_v, hist_ret)
        strategies["Vol-Managed InvVol"].append(w_inv * float(np.clip(port_target_daily / max(pvol, 1e-6), 0.15, 1.0)))

        low5 = np.argsort(pred_v)[:5]
        w_lv = np.zeros(n)
        w_lv[low5] = inv_v[low5] / inv_v[low5].sum()
        strategies["Low-Vol Long-Only"].append(w_lv)

        p_now = daily_prices.loc[dt].to_numpy(dtype=np.float64)
        s_now = sma_30.loc[dt].to_numpy(dtype=np.float64)
        r30 = ret_30.loc[dt].to_numpy(dtype=np.float64)
        uptrend = np.isfinite(s_now) & (p_now > s_now) & (r30 > 0.0)
        n_up = int(uptrend.sum())

        w_tr_ew = np.zeros(n)
        w_tr_iv = np.zeros(n)
        if n_up > 0:
            breadth_cap = min(1.0, n_up / 5.0)
            w_tr_ew[uptrend] = breadth_cap / n_up
            raw_iv = np.where(uptrend, inv_v, 0.0)
            raw_iv = (raw_iv / raw_iv.sum()) * breadth_cap
            tr_pvol = estimate_portfolio_vol(raw_iv, pred_v, hist_ret)
            w_tr_iv = raw_iv * float(np.clip(port_target_daily / max(tr_pvol, 1e-6), 0.20, 1.0))
        strategies["Trend 30d (EW)"].append(w_tr_ew)
        strategies["Trend 30d x Inv-Vol + VT"].append(w_tr_iv)

        m30 = mom_30_3.loc[dt].to_numpy(dtype=np.float64)
        w_ls = np.zeros(n)
        if np.all(np.isfinite(m30)):
            ord_m = np.argsort(m30)
            shorts, longs = ord_m[:5], ord_m[-5:]
            w_ls[longs] = 0.5 * (inv_v[longs] / inv_v[longs].sum())
            w_ls[shorts] = -0.5 * (inv_v[shorts] / inv_v[shorts].sum())
        strategies["Momentum L/S (Vol-Scaled)"].append(w_ls)

    result = {name: pd.DataFrame(rows, index=dates, columns=coins) for name, rows in strategies.items()}
    if trade_buffer > 0.0:
        result["Trend 30d x Inv-Vol + VT"] = apply_trade_buffer(result["Trend 30d x Inv-Vol + VT"], trade_buffer)
    return result
