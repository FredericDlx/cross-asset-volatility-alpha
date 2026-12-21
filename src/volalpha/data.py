"""Unified intraday hourly OHLC data loaders and market-microstructure sanitizers."""

from __future__ import annotations

import io
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from volalpha.universes import (
    CAC40_COMPANIES,
    CRYPTO_UNIVERSE,
    DOW30_COMPANIES,
    MARKETS,
    MarketSpec,
)

logger = logging.getLogger(__name__)

OHLC_FIELDS: tuple[str, ...] = ("Open", "High", "Low", "Close")
BINANCE_KLINES_URL = "https://data-api.binance.vision/api/v3/klines"


def sanitize_lse_gbx_gbp(df: pd.DataFrame, ticker: str = "") -> tuple[pd.DataFrame, int]:
    """Sanitize LSE `.L` Yahoo Finance hourly bars against GBX/GBP 100x glitches.

    Handles both isolated bad ticks (>5x deviation from rolling median or bar span >2.5x)
    and persistent 100x / 0.01x currency-unit shifts (GBX <-> GBP).
    """
    if df.empty:
        return df, 0

    out = df.copy()
    out = out[(out["Open"] > 0) & (out["High"] > 0) & (out["Low"] > 0) & (out["Close"] > 0)]
    out = out[out["High"] >= out["Low"]]
    if len(out) < 20:
        return out, 0

    med_close = out["Close"].rolling(25, center=True, min_periods=5).median()
    bad_mask = (
        (out["Close"] / med_close > 5.0)
        | (out["Close"] / med_close < 0.2)
        | (out["High"] / med_close > 5.0)
        | (out["Low"] / med_close < 0.2)
        | (out["High"] / out["Low"] > 2.5)
    )
    n_bad = int(bad_mask.sum())
    if n_bad > 0:
        logger.info("Removed %d outlier bar(s) on %s.", n_bad, ticker)
        out = out.loc[~bad_mask].copy()

    log_jump = np.log(out["Close"] / out["Close"].shift(1)).abs()
    for jump_ts in log_jump[log_jump > 3.5].index:
        pos = out.index.get_loc(jump_ts)
        if isinstance(pos, int) and pos > 0:
            factor = out["Close"].iloc[pos] / out["Close"].iloc[pos - 1]
            scale = 100.0 if factor > 30.0 else (0.01 if factor < 0.03 else 1.0)
            if scale != 1.0:
                logger.warning("Normalized persistent %.2fx scale shift on %s at %s.", scale, ticker, jump_ts)
                out.iloc[pos:] = out.iloc[pos:] / scale

    return out, n_bad


def _normalize_frame(df: pd.DataFrame, tz: str) -> pd.DataFrame:
    out = df.dropna(how="all").copy()
    if out.empty:
        return out
    out.index = pd.to_datetime(out.index, utc=True).tz_convert(tz)
    return out[~out.index.duplicated(keep="last")].sort_index()


def _extract_ohlc(raw: pd.DataFrame, ticker: str, tz: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=list(OHLC_FIELDS), dtype=float)
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        lvl1 = raw.columns.get_level_values(1)
        if ticker in lvl0 and all(f in raw[ticker].columns for f in OHLC_FIELDS):
            return _normalize_frame(raw[ticker][list(OHLC_FIELDS)].astype(float), tz)
        if all(f in lvl0 for f in OHLC_FIELDS) and ticker in lvl1:
            return _normalize_frame(pd.DataFrame({f: raw[f][ticker].astype(float) for f in OHLC_FIELDS}), tz)
    if all(f in raw.columns for f in OHLC_FIELDS):
        return _normalize_frame(raw[list(OHLC_FIELDS)].astype(float), tz)
    return pd.DataFrame(columns=list(OHLC_FIELDS), dtype=float)


def _fetch_wiki_constituents(spec: MarketSpec, use_cache: bool = True) -> dict[str, str]:
    """Fetch live index constituents (DAX 40 or FTSE 100) from Wikipedia with local CSV cache."""
    assert spec.wiki_url is not None and spec.constituents_cache is not None
    if use_cache and spec.constituents_cache.exists():
        df = pd.read_csv(spec.constituents_cache)
        if {"ticker", "company"}.issubset(df.columns) and len(df) >= 35:
            return dict(zip(df["ticker"], df["company"]))

    headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) CrossAssetVolAlpha/1.0"}
    resp = requests.get(spec.wiki_url, headers=headers, timeout=20)
    resp.raise_for_status()
    tables = pd.read_html(io.StringIO(resp.text))

    min_rows = 90 if spec.key == "ftse100" else 38
    target = None
    for tbl in tables:
        cols = [str(c).lower() for c in tbl.columns]
        if any("ticker" in c or "symbol" in c or "epic" in c for c in cols) and len(tbl) >= min_rows:
            target = tbl
            break
    if target is None:
        raise RuntimeError(f"Could not parse constituents table from {spec.wiki_url}")

    col_map = {str(c).lower(): c for c in target.columns}
    t_col = next(c for k, c in col_map.items() if "ticker" in k or "symbol" in k or "epic" in k)
    n_col = next(c for k, c in col_map.items() if "company" in k or "name" in k)

    def normalize_ticker(raw_t: str) -> str:
        t = re.sub(r"\[.*?\]", "", str(raw_t)).strip().upper().split()[0]
        if spec.key == "ftse100":
            if t.endswith(".L"):
                return t
            if t.endswith("."):
                t = t[:-1]
            return f"{t.replace('.', '-')}.L"
        if t.endswith(".DE"):
            return t
        return f"{t.split('.')[0]}.DE"

    out = pd.DataFrame(
        {
            "ticker": target[t_col].map(normalize_ticker),
            "company": target[n_col].astype(str).map(lambda s: re.sub(r"\[.*?\]", "", s).strip()),
        }
    ).drop_duplicates(subset=["ticker"])
    spec.constituents_cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(spec.constituents_cache, index=False)
    return dict(zip(out["ticker"], out["company"]))


def get_constituent_names(market_key: str, use_cache: bool = True) -> dict[str, str]:
    """Return {ticker: company_name} mapping for a market."""
    if market_key == "cac40":
        return {t: name for t, name, _ in CAC40_COMPANIES}
    if market_key == "dow30":
        return dict(DOW30_COMPANIES)
    if market_key == "crypto":
        return {s: name for s, _, _, name in CRYPTO_UNIVERSE}
    spec = MARKETS[market_key]
    return _fetch_wiki_constituents(spec, use_cache=use_cache)


def _load_cached_ohlc(spec: MarketSpec) -> dict[str, pd.DataFrame] | None:
    files = {f: spec.cache_dir / f"{spec.cache_prefix}_{f.lower()}.csv" for f in OHLC_FIELDS}
    if not all(p.exists() for p in files.values()):
        return None
    loaded: dict[str, pd.DataFrame] = {}
    for f, p in files.items():
        df = pd.read_csv(p, index_col=0)
        df.index = pd.to_datetime(df.index, utc=True).tz_convert(spec.timezone)
        if df.empty:
            return None
        loaded[f] = df
    logger.info("Loaded cached hourly OHLC for %s (%d bars × %d assets).", spec.display_name, len(loaded["Close"]), loaded["Close"].shape[1])
    return loaded


def _save_cached_ohlc(spec: MarketSpec, ohlc: dict[str, pd.DataFrame]) -> None:
    spec.cache_dir.mkdir(parents=True, exist_ok=True)
    for f, df in ohlc.items():
        df.to_csv(spec.cache_dir / f"{spec.cache_prefix}_{f.lower()}.csv")


def _fetch_binance_hourly(symbol: str, days: int, sess: requests.Session) -> pd.DataFrame:
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)
    rows: list[list[object]] = []
    cur = start_ms
    while cur < end_ms:
        resp = sess.get(
            BINANCE_KLINES_URL,
            params={"symbol": symbol, "interval": "1h", "startTime": cur, "endTime": end_ms, "limit": 1000},
            timeout=15,
        )
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        last_ms = int(batch[-1][0])
        if last_ms <= cur or len(batch) < 1000:
            break
        cur = last_ms + 3_600_000
        time.sleep(0.05)

    df = pd.DataFrame(
        {
            "Open": [float(r[1]) for r in rows],
            "High": [float(r[2]) for r in rows],
            "Low": [float(r[3]) for r in rows],
            "Close": [float(r[4]) for r in rows],
        },
        index=pd.to_datetime([int(r[0]) for r in rows], unit="ms", utc=True),
    )
    return df[~df.index.duplicated(keep="last")].sort_index()


def load_hourly_ohlc(
    market_key: str,
    period: str = "720d",
    crypto_days: int = 1095,
    use_cache: bool = True,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Load or download hourly OHLC data for any of the 5 supported markets."""
    if market_key not in MARKETS:
        raise ValueError(f"Unknown market '{market_key}'. Choose from {list(MARKETS)}.")
    spec = MARKETS[market_key]
    names = get_constituent_names(market_key, use_cache=use_cache)

    if use_cache:
        cached = _load_cached_ohlc(spec)
        if cached is not None:
            return cached, names

    if spec.key == "crypto":
        sess = requests.Session()
        per_field: dict[str, dict[str, pd.Series]] = {f: {} for f in OHLC_FIELDS}
        for short_sym, binance_pair, _, _ in CRYPTO_UNIVERSE:
            df_sym = _fetch_binance_hourly(binance_pair, days=crypto_days, sess=sess)
            for f in OHLC_FIELDS:
                per_field[f][short_sym] = df_sym[f]
        ohlc = {f: pd.DataFrame(per_field[f]).sort_index() for f in OHLC_FIELDS}
        _save_cached_ohlc(spec, ohlc)
        return ohlc, names

    tickers = list(names.keys())
    fallbacks = {t: fb for t, _, fb in CAC40_COMPANIES} if spec.key == "cac40" else {}
    raw = yf.download(
        tickers=tickers,
        period=period,
        interval="1h",
        auto_adjust=True,
        prepost=False,
        group_by="ticker",
        threads=True,
        progress=False,
    )

    per_field = {f: {} for f in OHLC_FIELDS}
    for ticker in tickers:
        sub = _extract_ohlc(raw, ticker, spec.timezone)
        if len(sub) < 500:
            for cand in (ticker, *fallbacks.get(ticker, ())):
                single = yf.download(cand, period=period, interval="1h", auto_adjust=True, prepost=False, progress=False)
                retry = _extract_ohlc(single, cand, spec.timezone)
                if len(retry) >= 500:
                    sub = retry
                    break
        if spec.key == "ftse100":
            sub, _ = sanitize_lse_gbx_gbp(sub, ticker=ticker)
            if len(sub) < 4000:
                continue
        if len(sub) < 500:
            continue
        for f in OHLC_FIELDS:
            per_field[f][ticker] = sub[f]

    ohlc = {f: pd.DataFrame(per_field[f]).sort_index() for f in OHLC_FIELDS}
    _save_cached_ohlc(spec, ohlc)
    return ohlc, names


def compute_daily_closes(close_hourly: pd.DataFrame) -> pd.DataFrame:
    """Extract end-of-session daily closing prices from hourly bars."""
    daily_cols = {}
    for col in close_hourly.columns:
        s = close_hourly[col].dropna()
        dates = s.index.normalize().tz_localize(None)
        daily_cols[col] = s.groupby(dates).last()
    df = pd.DataFrame(daily_cols).sort_index()
    df.index.name = "date"
    valid_mask = df.notna().sum(axis=1) >= int(0.8 * df.shape[1])
    return df.loc[valid_mask].ffill().bfill()
