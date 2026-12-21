"""Market universe definitions, tax rules, and realistic fee regimes for all 5 markets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FeeRegime:
    """Transaction cost and carry model for backtesting."""

    name: str
    broker_bps: float = 0.0        # Per-side brokerage + slippage (bps)
    buy_tax_bps: float = 0.0       # Purchase-only transaction tax (French TTF 40 bps / UK SDRT 50 bps)
    funding_ann_pct: float = 0.0   # Annualized perpetual funding rate on net exposure (0 for spot/equities)


@dataclass(frozen=True)
class MarketSpec:
    """Configuration for a tradeable market universe."""

    key: str
    display_name: str
    asset_class: str               # "equity" or "crypto"
    timezone: str
    trading_days_per_year: int
    intraday_hours: float
    has_overnight_gap: bool
    cache_dir: Path
    cache_prefix: str
    default_rebal_freq: int
    default_horizon: int
    max_mv_weight: float
    tax_exempt_tickers: frozenset[str]
    fee_regimes: tuple[FeeRegime, ...]
    wiki_url: str | None = None
    constituents_cache: Path | None = None
    min_bars_per_day: int = 4
    min_train_days: int = 220


# CAC 40 (40 constituents, updated 2026)
CAC40_COMPANIES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("AC.PA", "Accor", ()),
    ("AI.PA", "Air Liquide", ()),
    ("AIR.PA", "Airbus", ()),
    ("MT.AS", "ArcelorMittal", ("MT.PA",)),
    ("CS.PA", "AXA", ()),
    ("BNP.PA", "BNP Paribas", ()),
    ("EN.PA", "Bouygues", ()),
    ("BVI.PA", "Bureau Veritas", ()),
    ("CAP.PA", "Capgemini", ()),
    ("CA.PA", "Carrefour", ()),
    ("ACA.PA", "Crédit Agricole", ()),
    ("BN.PA", "Danone", ()),
    ("DSY.PA", "Dassault Systèmes", ()),
    ("FGR.PA", "Eiffage", ()),
    ("ENGI.PA", "Engie", ()),
    ("EL.PA", "EssilorLuxottica", ()),
    ("ERF.PA", "Eurofins Scientific", ()),
    ("ENX.PA", "Euronext", ()),
    ("RMS.PA", "Hermès International", ()),
    ("KER.PA", "Kering", ()),
    ("OR.PA", "L'Oréal", ()),
    ("LR.PA", "Legrand", ()),
    ("MC.PA", "LVMH", ()),
    ("ML.PA", "Michelin", ()),
    ("ORA.PA", "Orange", ()),
    ("RI.PA", "Pernod Ricard", ()),
    ("PUB.PA", "Publicis Groupe", ()),
    ("RNO.PA", "Renault", ()),
    ("SAF.PA", "Safran", ()),
    ("SGO.PA", "Saint-Gobain", ()),
    ("SAN.PA", "Sanofi", ()),
    ("SU.PA", "Schneider Electric", ()),
    ("GLE.PA", "Société Générale", ()),
    ("STLAP.PA", "Stellantis", ("STLAM.MI",)),
    ("STMPA.PA", "STMicroelectronics", ("STM.MI",)),
    ("HO.PA", "Thales", ()),
    ("TTE.PA", "TotalEnergies", ()),
    ("URW.PA", "Unibail-Rodamco-Westfield", ("URW.AS",)),
    ("VIE.PA", "Veolia Environnement", ()),
    ("DG.PA", "Vinci", ()),
)

# Non-French HQ CAC 40 companies exempt from the 0.40% French Financial Transaction Tax (TTF)
CAC40_TTF_EXEMPT: frozenset[str] = frozenset(
    {"AIR.PA", "MT.AS", "ENX.PA", "ERF.PA", "STLAP.PA", "STMPA.PA"}
)

# Dow Jones Industrial Average (30 constituents, updated 2026 incl. GOOGL replacing VZ)
DOW30_COMPANIES: tuple[tuple[str, str], ...] = (
    ("MMM", "3M"),
    ("GOOGL", "Alphabet"),
    ("AMZN", "Amazon"),
    ("AXP", "American Express"),
    ("AMGN", "Amgen"),
    ("AAPL", "Apple"),
    ("BA", "Boeing"),
    ("CAT", "Caterpillar"),
    ("CVX", "Chevron"),
    ("CSCO", "Cisco Systems"),
    ("KO", "Coca-Cola"),
    ("DIS", "Walt Disney"),
    ("GS", "Goldman Sachs"),
    ("HD", "Home Depot"),
    ("HON", "Honeywell"),
    ("IBM", "IBM"),
    ("JNJ", "Johnson & Johnson"),
    ("JPM", "JPMorgan Chase"),
    ("MCD", "McDonald's"),
    ("MRK", "Merck & Co."),
    ("MSFT", "Microsoft"),
    ("NKE", "Nike"),
    ("NVDA", "Nvidia"),
    ("PG", "Procter & Gamble"),
    ("CRM", "Salesforce"),
    ("SHW", "Sherwin-Williams"),
    ("TRV", "Travelers"),
    ("UNH", "UnitedHealth"),
    ("V", "Visa"),
    ("WMT", "Walmart"),
)

# Non-UK incorporated FTSE 100 constituents exempt from 0.50% UK Stamp Duty Reserve Tax (SDRT)
FTSE100_SDRT_EXEMPT: frozenset[str] = frozenset(
    {"GLEN.L", "EXPN.L", "WPP.L", "CCH.L", "DCC.L", "IAG.L", "PSH.L"}
)

# Top-15 liquid cryptocurrencies (excluding stablecoins & wrapped assets)
CRYPTO_UNIVERSE: tuple[tuple[str, str, str, str], ...] = (
    ("BTC", "BTCUSDT", "BTC-USD", "Bitcoin"),
    ("ETH", "ETHUSDT", "ETH-USD", "Ethereum"),
    ("BNB", "BNBUSDT", "BNB-USD", "BNB"),
    ("SOL", "SOLUSDT", "SOL-USD", "Solana"),
    ("XRP", "XRPUSDT", "XRP-USD", "XRP"),
    ("ADA", "ADAUSDT", "ADA-USD", "Cardano"),
    ("DOGE", "DOGEUSDT", "DOGE-USD", "Dogecoin"),
    ("AVAX", "AVAXUSDT", "AVAX-USD", "Avalanche"),
    ("LINK", "LINKUSDT", "LINK-USD", "Chainlink"),
    ("DOT", "DOTUSDT", "DOT-USD", "Polkadot"),
    ("TRX", "TRXUSDT", "TRX-USD", "TRON"),
    ("LTC", "LTCUSDT", "LTC-USD", "Litecoin"),
    ("BCH", "BCHUSDT", "BCH-USD", "Bitcoin Cash"),
    ("UNI", "UNIUSDT", "UNI7083-USD", "Uniswap"),
    ("AAVE", "AAVEUSDT", "AAVE-USD", "Aave"),
)

MARKETS: dict[str, MarketSpec] = {
    "cac40": MarketSpec(
        key="cac40",
        display_name="CAC 40",
        asset_class="equity",
        timezone="Europe/Paris",
        trading_days_per_year=252,
        intraday_hours=8.5,
        has_overnight_gap=True,
        cache_dir=Path("data/ohlc"),
        cache_prefix="cac40_hourly",
        default_rebal_freq=20,
        default_horizon=5,
        max_mv_weight=0.10,
        tax_exempt_tickers=CAC40_TTF_EXEMPT,
        fee_regimes=(
            FeeRegime("Gross (0 bps)", broker_bps=0.0),
            FeeRegime("Instit / Swap (5 bps)", broker_bps=5.0),
            FeeRegime("Cash FR (5 bps + TTF 0.40%)", broker_bps=5.0, buy_tax_bps=40.0),
        ),
    ),
    "dax40": MarketSpec(
        key="dax40",
        display_name="DAX 40",
        asset_class="equity",
        timezone="Europe/Berlin",
        trading_days_per_year=252,
        intraday_hours=8.5,
        has_overnight_gap=True,
        cache_dir=Path("data/dax40_ohlc"),
        cache_prefix="dax40_hourly",
        default_rebal_freq=20,
        default_horizon=5,
        max_mv_weight=0.10,
        tax_exempt_tickers=frozenset(),
        wiki_url="https://en.wikipedia.org/wiki/DAX",
        constituents_cache=Path("data/dax40_constituents.csv"),
        fee_regimes=(
            FeeRegime("Gross (0 bps)", broker_bps=0.0),
            FeeRegime("Xetra Instit (2 bps)", broker_bps=2.0),
            FeeRegime("Retail DE (5 bps)", broker_bps=5.0),
        ),
    ),
    "dow30": MarketSpec(
        key="dow30",
        display_name="Dow Jones 30",
        asset_class="equity",
        timezone="America/New_York",
        trading_days_per_year=252,
        intraday_hours=6.5,
        has_overnight_gap=True,
        cache_dir=Path("data/dow30_ohlc"),
        cache_prefix="dow30_hourly",
        default_rebal_freq=20,
        default_horizon=5,
        max_mv_weight=0.12,
        tax_exempt_tickers=frozenset(),
        fee_regimes=(
            FeeRegime("Gross (0 bps)", broker_bps=0.0),
            FeeRegime("US Instit / IBKR (2 bps)", broker_bps=2.0),
            FeeRegime("US Retail (5 bps)", broker_bps=5.0),
        ),
    ),
    "ftse100": MarketSpec(
        key="ftse100",
        display_name="FTSE 100",
        asset_class="equity",
        timezone="Europe/London",
        trading_days_per_year=252,
        intraday_hours=8.5,
        has_overnight_gap=True,
        cache_dir=Path("data/ftse100_ohlc"),
        cache_prefix="ftse100_hourly",
        default_rebal_freq=20,
        default_horizon=5,
        max_mv_weight=0.06,
        tax_exempt_tickers=FTSE100_SDRT_EXEMPT,
        wiki_url="https://en.wikipedia.org/wiki/FTSE_100_Index",
        constituents_cache=Path("data/ftse100_constituents.csv"),
        fee_regimes=(
            FeeRegime("Gross (0 bps)", broker_bps=0.0),
            FeeRegime("UK CFD / Swap (3 bps)", broker_bps=3.0),
            FeeRegime("UK Cash (5 bps + SDRT 0.50%)", broker_bps=5.0, buy_tax_bps=50.0),
        ),
    ),
    "crypto": MarketSpec(
        key="crypto",
        display_name="Crypto Top-15",
        asset_class="crypto",
        timezone="UTC",
        trading_days_per_year=365,
        intraday_hours=24.0,
        has_overnight_gap=False,
        cache_dir=Path("data/crypto_ohlc"),
        cache_prefix="crypto_hourly",
        default_rebal_freq=7,
        default_horizon=5,
        max_mv_weight=0.20,
        tax_exempt_tickers=frozenset(),
        min_bars_per_day=20,
        min_train_days=240,
        fee_regimes=(
            FeeRegime("Gross (0 bps)", broker_bps=0.0),
            FeeRegime("Spot Maker (3 bps)", broker_bps=3.0),
            FeeRegime("Spot Taker (10 bps)", broker_bps=10.0),
            FeeRegime("Kraken Tier 3 Maker (22 bps)", broker_bps=22.0),
            FeeRegime("Perp (5 bps + 10%/yr Funding)", broker_bps=5.0, funding_ann_pct=10.0),
        ),
    ),
}
