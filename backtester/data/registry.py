"""Provider registry and curated multi-asset catalog."""

from __future__ import annotations

from dataclasses import dataclass

from backtester.data.base import DataProvider
from backtester.data.ccxt_provider import CCXTProvider
from backtester.data.csv_provider import CSVProvider
from backtester.data.nse_provider import NSEProvider
from backtester.data.yfinance_provider import YFinanceProvider
from backtester.models import AssetClass


@dataclass(frozen=True)
class AssetPreset:
    label: str
    symbol: str
    provider: str
    asset_class: AssetClass


POPULAR_ASSETS: list[AssetPreset] = [
    AssetPreset("Gold Futures (GC=F)", "GC=F", "yfinance", AssetClass.COMMODITY),
    AssetPreset("Silver Futures (SI=F)", "SI=F", "yfinance", AssetClass.COMMODITY),
    AssetPreset("Gold ETF (GLD)", "GLD", "yfinance", AssetClass.COMMODITY),
    AssetPreset("Silver ETF (SLV)", "SLV", "yfinance", AssetClass.COMMODITY),
    AssetPreset("Bitcoin (BTC/USDT)", "BTC/USDT", "ccxt", AssetClass.CRYPTO),
    AssetPreset("Ethereum (ETH/USDT)", "ETH/USDT", "ccxt", AssetClass.CRYPTO),
    AssetPreset("Solana (SOL/USDT)", "SOL/USDT", "ccxt", AssetClass.CRYPTO),
    AssetPreset("Apple (AAPL)", "AAPL", "yfinance", AssetClass.STOCK),
    AssetPreset("NVIDIA (NVDA)", "NVDA", "yfinance", AssetClass.STOCK),
    AssetPreset("S&P 500 (^GSPC)", "^GSPC", "yfinance", AssetClass.INDEX),
    AssetPreset("Nifty 50 (^NSEI)", "^NSEI", "yfinance", AssetClass.INDEX),
    AssetPreset("Reliance Industries (RELIANCE.NS)", "RELIANCE.NS", "nse", AssetClass.STOCK),
    AssetPreset("TCS (TCS.NS)", "TCS.NS", "nse", AssetClass.STOCK),
    AssetPreset("HDFC Bank (HDFCBANK.NS)", "HDFCBANK.NS", "nse", AssetClass.STOCK),
]


def get_provider(provider_name: str, cache_dir: str = "data_cache") -> DataProvider:
    """Instantiate a DataProvider by name."""
    key = provider_name.lower().strip()
    if key == "yfinance":
        return YFinanceProvider(cache_dir=cache_dir)
    if key == "ccxt":
        return CCXTProvider(cache_dir=cache_dir)
    if key in {"nse", "nse_mcp"}:
        return NSEProvider(cache_dir=cache_dir)
    if key == "csv":
        return CSVProvider(cache_dir=cache_dir)
    raise ValueError(f"Unknown data provider: {provider_name}")
