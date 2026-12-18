"""Pluggable market data providers and local Parquet caching."""

from backtester.data.base import DataProvider, normalize_ohlcv

__all__ = ["DataProvider", "normalize_ohlcv"]
