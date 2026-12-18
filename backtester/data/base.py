"""Base DataProvider interface with local Parquet caching."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

REQUIRED_OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize an OHLCV DataFrame to lowercase columns with a sorted DatetimeIndex."""
    if df is None or df.empty:
        return pd.DataFrame(columns=REQUIRED_OHLCV_COLUMNS)

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [str(col[0]).lower().strip() for col in out.columns]
    else:
        out.columns = [str(col).lower().strip() for col in out.columns]

    rename_map = {"adj close": "adj_close", "vol": "volume"}
    out = out.rename(columns=rename_map)

    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
        out = out.set_index("timestamp")
    elif not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index, utc=True)
    elif out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    else:
        out.index = out.index.tz_convert("UTC")

    out.index.name = "timestamp"
    for col in REQUIRED_OHLCV_COLUMNS:
        if col not in out.columns:
            out[col] = 0.0 if col == "volume" else pd.NA

    out = out[REQUIRED_OHLCV_COLUMNS].astype(float)
    out = out.dropna(subset=["open", "high", "low", "close"])
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


class DataProvider(ABC):
    """Abstract base class for all market data providers."""

    def __init__(self, cache_dir: str | Path = "data_cache") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for this provider."""

    @abstractmethod
    def _fetch_raw(
        self,
        symbol: str,
        timeframe: str = "1d",
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        """Fetch raw OHLCV data from the underlying source."""

    def _cache_path(self, symbol: str, timeframe: str, start: str | None, end: str | None) -> Path:
        key = f"{self.name}:{symbol}:{timeframe}:{start or ''}:{end or ''}"
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        safe_symbol = "".join(c if c.isalnum() else "_" for c in symbol)
        return self.cache_dir / f"{self.name}_{safe_symbol}_{timeframe}_{digest}.parquet"

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1d",
        start: str | None = None,
        end: str | None = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Fetch normalized OHLCV data, using local Parquet cache when enabled."""
        cache_file = self._cache_path(symbol, timeframe, start, end)
        if use_cache and cache_file.exists():
            return normalize_ohlcv(pd.read_parquet(cache_file))

        raw = self._fetch_raw(symbol=symbol, timeframe=timeframe, start=start, end=end)
        normalized = normalize_ohlcv(raw)
        if use_cache and not normalized.empty:
            normalized.to_parquet(cache_file)
        return normalized
