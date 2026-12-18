"""CCXT data provider for Cryptocurrency markets."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import ccxt
import pandas as pd

from backtester.data.base import DataProvider


class CCXTProvider(DataProvider):
    """Fetch OHLCV data for crypto pairs (e.g., BTC/USDT, ETH/USDT) via CCXT."""

    def __init__(self, exchange_id: str = "binance", cache_dir: str = "data_cache") -> None:
        super().__init__(cache_dir=cache_dir)
        self.exchange_id = exchange_id

    @property
    def name(self) -> str:
        return f"ccxt_{self.exchange_id}"

    def _fetch_raw(
        self,
        symbol: str,
        timeframe: str = "1d",
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        exchange_cls = getattr(ccxt, self.exchange_id)
        exchange = exchange_cls({"enableRateLimit": True})

        now = datetime.now(timezone.utc)
        if start is None:
            start_dt = now - timedelta(days=365 * 2 if timeframe in {"1d", "1w"} else 90)
        else:
            start_dt = pd.to_datetime(start, utc=True).to_pydatetime()

        end_dt = pd.to_datetime(end, utc=True).to_pydatetime() if end else now

        since_ms = int(start_dt.timestamp() * 1000)
        end_ms = int(end_dt.timestamp() * 1000)

        all_rows: list[list[float]] = []
        limit = 1000
        while since_ms < end_ms:
            batch = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since_ms, limit=limit)
            if not batch:
                break
            all_rows.extend(batch)
            last_ts = int(batch[-1][0])
            if last_ts <= since_ms:
                break
            since_ms = last_ts + 1
            if len(batch) < limit:
                break

        if not all_rows:
            return pd.DataFrame()

        df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df = df[df["timestamp"] <= pd.Timestamp(end_dt)]
        return df.set_index("timestamp")
