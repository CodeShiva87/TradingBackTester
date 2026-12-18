"""Yahoo Finance data provider for Stocks, ETFs, Indices, Gold, and Silver."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import yfinance as yf

from backtester.data.base import DataProvider

# yfinance limits intraday history windows
_INTRADAY_MAX_DAYS = {
    "1m": 7,
    "2m": 59,
    "5m": 59,
    "15m": 59,
    "30m": 59,
    "60m": 729,
    "1h": 729,
    "90m": 59,
}


class YFinanceProvider(DataProvider):
    """Fetch OHLCV data for global stocks, NSE (.NS), Gold (GC=F), Silver (SI=F), etc."""

    @property
    def name(self) -> str:
        return "yfinance"

    def _fetch_raw(
        self,
        symbol: str,
        timeframe: str = "1d",
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        now = datetime.now(timezone.utc)
        if start is None:
            max_days = _INTRADAY_MAX_DAYS.get(timeframe, 365 * 3)
            start_dt = now - timedelta(days=max_days)
            start = start_dt.strftime("%Y-%m-%d")
        if end is None:
            end = (now + timedelta(days=1)).strftime("%Y-%m-%d")

        ticker = yf.Ticker(symbol)
        df = ticker.history(start=start, end=end, interval=timeframe, auto_adjust=True)
        return df
