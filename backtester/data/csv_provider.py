"""Local CSV/Parquet file data provider."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from backtester.data.base import DataProvider


class CSVProvider(DataProvider):
    """Load OHLCV bars from a local CSV or Parquet file."""

    @property
    def name(self) -> str:
        return "csv"

    def _fetch_raw(
        self,
        symbol: str,
        timeframe: str = "1d",
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        path = Path(symbol)
        if not path.exists():
            raise FileNotFoundError(f"Local data file not found: {path}")

        if path.suffix.lower() == ".parquet":
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path)

        # Try common date column names
        for col in ("timestamp", "date", "datetime", "time", "Date", "Timestamp"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], utc=True)
                df = df.set_index(col)
                break

        if start is not None:
            df = df[df.index >= pd.to_datetime(start, utc=True)]
        if end is not None:
            df = df[df.index <= pd.to_datetime(end, utc=True)]
        return df
