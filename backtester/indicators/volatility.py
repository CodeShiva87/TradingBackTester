"""ATR and Chandelier Exit indicator calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_atr(df: pd.DataFrame, period: int = 22) -> pd.Series:
    """Compute Wilder's Average True Range (ATR)."""
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # Wilder's smoothing via EMA with alpha = 1 / period
    atr = true_range.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return atr


def compute_chandelier_exit(
    df: pd.DataFrame,
    atr_period: int = 22,
    atr_multiplier: float = 3.0,
) -> pd.DataFrame:
    """Compute Chandelier Exit long/short trailing stops and trend direction."""
    atr = compute_atr(df, period=atr_period)
    highest_high = df["high"].rolling(window=atr_period, min_periods=atr_period).max()
    lowest_low = df["low"].rolling(window=atr_period, min_periods=atr_period).min()

    raw_long = (highest_high - atr_multiplier * atr).to_numpy(dtype=float)
    raw_short = (lowest_low + atr_multiplier * atr).to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)

    n = len(df)
    long_stop = np.full(n, np.nan)
    short_stop = np.full(n, np.nan)
    direction = np.zeros(n, dtype=int)

    for i in range(n):
        if np.isnan(raw_long[i]) or np.isnan(raw_short[i]):
            continue

        if i == 0 or np.isnan(long_stop[i - 1]):
            long_stop[i] = raw_long[i]
            short_stop[i] = raw_short[i]
            direction[i] = 1
            continue

        prev_long = long_stop[i - 1]
        prev_short = short_stop[i - 1]
        prev_close = closes[i - 1]

        long_stop[i] = max(raw_long[i], prev_long) if prev_close > prev_long else raw_long[i]
        short_stop[i] = min(raw_short[i], prev_short) if prev_close < prev_short else raw_short[i]

        if closes[i] > prev_short:
            direction[i] = 1
        elif closes[i] < prev_long:
            direction[i] = -1
        else:
            direction[i] = direction[i - 1]

    return pd.DataFrame(
        {
            "atr": atr.to_numpy(dtype=float),
            "long_stop": long_stop,
            "short_stop": short_stop,
            "direction": direction,
        },
        index=df.index,
    )
