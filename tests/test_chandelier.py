"""Tests for ATR, Chandelier Exit indicator, and ChandelierExitStrategy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtester.indicators.volatility import compute_atr, compute_chandelier_exit
from backtester.strategies import get_strategy


def _make_trend_reversal_df() -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=60, freq="D", tz="UTC")
    # 35 bars uptrend, then 25 bars sharp downtrend
    up = np.linspace(100.0, 170.0, 35)
    down = np.linspace(168.0, 110.0, 25)
    close = np.concatenate([up, down])
    return pd.DataFrame(
        {
            "open": close - 0.5,
            "high": close + 1.5,
            "low": close - 1.5,
            "close": close,
            "volume": np.full(60, 1000.0),
        },
        index=dates,
    )


def test_atr_positive_after_warmup() -> None:
    df = _make_trend_reversal_df()
    atr = compute_atr(df, period=14)
    assert atr.iloc[:13].isna().all()
    assert (atr.iloc[13:] > 0).all()


def test_chandelier_exit_flips_on_reversal() -> None:
    df = _make_trend_reversal_df()
    ce = compute_chandelier_exit(df, atr_period=10, atr_multiplier=2.0)
    assert set(ce["direction"].unique()).issubset({-1, 0, 1})
    # Uptrend should have direction 1, downtrend should flip to -1
    assert ce["direction"].iloc[25] == 1
    assert ce["direction"].iloc[-1] == -1


def test_chandelier_strategy_modes_and_schema() -> None:
    df = _make_trend_reversal_df()
    strat = get_strategy("chandelier")
    specs = strat.param_specs()
    assert len(specs) == 7
    assert {"stop_loss_pct", "tp1_pct", "tp2_pct", "trailing_stop_pct"}.issubset(
        {s.name for s in specs}
    )
    assert len(strat.presets()) >= 2

    long_only = strat.generate_signals(df, {"atr_period": 10, "atr_multiplier": 2.0, "mode": "Long Only"})
    assert set(long_only["signal"].unique()).issubset({0, 1})

    long_short = strat.generate_signals(df, {"atr_period": 10, "atr_multiplier": 2.0, "mode": "Long / Short"})
    assert -1 in long_short["signal"].values
    assert 1 in long_short["signal"].values
