"""Parameter grid optimizer for 1-click heatmap exploration."""

from __future__ import annotations

from typing import Any

import pandas as pd

from backtester.engine.simulator import run_backtest
from backtester.models import AssetConfig
from backtester.strategies.base import Strategy


def run_parameter_grid(
    df: pd.DataFrame,
    strategy: Strategy,
    param_x: str,
    values_x: list[Any],
    param_y: str,
    values_y: list[Any],
    base_params: dict[str, Any] | None = None,
    asset_config: AssetConfig | None = None,
    initial_capital: float = 100_000.0,
    timeframe: str = "1d",
    metric: str = "sharpe_ratio",
) -> pd.DataFrame:
    """Evaluate a 2D grid of strategy parameters and return a pivot table of the target metric."""
    rows: list[dict[str, Any]] = []
    base = {**strategy.default_params(), **(base_params or {})}

    for y_val in values_y:
        for x_val in values_x:
            trial_params = {**base, param_x: x_val, param_y: y_val}
            res = run_backtest(
                df=df,
                strategy=strategy,
                params=trial_params,
                asset_config=asset_config,
                initial_capital=initial_capital,
                timeframe=timeframe,
            )
            rows.append(
                {
                    param_y: y_val,
                    param_x: x_val,
                    metric: res.metrics.get(metric, 0.0),
                }
            )

    grid_df = pd.DataFrame(rows)
    return grid_df.pivot(index=param_y, columns=param_x, values=metric)
