"""Portfolio performance and risk metrics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from backtester.models import Trade


def compute_drawdown(equity_curve: pd.Series) -> pd.Series:
    """Compute percentage drawdown series (0.0 to -100.0)."""
    if equity_curve.empty:
        return pd.Series(dtype=float)
    running_max = equity_curve.cummax()
    dd = (equity_curve / running_max - 1.0) * 100.0
    return dd


def compute_metrics(
    equity_curve: pd.Series,
    trades: list[Trade],
    initial_capital: float,
    periods_per_year: float = 252.0,
) -> dict[str, float]:
    """Compute standard portfolio and trade-level performance metrics."""
    if equity_curve.empty:
        return {
            "final_equity": initial_capital,
            "total_return_pct": 0.0,
            "cagr_pct": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "total_trades": 0.0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "avg_trade_return_pct": 0.0,
            "total_commission": 0.0,
        }

    final_equity = float(equity_curve.iloc[-1])
    total_return_pct = (final_equity / initial_capital - 1.0) * 100.0

    # CAGR using actual calendar span if DatetimeIndex is available
    n_bars = len(equity_curve)
    if isinstance(equity_curve.index, pd.DatetimeIndex) and n_bars > 1:
        days = (equity_curve.index[-1] - equity_curve.index[0]).total_seconds() / 86400.0
        years = max(days / 365.25, 1.0 / 365.25)
    else:
        years = max(n_bars / periods_per_year, 1.0 / periods_per_year)

    if final_equity > 0 and initial_capital > 0:
        cagr_pct = ((final_equity / initial_capital) ** (1.0 / years) - 1.0) * 100.0
    else:
        cagr_pct = -100.0

    returns = equity_curve.pct_change().dropna()
    mean_ret = float(returns.mean()) if not returns.empty else 0.0
    std_ret = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    sharpe = (mean_ret / std_ret) * math.sqrt(periods_per_year) if std_ret > 1e-12 else 0.0

    downside = returns[returns < 0]
    down_std = float(np.sqrt(np.mean(np.square(downside)))) if not downside.empty else 0.0
    sortino = (mean_ret / down_std) * math.sqrt(periods_per_year) if down_std > 1e-12 else 0.0

    dd = compute_drawdown(equity_curve)
    max_drawdown_pct = float(dd.min()) if not dd.empty else 0.0

    total_trades = len(trades)
    if total_trades > 0:
        wins = [t for t in trades if t.pnl > 0]
        losses = [t for t in trades if t.pnl < 0]
        win_rate_pct = (len(wins) / total_trades) * 100.0
        gross_profit = sum(t.pnl for t in wins)
        gross_loss = abs(sum(t.pnl for t in losses))
        profit_factor = gross_profit / gross_loss if gross_loss > 1e-12 else (99.99 if gross_profit > 0 else 0.0)
        avg_trade_return_pct = sum(t.return_pct for t in trades) / total_trades
        total_commission = sum(t.commission for t in trades)
    else:
        win_rate_pct = 0.0
        profit_factor = 0.0
        avg_trade_return_pct = 0.0
        total_commission = 0.0

    return {
        "final_equity": round(final_equity, 2),
        "total_return_pct": round(total_return_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2),
        "max_drawdown_pct": round(max_drawdown_pct, 2),
        "total_trades": float(total_trades),
        "win_rate_pct": round(win_rate_pct, 2),
        "profit_factor": round(profit_factor, 2),
        "avg_trade_return_pct": round(avg_trade_return_pct, 2),
        "total_commission": round(total_commission, 2),
    }
