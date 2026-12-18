"""Command-line interface for running backtests and recording NSE option chains."""

from __future__ import annotations

import argparse
import json
from typing import Any

from backtester.data.nse_provider import record_option_chain_snapshot
from backtester.data.registry import get_provider
from backtester.engine.simulator import run_backtest
from backtester.models import AssetConfig
from backtester.strategies import STRATEGY_REGISTRY, get_strategy


def _parse_params(raw_params: list[str]) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for item in raw_params:
        if "=" not in item:
            raise ValueError(f"Invalid --param '{item}'. Expected key=value.")
        k, v = item.split("=", 1)
        try:
            parsed[k] = int(v)
        except ValueError:
            try:
                parsed[k] = float(v)
            except ValueError:
                parsed[k] = v
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Asset Strategy Backtester CLI")
    parser.add_argument("--asset", default="GC=F", help="Symbol or CSV path (e.g. GC=F, BTC/USDT, RELIANCE.NS)")
    parser.add_argument("--provider", default="yfinance", choices=["yfinance", "ccxt", "nse", "csv"])
    parser.add_argument("--strategy", default="chandelier", choices=sorted(STRATEGY_REGISTRY.keys()))
    parser.add_argument("--timeframe", default="1d", help="Bar timeframe (1d, 1h, 15m, etc.)")
    parser.add_argument("--start", default=None, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default=None, help="End date YYYY-MM-DD")
    parser.add_argument("--capital", type=float, default=100_000.0, help="Initial capital")
    parser.add_argument("--param", action="append", default=[], help="Strategy parameter key=value")
    parser.add_argument("--no-cache", action="store_true", help="Bypass local Parquet cache")
    parser.add_argument(
        "--record-option-chain",
        default=None,
        help="Capture a live NSE option chain snapshot (e.g. NIFTY) and exit",
    )

    args = parser.parse_args()

    if args.record_option_chain:
        out_path = record_option_chain_snapshot(args.record_option_chain)
        print(f"Saved NSE option chain snapshot to: {out_path}")
        return

    provider = get_provider(args.provider)
    df = provider.fetch_ohlcv(
        symbol=args.asset,
        timeframe=args.timeframe,
        start=args.start,
        end=args.end,
        use_cache=not args.no_cache,
    )
    if df.empty:
        raise SystemExit(f"No data returned for {args.asset} via {args.provider}.")

    strategy = get_strategy(args.strategy)
    params = _parse_params(args.param)
    asset_cfg = AssetConfig.for_symbol(args.asset)
    result = run_backtest(
        df=df,
        strategy=strategy,
        params=params,
        asset_config=asset_cfg,
        initial_capital=args.capital,
        timeframe=args.timeframe,
    )

    print(f"\n=== {result.strategy_name} on {result.symbol} ({args.timeframe}) ===")
    print(f"Parameters: {json.dumps(result.params)}")
    for k, v in result.metrics.items():
        print(f"  {k:24s}: {v}")


if __name__ == "__main__":
    main()
