# TradingBackTester

A multi-asset, strategy-agnostic backtesting platform with a local Streamlit browser UI, CLI, and pluggable data adapters (**Stocks, Crypto, Gold, Silver, NSE MCP Bhavcopy, and NSE Official F&O Bhavcopy Archives**).

## Tutorials
- **[How to Use TradingBackTester](docs/USAGE_TUTORIAL.md)** — Assets, Chandelier Exit & risk parameters, side-by-side comparison, 2D parameter heatmaps, and NSE Options backtesting.
- **[How to Install & Run Locally (macOS & Windows)](docs/INSTALL_LOCAL.md)** — Step-by-step setup with `uv`, `pip`, or Docker.

## Quick Start

```bash
# Install dependencies
uv sync --extra dev

# Launch the local browser UI (no login required)
uv run streamlit run app.py

# Or run a backtest from the CLI
uv run python cli.py --asset GC=F --strategy chandelier --timeframe 1d
```

## Docker (Portable Deployment)

```bash
docker build -t trading-backtester .
docker run -p 8501:8501 trading-backtester
```
