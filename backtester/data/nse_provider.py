"""NSE MCP Server client and Option Chain snapshot recorder."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from backtester.data.base import DataProvider

NSE_MCP_BHAVCOPY_URL = "https://mcp.nseindia.in/bhavcopy/cm/mcp"
NSE_MCP_LIVE_URL = "https://mcp.nseindia.in/cmmkt/mcp"


class NSEMCPClient:
    """Async/sync client for NSE India's official Streamable HTTP MCP endpoints."""

    def __init__(self, endpoint_url: str = NSE_MCP_BHAVCOPY_URL) -> None:
        self.endpoint_url = endpoint_url

    @staticmethod
    def _get_transport(url: str):
        try:
            from mcp.client.streamable_http import streamable_http_client

            return streamable_http_client(url), 2
        except ImportError:
            from mcp.client.streamable_http import streamablehttp_client  # type: ignore[attr-defined]

            return streamablehttp_client(url), 3

    async def list_tools_async(self) -> list[dict[str, Any]]:
        from mcp import ClientSession

        cm, arity = self._get_transport(self.endpoint_url)
        async with cm as streams:
            read, write = (streams[0], streams[1]) if arity >= 2 else streams
            async with ClientSession(read, write) as session:
                await session.initialize()
                resp = await session.list_tools()
                return [
                    {
                        "name": t.name,
                        "description": t.description,
                        "inputSchema": getattr(t, "input_schema", getattr(t, "inputSchema", None)),
                    }
                    for t in resp.tools
                ]

    async def call_tool_async(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        from mcp import ClientSession

        cm, arity = self._get_transport(self.endpoint_url)
        async with cm as streams:
            read, write = (streams[0], streams[1]) if arity >= 2 else streams
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments=arguments)
                texts = [c.text for c in result.content if hasattr(c, "text")]
                joined = "\n".join(texts)
                try:
                    return json.loads(joined)
                except json.JSONDecodeError:
                    return joined

    def list_tools(self) -> list[dict[str, Any]]:
        return asyncio.run(self.list_tools_async())

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        return asyncio.run(self.call_tool_async(tool_name, arguments))


class NSEProvider(DataProvider):
    """NSE data provider backed by NSE MCP Bhavcopy with yfinance fallback for EOD bars."""

    def __init__(
        self,
        cache_dir: str | Path = "data_cache",
        mcp_url: str = NSE_MCP_BHAVCOPY_URL,
    ) -> None:
        super().__init__(cache_dir=cache_dir)
        self.mcp_url = mcp_url
        self.client = NSEMCPClient(endpoint_url=mcp_url)

    @property
    def name(self) -> str:
        return "nse_mcp"

    def _fetch_raw(
        self,
        symbol: str,
        timeframe: str = "1d",
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        # Try NSE MCP tools dynamically; fall back to yfinance (.NS) if symbol/timeframe isn't served
        clean_symbol = symbol.replace(".NS", "").upper()
        try:
            tools = self.client.list_tools()
            tool_names = [t["name"] for t in tools]
            # Look for a historical/bhavcopy tool on the NSE MCP server
            candidate = next(
                (n for n in tool_names if "bhavcopy" in n.lower() or "history" in n.lower()),
                None,
            )
            if candidate:
                payload = self.client.call_tool(
                    candidate,
                    {"symbol": clean_symbol, "start_date": start, "end_date": end},
                )
                if isinstance(payload, list) and payload:
                    df = pd.DataFrame(payload)
                    return df
                if isinstance(payload, dict) and "data" in payload and payload["data"]:
                    return pd.DataFrame(payload["data"])
        except Exception:
            pass

        # Reliable fallback via yfinance .NS suffix for daily/intraday NSE equities
        from backtester.data.yfinance_provider import YFinanceProvider

        yf_symbol = symbol if symbol.endswith(".NS") or symbol.startswith("^") else f"{clean_symbol}.NS"
        return YFinanceProvider(cache_dir=self.cache_dir)._fetch_raw(
            symbol=yf_symbol, timeframe=timeframe, start=start, end=end
        )


def fetch_nse_option_chain(symbol: str = "NIFTY", expiry: str | None = None) -> pd.DataFrame:
    """Fetch a live NSE Option Chain snapshot via nseindia.in v3 API."""
    from curl_cffi import requests as cf_requests

    upper = symbol.upper().strip()
    is_index = upper in {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"}
    chain_type = "Indices" if is_index else "Equity"
    headers = {
        "Accept": "application/json",
        "Referer": "https://www.nseindia.in/option-chain",
    }

    session = cf_requests.Session(impersonate="chrome")
    session.get("https://www.nseindia.in/option-chain", timeout=15)

    if expiry is None:
        info_resp = session.get(
            f"https://www.nseindia.in/api/option-chain-contract-info?symbol={upper}",
            headers=headers,
            timeout=15,
        )
        info_resp.raise_for_status()
        expiries = info_resp.json().get("expiryDates", [])
        if not expiries:
            raise ValueError(f"No option expiry dates returned by NSE for '{upper}'.")
        expiry = expiries[0]

    v3_url = (
        f"https://www.nseindia.in/api/option-chain-v3"
        f"?type={chain_type}&symbol={upper}&expiry={expiry}"
    )
    resp = session.get(v3_url, headers=headers, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    records = data.get("records", {}).get("data", [])
    spot = data.get("records", {}).get("underlyingValue")
    captured_at = datetime.now(timezone.utc)
    rows: list[dict[str, Any]] = []
    for item in records:
        strike = item.get("strikePrice")
        item_expiry = item.get("expiryDates") or item.get("expiryDate") or expiry
        for opt_type in ("CE", "PE"):
            leg = item.get(opt_type)
            if not leg:
                continue
            rows.append(
                {
                    "captured_at": captured_at,
                    "symbol": upper,
                    "spot": spot,
                    "expiry": leg.get("expiryDate") or item_expiry,
                    "strike": strike,
                    "option_type": opt_type,
                    "ltp": leg.get("lastPrice"),
                    "iv": leg.get("impliedVolatility"),
                    "oi": leg.get("openInterest"),
                    "change_in_oi": leg.get("changeinOpenInterest"),
                    "volume": leg.get("totalTradedVolume"),
                    "bid": leg.get("buyPrice1", leg.get("bidprice")),
                    "ask": leg.get("sellPrice1", leg.get("askPrice")),
                }
            )
    return pd.DataFrame(rows)


def record_option_chain_snapshot(
    symbol: str = "NIFTY",
    output_dir: str | Path = "data_cache/option_chains",
) -> Path:
    """Capture and append a live NSE option chain snapshot to local Parquet storage."""
    df = fetch_nse_option_chain(symbol=symbol)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"{symbol.upper()}_{stamp}.parquet"
    df.to_parquet(path, index=False)
    return path
