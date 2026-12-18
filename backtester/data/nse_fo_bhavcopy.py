"""NSE Official F&O Bhavcopy (UDiFF) archive downloader with local Parquet cache."""

from __future__ import annotations

import io
import zipfile
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

_BHAVCOPY_URL_TEMPLATE = (
    "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"
)

_NORMALIZED_COLUMNS = [
    "date",
    "symbol",
    "instrument_type",
    "expiry",
    "strike",
    "option_type",
    "open",
    "high",
    "low",
    "close",
    "settle",
    "underlying",
    "oi",
    "change_in_oi",
    "volume",
    "lot_size",
]


def normalize_fo_bhavcopy(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize NSE UDiFF F&O Bhavcopy CSV columns into a standard options schema."""
    if df is None or df.empty:
        return pd.DataFrame(columns=_NORMALIZED_COLUMNS)

    # Filter to Index Options (IDO) and Stock Options (STO)
    opts = df[df["FinInstrmTp"].isin(["IDO", "STO"])].copy()
    if opts.empty:
        return pd.DataFrame(columns=_NORMALIZED_COLUMNS)

    out = pd.DataFrame(
        {
            "date": pd.to_datetime(opts["TradDt"]).dt.tz_localize("UTC"),
            "symbol": opts["TckrSymb"].astype(str).str.strip().str.upper(),
            "instrument_type": opts["FinInstrmTp"].astype(str).str.strip(),
            "expiry": pd.to_datetime(opts["XpryDt"]).dt.tz_localize("UTC"),
            "strike": pd.to_numeric(opts["StrkPric"], errors="coerce"),
            "option_type": opts["OptnTp"].astype(str).str.strip().str.upper(),
            "open": pd.to_numeric(opts["OpnPric"], errors="coerce"),
            "high": pd.to_numeric(opts["HghPric"], errors="coerce"),
            "low": pd.to_numeric(opts["LwPric"], errors="coerce"),
            "close": pd.to_numeric(opts["ClsPric"], errors="coerce"),
            "settle": pd.to_numeric(opts["SttlmPric"], errors="coerce"),
            "underlying": pd.to_numeric(opts["UndrlygPric"], errors="coerce"),
            "oi": pd.to_numeric(opts["OpnIntrst"], errors="coerce").fillna(0.0),
            "change_in_oi": pd.to_numeric(opts["ChngInOpnIntrst"], errors="coerce").fillna(0.0),
            "volume": pd.to_numeric(opts["TtlTradgVol"], errors="coerce").fillna(0.0),
            "lot_size": pd.to_numeric(opts["NewBrdLotQty"], errors="coerce").fillna(1.0),
        }
    )
    out = out.dropna(subset=["date", "expiry", "strike", "close"])
    return out.reset_index(drop=True)


def fetch_fo_bhavcopy_day(
    trade_date: date,
    cache_dir: str | Path = "data_cache/nse_fo",
    session: object | None = None,
) -> pd.DataFrame:
    """Fetch one trading day's NSE F&O Bhavcopy (returns empty DataFrame on holidays/weekends)."""
    if trade_date.weekday() >= 5:
        return pd.DataFrame(columns=_NORMALIZED_COLUMNS)

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    parquet_file = cache_path / f"{trade_date.isoformat()}.parquet"
    empty_marker = cache_path / f"{trade_date.isoformat()}.empty"

    if parquet_file.exists():
        return pd.read_parquet(parquet_file)
    if empty_marker.exists():
        return pd.DataFrame(columns=_NORMALIZED_COLUMNS)

    from curl_cffi import requests as cf_requests

    own_session = session is None
    sess = session or cf_requests.Session(impersonate="chrome")
    ymd = trade_date.strftime("%Y%m%d")
    url = _BHAVCOPY_URL_TEMPLATE.format(ymd=ymd)

    try:
        resp = sess.get(url, headers={"Referer": "https://www.nseindia.in/"}, timeout=20)
        if resp.status_code == 404:
            # Market holiday or not yet published
            if trade_date < date.today():
                empty_marker.touch()
            return pd.DataFrame(columns=_NORMALIZED_COLUMNS)
        resp.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            csv_name = zf.namelist()[0]
            raw_df = pd.read_csv(zf.open(csv_name), low_memory=False)
    finally:
        if own_session and hasattr(sess, "close"):
            sess.close()

    normalized = normalize_fo_bhavcopy(raw_df)
    if not normalized.empty:
        normalized.to_parquet(parquet_file, index=False)
    return normalized


def fetch_fo_bhavcopy_range(
    symbol: str,
    start_date: date,
    end_date: date,
    cache_dir: str | Path = "data_cache/nse_fo",
) -> pd.DataFrame:
    """Fetch and combine NSE F&O Bhavcopy option chains for a symbol across a date range."""
    from curl_cffi import requests as cf_requests

    upper = symbol.upper().strip()
    frames: list[pd.DataFrame] = []
    sess = cf_requests.Session(impersonate="chrome")
    try:
        cur = start_date
        while cur <= end_date:
            day_df = fetch_fo_bhavcopy_day(cur, cache_dir=cache_dir, session=sess)
            if not day_df.empty:
                sym_df = day_df[day_df["symbol"] == upper]
                if not sym_df.empty:
                    frames.append(sym_df)
            cur += timedelta(days=1)
    finally:
        sess.close()

    if not frames:
        return pd.DataFrame(columns=_NORMALIZED_COLUMNS)

    combined = pd.concat(frames, ignore_index=True)
    return combined.sort_values(["date", "expiry", "strike", "option_type"]).reset_index(drop=True)
