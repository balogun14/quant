from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
from lse import LSE, LSEError

DATA_DIR = Path("data")
API_PAGE_CAP = 5000  # hard cap per REST call in lse-data


def bulk_download(
    symbol: str,
    timeframe: str = "1d",
    start: str | None = None,
    end: str | None = None,
    api_key: str | None = None,
    page_size: int = 5000,
    sleep: float = 0.2,
) -> Path:
    """Download the full candle history for a symbol into data/<SYM>_<TF>.csv.

    Pages the LSE vault in chunks of `page_size` rows using start/end windows,
    so we collect thousands of bars in one go instead of per-tick API calls.
    Returns the written CSV path.
    """
    key = api_key or os.environ.get("LSE_API_KEY")
    if not key:
        raise ValueError("Provide api_key or set LSE_API_KEY in the environment.")
    client = LSE(api_key=key)
    DATA_DIR.mkdir(exist_ok=True)
    safe = symbol.replace("/", "_")
    out_path = DATA_DIR / f"{safe}_{timeframe}.csv"

    rows: list[dict] = []
    window_start = start
    page = 0
    while True:
        chunk = client.candles(
            symbol, timeframe, start=window_start, end=end,
            limit=page_size, order="asc",
        )
        if not chunk:
            break
        rows.extend(chunk)
        page += 1
        print(f"[download] {symbol} {timeframe}: page {page} +{len(chunk)} "
              f"(total {len(rows)})")
        if len(chunk) < page_size:
            break
        # Next window starts just after the last bar's date (vault wants YYYY-MM-DD).
        window_start = chunk[-1]["timestamp"][:10]
        time.sleep(sleep)

    if not rows:
        raise ValueError(f"No data returned for {symbol} @ {timeframe}.")

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df.to_csv(out_path, index=False)
    print(f"[download] wrote {len(df)} rows -> {out_path}")
    return out_path


def load_csv(symbol: str, timeframe: str = "1d") -> pd.DataFrame:
    safe = symbol.replace("/", "_")
    path = DATA_DIR / f"{safe}_{timeframe}.csv"
    if not path.exists():
        raise FileNotFoundError(f"No local CSV at {path}. Run bulk_download() first.")
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df


def list_local() -> list[str]:
    if not DATA_DIR.exists():
        return []
    return sorted(p.name for p in DATA_DIR.glob("*.csv"))
