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


def list_catalog(category: str | None = None) -> pd.DataFrame:
    """Fetch the LSE vault catalog, returning all available symbols.

    category options: stocks, forex, crypto, etf, index, commodity, options,
                      futures, economics, bonds, volatility, interest_rates
    Set to None to fetch everything (~22,000+ rows).
    """
    key = os.environ.get("LSE_API_KEY")
    if not key:
        raise ValueError("Set LSE_API_KEY in the environment.")
    client = LSE(api_key=key)
    kwargs = {}
    if category:
        kwargs["category"] = category
    rows = client.catalog(**kwargs)
    if not rows:
        raise ValueError(f"No catalog entries for category='{category}'.")
    df = pd.DataFrame(rows)
    if "symbol" in df.columns:
        df = df.sort_values("symbol").reset_index(drop=True)
    return df


def bulk_download_all(
    category: str = "stocks",
    timeframe: str = "1d",
    max_symbols: int = 20,
    api_key: str | None = None,
    pause: float = 1.0,
) -> list[Path]:
    """Download CSVs for every symbol in a catalog category.

    Pays attention to rate limits — pauses between symbols. Stops after
    `max_symbols` to avoid burning through the free-tier cap.
    """
    key = api_key or os.environ.get("LSE_API_KEY")
    if not key:
        raise ValueError("Set LSE_API_KEY in the environment.")
    cat = list_catalog(category)
    symbols = cat["symbol"].dropna().unique().tolist()
    if max_symbols:
        symbols = symbols[:max_symbols]
    print(f"[download-all] downloading up to {len(symbols)} symbols from category '{category}' ...")
    paths = []
    for i, sym in enumerate(symbols):
        print(f"[download-all] [{i+1}/{len(symbols)}] {sym} ...")
        try:
            p = bulk_download(sym, timeframe, api_key=key, sleep=0.3)
            paths.append(p)
            time.sleep(pause)
        except Exception as e:
            print(f"[download-all] SKIP {sym}: {e}")
            continue
    print(f"[download-all] done — {len(paths)} CSVs saved to {DATA_DIR}")
    return paths
