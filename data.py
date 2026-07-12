from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from lse import LSE, LSEError

CACHE_DIR = Path(".cache")
VALID_TIMEFRAMES = {
    "1s", "5s", "15s", "30s", "1m", "3m", "5m", "15m",
    "30m", "1h", "4h", "1d", "1w", "1mo",
}


class DataLoader:
    """Fetch OHLCV candles from the LSE vault with on-disk caching."""

    def __init__(self, api_key: str | None = None, use_cache: bool = True):
        key = api_key or os.environ.get("LSE_API_KEY")
        if not key:
            raise ValueError("Provide api_key or set LSE_API_KEY in the environment.")
        self.client = LSE(api_key=key)
        self.use_cache = use_cache
        if use_cache:
            CACHE_DIR.mkdir(exist_ok=True)

    def _cache_path(self, symbol: str, timeframe: str, limit: int | None = None) -> Path:
        safe = symbol.replace("/", "_")
        tag = f"_{limit}" if limit and limit != 5000 else ""
        return CACHE_DIR / f"{safe}_{timeframe}{tag}.parquet"

    def load(
        self,
        symbol: str,
        timeframe: str = "1d",
        *,
        start: str | None = None,
        end: str | None = None,
        limit: int | None = None,
        order: str = "asc",
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        if timeframe not in VALID_TIMEFRAMES:
            raise ValueError(f"Invalid timeframe '{timeframe}'. Use one of {sorted(VALID_TIMEFRAMES)}")

        path = self._cache_path(symbol, timeframe, limit)
        if self.use_cache and not force_refresh and path.exists():
            return pd.read_parquet(path)

        try:
            rows = self.client.candles(
                symbol, timeframe, start=start, end=end,
                limit=limit or 5000, order=order
            )
        except LSEError as e:
            raise RuntimeError(f"LSE request failed ({e.status}): {e.message}") from e

        if not rows:
            raise ValueError(f"No data returned for {symbol} @ {timeframe}.")

        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values("timestamp").reset_index(drop=True)
        df.to_parquet(path, index=False)
        return df
