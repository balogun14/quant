from __future__ import annotations

import numpy as np
import pandas as pd


def add_moving_averages(df: pd.DataFrame, windows: list[int] | None = None) -> pd.DataFrame:
    windows = windows or [7, 25, 99]
    out = df.copy()
    for w in windows:
        out[f"ma_{w}"] = out["close"].rolling(w, min_periods=1).mean()
        out[f"ema_{w}"] = out["close"].ewm(span=w, adjust=False).mean()
    return out


def add_rsi(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    out = df.copy()
    delta = out["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    out["rsi"] = 100 - (100 / (1 + rs))
    return out


def add_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    out = df.copy()
    ema_fast = out["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = out["close"].ewm(span=slow, adjust=False).mean()
    out["macd"] = ema_fast - ema_slow
    out["macd_signal"] = out["macd"].ewm(span=signal, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]
    return out


def add_bollinger(df: pd.DataFrame, window: int = 20, k: float = 2.0) -> pd.DataFrame:
    out = df.copy()
    mid = out["close"].rolling(window, min_periods=1).mean()
    std = out["close"].rolling(window, min_periods=1).std(ddof=0)
    out["bb_mid"] = mid
    out["bb_upper"] = mid + k * std
    out["bb_lower"] = mid - k * std
    return out


def add_returns(df: pd.DataFrame, periods: list[int] | None = None) -> pd.DataFrame:
    periods = periods or [1, 5, 21]
    out = df.copy()
    for p in periods:
        out[f"ret_{p}"] = out["close"].pct_change(p)
    out["log_ret"] = np.log(out["close"]).diff()
    return out


def add_momentum(df: pd.DataFrame) -> pd.DataFrame:
    """Price relative to its moving averages — a mean-reversion / trend signal."""
    out = df.copy()
    for w in (7, 25, 99):
        ma = out[f"ma_{w}"]
        out[f"mom_{w}"] = out["close"] / (ma + 1e-9) - 1.0
    # MACD momentum sign + magnitude already partly covered; add raw distance.
    return out


def add_bollinger_position(df: pd.DataFrame) -> pd.DataFrame:
    """Where price sits inside the Bollinger band (0=lower, 1=upper)."""
    out = df.copy()
    span = (out["bb_upper"] - out["bb_lower"]) + 1e-9
    out["bb_pct"] = (out["close"] - out["bb_lower"]) / span
    return out


def add_volatility(df: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    out = df.copy()
    out["volatility"] = out["log_ret"].rolling(window, min_periods=1).std(ddof=0)
    # Realized vol normalised vs its own trailing average (regime signal).
    out["vol_ratio"] = out["volatility"] / (out["volatility"].rolling(window, min_periods=1).mean() + 1e-9)
    return out


def add_volume(df: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    """Volume activity and On-Balance Volume (OBV) — money-flow context."""
    out = df.copy()
    vol = out["volume"].replace(0, np.nan)
    # Log volume normalised vs its trailing mean (volume regime signal).
    out["log_vol"] = np.log(vol + 1.0)
    out["vol_ratio"] = out["log_vol"] / (out["log_vol"].rolling(window, min_periods=1).mean() + 1e-9)
    # On-Balance Volume: cumulative sign of close changes weighted by volume.
    sign = np.sign(out["close"].diff().fillna(0))
    out["obv"] = (sign * vol.fillna(0)).cumsum()
    # OBV momentum: OBV vs its own moving average (buying/selling pressure).
    out["obv_ma"] = out["obv"].rolling(window, min_periods=1).mean()
    out["obv_mom"] = out["obv"] - out["obv_ma"]
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Combine all technical features into one frame."""
    out = df.copy()
    out = add_moving_averages(out)
    out = add_rsi(out)
    out = add_macd(out)
    out = add_bollinger(out)
    out = add_returns(out)
    out = add_momentum(out)
    out = add_bollinger_position(out)
    out = add_volatility(out)
    out = add_volume(out)
    out = out.replace([np.inf, -np.inf], np.nan).ffill().bfill()
    return out
