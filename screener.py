from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import features
from download import load_csv, list_local, DATA_DIR


def _zscore(s: pd.Series) -> pd.Series:
    """Standard score — how many stds from the mean."""
    return (s - s.mean()) / (s.std(ddof=0) + 1e-9)


def _rank_pct(s: pd.Series) -> pd.Series:
    """Percentile rank 0-100 from the series history."""
    return s.rank(pct=True) * 100


def screen_symbol(symbol: str, timeframe: str = "1d") -> dict | None:
    """Run the full screener on one symbol's local CSV and return scores.

    The 'score' is always a snapshot of the *latest bar* compared against
    that symbol's own history. Higher = more unusual / interesting.
    """
    try:
        df = load_csv(symbol, timeframe)
    except FileNotFoundError:
        return None

    if len(df) < 100:
        return None

    feats = features.build_features(df)

    # ---- Momentum signals ----
    mom_7 = feats["mom_7"]
    mom_25 = feats["mom_25"]
    ret_21 = feats["ret_21"]
    # Composite momentum z-score on the latest bar.
    mom_composite = (
        _zscore(mom_7).iloc[-1]
        + _zscore(mom_25).iloc[-1]
        + _zscore(ret_21).iloc[-1]
    ) / 3

    # ---- Volume anomaly ----
    log_vol = feats["log_vol"]
    vol_z = _zscore(log_vol).iloc[-1]  # high = unusually heavy volume

    # ---- OBV divergence ----
    # Bullish divergence: price trending down (mom_7 < 0) but OBV rising.
    # Bearish divergence: price trending up but OBV falling.
    obv_raw = feats.get("obv", pd.Series(index=feats.index, dtype=float))
    obv_slope = (obv_raw.diff(5) / obv_raw.rolling(5, min_periods=1).mean().clip(lower=1e-9)).fillna(0)
    price_vs_obv = _zscore(mom_7).iloc[-1] * _zscore(obv_slope).iloc[-1]
    divergence = -price_vs_obv  # positive = price and volume are moving in opposite directions

    # ---- Bollinger squeeze ----
    bb_width = (feats["bb_upper"] - feats["bb_lower"]) / feats["bb_mid"].clip(lower=1e-9)
    bb_z = -_zscore(bb_width).iloc[-1]  # high positive = unusually tight bands

    # ---- RSI extremes ----
    rsi = feats["rsi"].iloc[-1]
    # Score how far from neutral 50. 0 at 50, ~1 at 30 or 70, ~2 at 20 or 80.
    rsi_extreme = abs(rsi - 50) / 20

    # ---- Volatility regime change ----
    vol_ratio = feats["vol_ratio"].iloc[-1]
    # >1 = volatility rising, <1 = volatility calming. Z-score it.
    vol_regime = _zscore(feats["vol_ratio"]).iloc[-1]

    # ---- MACD cross or histogram change ----
    macd_hist = feats["macd_hist"]
    macd_hist_z = _zscore(macd_hist).iloc[-1]

    # ---- Composite: weighted sum of normalised signals ----
    latest_close = float(df["close"].iloc[-1])
    latest_ts = str(df["timestamp"].iloc[-1])[:10]

    signals = {
        "momentum": round(float(mom_composite), 2),        # trend strength
        "volume_surge": round(float(vol_z), 2),            # abnormal volume
        "obv_divergence": round(float(divergence), 2),     # price/volume conflict
        "bb_squeeze": round(float(bb_z), 2),               # band tightness
        "rsi_extreme": round(float(rsi_extreme), 2),       # overbought/oversold
        "vol_regime": round(float(vol_regime), 2),         # volatility change
        "macd_turn": round(float(macd_hist_z), 2),         # momentum cross
    }

    # Weights: momentum and volume count most, extremes add curiosity.
    composite = (
        0.30 * _clip(signals["momentum"], -3, 3)
        + 0.20 * abs(_clip(signals["volume_surge"], -3, 3))
        + 0.15 * abs(_clip(signals["obv_divergence"], -3, 3))
        + 0.10 * _clip(signals["bb_squeeze"], 0, 3)
        + 0.10 * _clip(signals["rsi_extreme"], 0, 3)
        + 0.10 * abs(_clip(signals["vol_regime"], -3, 3))
        + 0.05 * abs(_clip(signals["macd_turn"], -3, 3))
    )

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "date": latest_ts,
        "close": latest_close,
        "composite_score": round(composite, 3),
        **signals,
    }


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def screen_all(timeframe: str = "1d") -> pd.DataFrame:
    """Scan every local CSV and return a ranked DataFrame."""
    results = []
    for name in list_local():
        # name format: SYMBOL_TIMEFRAME.csv
        parts = name.rsplit("_", 1)
        if len(parts) != 2:
            continue
        sym = parts[0]
        csv_tf = parts[1].replace(".csv", "")
        if csv_tf != timeframe:
            continue
        r = screen_symbol(sym, timeframe)
        if r:
            results.append(r)

    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)
    df = df.sort_values("composite_score", ascending=False).reset_index(drop=True)
    return df


def screen_report(timeframe: str = "1d", top_n: int = 20) -> str:
    """Pretty-print a ranked screener report."""
    df = screen_all(timeframe)
    if df.empty:
        return f"No local CSVs found for timeframe '{timeframe}'. Run --download first."

    lines = []
    sep = "=" * 72
    lines.append(f"  SCREENER REPORT")
    lines.append(f"  {timeframe} | {len(df)} symbols scanned | ranked by composite score")
    lines.append(sep)
    hdr = f"{'Rank':>4}  {'Symbol':<12} {'Close':>10} {'Score':>6} {'Mom':>6} {'Vol':>6} {'OBVd':>6} {'BBsq':>6} {'RSIx':>6} {'VolR':>6} {'MACD':>6}"
    lines.append(hdr)
    lines.append(sep)
    for i, (_, row) in enumerate(df.iterrows()):
        if i >= top_n:
            break
        lines.append(
            f"{i+1:>4}  {row['symbol']:<12} {row['close']:>10.2f} "
            f"{row['composite_score']:>6.2f} {row['momentum']:>6.1f} "
            f"{row['volume_surge']:>6.1f} {row['obv_divergence']:>6.1f} "
            f"{row['bb_squeeze']:>6.1f} {row['rsi_extreme']:>6.1f} "
            f"{row['vol_regime']:>6.1f} {row['macd_turn']:>6.1f}"
        )
    lines.append(sep)
    lines.append("Flags: Mom=trend strength, Vol=volume surge, OBVd=divergence,"
                 " BBsq=bollinger squeeze,\n       RSIx=extremes, VolR=volatility"
                 " regime, MACD=momentum turn")
    return "\n".join(lines)
