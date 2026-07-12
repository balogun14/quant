from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless / CLI-safe
import matplotlib.pyplot as plt
import pandas as pd

from features import add_moving_averages


def plot_price_and_mas(df: pd.DataFrame, symbol: str, save_path: str) -> None:
    df = add_moving_averages(df)
    ma_cols = [c for c in df.columns if c.startswith("ma_")]
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(df["timestamp"], df["close"], label="Close", linewidth=1.4, color="#1f77b4")
    for c, color in zip(ma_cols, ["#ff7f0e", "#2ca02c", "#d62728"]):
        ax.plot(df["timestamp"], df[c], label=c.upper(), linewidth=1.1, alpha=0.85)
    ax.set_title(f"{symbol} — Price & Moving Averages")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_predictions(df: pd.DataFrame, preds: pd.DataFrame, symbol: str, save_path: str) -> None:
    merged = df[["timestamp", "close"]].merge(
        preds[["timestamp", "pred_price", "pred_direction", "pred_confidence"]],
        on="timestamp", how="inner",
    )
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    ax1.plot(merged["timestamp"], merged["close"], label="Actual", color="#1f77b4", lw=1.4)
    ax1.plot(merged["timestamp"], merged["pred_price"], label="Predicted", color="#d62728", lw=1.1, ls="--")
    ax1.set_title(f"{symbol} — Price vs Model Prediction")
    ax1.set_ylabel("Price")
    ax1.legend()
    ax1.grid(alpha=0.3)

    colors = merged["pred_direction"].map({1: "#2ca02c", 0: "#d62728"})
    ax2.scatter(merged["timestamp"], merged["pred_confidence"], c=colors, s=8)
    ax2.set_ylabel("Confidence")
    ax2.set_xlabel("Date")
    ax2.set_ylim(0, 1)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_backtest_equity(equity: pd.Series, buyhold: pd.Series, symbol: str, save_path: str) -> None:
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(equity.index, equity.values, label="Strategy (long/flat)", color="#2ca02c", lw=1.4)
    ax.plot(buyhold.index, buyhold.values, label="Buy & Hold", color="#1f77b4", lw=1.4, alpha=0.8)
    ax.set_title(f"{symbol} — Walk-Forward Equity Curve")
    ax.set_ylabel("Equity (start = 1.0)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_indicators(df: pd.DataFrame, symbol: str, save_path: str) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    axes[0].plot(df["timestamp"], df["close"], color="#1f77b4", lw=1.2, label="Close")
    if "bb_upper" in df:
        axes[0].plot(df["timestamp"], df["bb_upper"], color="gray", lw=0.8, ls=":")
        axes[0].plot(df["timestamp"], df["bb_lower"], color="gray", lw=0.8, ls=":")
        axes[0].fill_between(df["timestamp"], df["bb_lower"], df["bb_upper"], alpha=0.1)
    axes[0].set_title(f"{symbol} — Bollinger Bands")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    if "rsi" in df:
        axes[1].plot(df["timestamp"], df["rsi"], color="#9467bd", lw=1.2)
        axes[1].axhline(70, color="red", lw=0.8, ls="--")
        axes[1].axhline(30, color="green", lw=0.8, ls="--")
        axes[1].set_title("RSI (14)")
        axes[1].set_ylim(0, 100)
        axes[1].grid(alpha=0.3)

    if "macd" in df:
        axes[2].plot(df["timestamp"], df["macd"], color="#ff7f0e", lw=1.2, label="MACD")
        axes[2].plot(df["timestamp"], df["macd_signal"], color="#1f77b4", lw=1.0, label="Signal")
        axes[2].bar(df["timestamp"], df["macd_hist"], color="gray", alpha=0.4, width=1)
        axes[2].set_title("MACD")
        axes[2].legend()
        axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
