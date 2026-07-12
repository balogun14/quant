"""Charts and HTML report for the stock screener."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import visuals as base_vis
import screener
from download import load_csv

CHARTS = Path("charts")
CHARTS.mkdir(exist_ok=True)


def _fmt_vol(n: float) -> str:
    if pd.isna(n) or n == 0:
        return "n/a"
    if n >= 1e9:
        return f"${n/1e9:.1f}B"
    if n >= 1e6:
        return f"${n/1e6:.0f}M"
    if n >= 1e3:
        return f"${n/1e3:.0f}K"
    return f"${n:.0f}"


def plot_top_scores(df: pd.DataFrame, top_n: int = 30, save_path: str | None = None) -> str:
    """Horizontal bar chart of top composite scores."""
    top = df.head(top_n).copy()
    fig, ax = plt.subplots(figsize=(12, max(6, top_n * 0.28)))
    colors = plt.cm.RdYlGn(top["composite_score"] / top["composite_score"].max())
    bars = ax.barh(range(len(top)), top["composite_score"], color=colors, edgecolor="white", lw=0.5)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["symbol"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Composite Score", fontsize=10)
    ax.set_title(f"Top {top_n} Symbols — Screener Composite Score", fontsize=13, fontweight="bold")
    ax.axvline(0.5, color="gray", ls="--", lw=0.8, alpha=0.5, label="Threshold")
    for bar, score in zip(bars, top["composite_score"]):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{score:.2f}", va="center", fontsize=8, color="#333")
    ax.set_xlim(0, top["composite_score"].max() * 1.15)
    fig.tight_layout()
    path = save_path or str(CHARTS / "screener_top_scores.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_heatmap(df: pd.DataFrame, top_n: int = 30, save_path: str | None = None) -> str:
    """Heatmap of signal strengths for top symbols."""
    top = df.head(top_n).copy().reset_index(drop=True)
    signals = ["momentum", "volume_surge", "obv_divergence", "bb_squeeze",
               "rsi_extreme", "vol_regime", "macd_turn"]
    labels = ["Momentum", "Volume", "OBV Div", "BB Squeeze", "RSI Extreme",
              "Vol Regime", "MACD Turn"]
    data = top[signals].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(10, max(5, top_n * 0.32)))
    # Cap values for color scaling
    vmax = 5.0
    im = ax.imshow(np.clip(np.abs(data), 0, vmax), aspect="auto", cmap="RdYlGn_r",
                   vmin=0, vmax=vmax)
    ax.set_xticks(range(len(signals)))
    ax.set_xticklabels(labels, fontsize=8, rotation=30, ha="right")
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["symbol"], fontsize=7)
    ax.set_title(f"Signal Strength Heatmap — Top {top_n}", fontsize=13, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, shrink=0.6)
    cbar.set_label("Signal strength (|z-score|)", fontsize=9)
    fig.tight_layout()
    path = save_path or str(CHARTS / "screener_heatmap.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_score_distribution(df: pd.DataFrame, save_path: str | None = None) -> str:
    """Histogram of composite scores across all scanned symbols."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(df["composite_score"], bins=40, color="#2c3e50", edgecolor="white", alpha=0.85)
    ax.axvline(df["composite_score"].median(), color="red", ls="--", lw=1.5,
               label=f"Median: {df['composite_score'].median():.2f}")
    ax.axvline(df["composite_score"].quantile(0.9), color="orange", ls="--", lw=1.5,
               label=f"90th pct: {df['composite_score'].quantile(0.9):.2f}")
    ax.set_xlabel("Composite Score", fontsize=10)
    ax.set_ylabel("Number of Symbols", fontsize=10)
    ax.set_title(f"Score Distribution — {len(df)} Symbols Scanned", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    fig.tight_layout()
    path = save_path or str(CHARTS / "screener_distribution.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_mom_vs_vol(df: pd.DataFrame, top_n: int = 30, save_path: str | None = None) -> str:
    """Scatter: momentum vs volume surge, highlighting top symbols."""
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(df["momentum"], df["volume_surge"], s=12, c="#7f8c8d", alpha=0.4, label="All")
    top = df.head(top_n)
    colors = plt.cm.RdYlGn(top["composite_score"] / top["composite_score"].max())
    sc = ax.scatter(top["momentum"], top["volume_surge"], s=40, c=colors,
                    edgecolor="#333", lw=0.5, label=f"Top {top_n}")
    for _, row in top.iterrows():
        ax.annotate(row["symbol"], (row["momentum"], row["volume_surge"]),
                    fontsize=7, alpha=0.8, xytext=(4, 4), textcoords="offset points")
    ax.axhline(0, color="gray", lw=0.8, ls=":")
    ax.axvline(0, color="gray", lw=0.8, ls=":")
    ax.set_xlabel("Momentum (z-score)", fontsize=10)
    ax.set_ylabel("Volume Surge (z-score)", fontsize=10)
    ax.set_title("Momentum vs Volume Anomaly — Top Symbols Highlighted", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    fig.tight_layout()
    path = save_path or str(CHARTS / "screener_mom_vs_vol.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_rsi_bb(df: pd.DataFrame, save_path: str | None = None) -> str:
    """Scatter: RSI extreme vs Bollinger squeeze — which symbols are at extremes."""
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(df["rsi_extreme"], df["bb_squeeze"], s=12, c="#7f8c8d", alpha=0.3, label="All")
    # Highlight symbols with both signals high
    hot = df[(df["rsi_extreme"] > 1.5) & (df["bb_squeeze"] > 1.0)]
    ax.scatter(hot["rsi_extreme"], hot["bb_squeeze"], s=45, c="#e74c3c",
               edgecolor="#333", lw=0.5, label="Both signals firing")
    for _, row in hot.iterrows():
        ax.annotate(row["symbol"], (row["rsi_extreme"], row["bb_squeeze"]),
                    fontsize=7, alpha=0.8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("RSI Extreme (std from 50)", fontsize=10)
    ax.set_ylabel("Bollinger Squeeze (z-score)", fontsize=10)
    ax.set_title("RSI Extremes vs Bollinger Squeeze — Potential Breakout Setups",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    fig.tight_layout()
    path = save_path or str(CHARTS / "screener_rsi_bb.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def generate_report(timeframe: str = "1d", top_n: int = 30) -> str:
    """Run the screener, generate all charts, and produce an HTML report."""
    df = screener.screen_all(timeframe)
    if df.empty:
        return "No data to report."

    print(f"[screen-viz] generating charts for top {top_n} of {len(df)} symbols ...")
    paths = {}
    paths["top_scores"] = plot_top_scores(df, top_n)
    paths["heatmap"] = plot_heatmap(df, top_n)
    paths["distribution"] = plot_score_distribution(df)
    paths["mom_vs_vol"] = plot_mom_vs_vol(df, top_n)
    paths["rsi_bb"] = plot_rsi_bb(df)

    # Detailed price chart for top 5
    detail_charts = []
    for i, (_, row) in enumerate(df.head(5).iterrows()):
        try:
            sym_data = load_csv(row["symbol"], timeframe)
            feats = screener._build_features_wrapper(row["symbol"], timeframe)
            if feats is not None:
                p = CHARTS / f"screener_detail_{row['symbol']}.png"
                base_vis.plot_price_and_mas(feats, row["symbol"], str(p))
                detail_charts.append(str(p))
        except Exception:
            pass
    paths["details"] = detail_charts

    html = _build_html(df, df.head(top_n), paths, timeframe)
    report_path = CHARTS / "screener_report.html"
    report_path.write_text(html, encoding="utf-8")
    print(f"[screen-viz] report -> {report_path}")
    return str(report_path)


def _build_html(full_df: pd.DataFrame, top_df: pd.DataFrame, paths: dict, timeframe: str) -> str:
    """Build a self-contained HTML report page."""
    rows_html = ""
    for i, (_, row) in enumerate(top_df.iterrows()):
        rows_html += f"""
        <tr>
          <td>{i+1}</td>
          <td><strong>{row['symbol']}</strong></td>
          <td class="{'num-up' if row['momentum'] > 0.3 else 'num-down' if row['momentum'] < -0.3 else ''}">{row['momentum']:.1f}</td>
          <td class="num">{row['volume_surge']:.1f}</td>
          <td class="num">{row['close']:.2f}</td>
          <td class="num">{row['composite_score']:.2f}</td>
          <td class="num">{row['rsi_extreme']:.1f}</td>
          <td class="num">{row['bb_squeeze']:.1f}</td>
          <td class="num">{row['obv_divergence']:.1f}</td>
          <td class="num">{row['vol_regime']:.1f}</td>
          <td class="num">{row['macd_turn']:.1f}</td>
        </tr>"""

    charts_html = ""
    for key, label in [("top_scores", "Top Scores"),
                        ("heatmap", "Signal Heatmap"),
                        ("distribution", "Score Distribution"),
                        ("mom_vs_vol", "Momentum vs Volume"),
                        ("rsi_bb", "RSI vs Bollinger")]:
        p = paths.get(key, "")
        if p:
            fname = Path(p).name
            charts_html += f'<div class="chart"><h2>{label}</h2><img src="{fname}" alt="{label}"></div>\n'

    # Detail charts for top 5
    if paths.get("details"):
        charts_html += '<div class="chart"><h2>Price Charts — Top 5 Symbols</h2>\n'
        for p in paths["details"]:
            fname = Path(p).name
            charts_html += f'<img src="{fname}" alt="detail" style="max-width:100%;margin-bottom:1rem;">\n'
        charts_html += "</div>\n"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Screener Report — {timeframe}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, 'Segoe UI', sans-serif; max-width: 1200px; margin: 0 auto; padding: 2rem; background: #f8f9fa; color: #1a1a1a; }}
  h1 {{ font-size: 24px; margin-bottom: 0.3rem; }}
  .subtitle {{ color: #666; font-size: 14px; margin-bottom: 1.5rem; }}
  .chart {{ background: #fff; padding: 1.5rem; margin-bottom: 1.5rem; border-radius: 8px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }}
  .chart h2 {{ margin-top: 0; font-size: 18px; }}
  .chart img {{ max-width: 100%; height: auto; display: block; margin: 0 auto; border-radius: 4px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; background: #fff; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }}
  th {{ background: #2c3e50; color: #fff; padding: 10px 8px; text-align: left; font-weight: 600; }}
  td {{ padding: 8px; border-bottom: 1px solid #eee; }}
  tr:hover {{ background: #f0f4f8; }}
  .num {{ font-family: 'SFMono', 'Consolas', monospace; text-align: right; }}
  .num-up {{ font-family: 'SFMono', 'Consolas', monospace; text-align: right; color: #27ae60; font-weight: 600; }}
  .num-down {{ font-family: 'SFMono', 'Consolas', monospace; text-align: right; color: #e74c3c; font-weight: 600; }}
  .summary {{ display: flex; gap: 1rem; margin-bottom: 1.5rem; flex-wrap: wrap; }}
  .stat-card {{ background: #fff; padding: 1rem 1.5rem; border-radius: 8px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); flex: 1; min-width: 140px; }}
  .stat-card .value {{ font-size: 28px; font-weight: 700; color: #2c3e50; }}
  .stat-card .label {{ font-size: 12px; color: #888; text-transform: uppercase; letter-spacing: 0.5px; }}
</style>
</head>
<body>
<h1>📊 Screener Report</h1>
<div class="subtitle">{timeframe} — {len(full_df)} symbols scanned — ranked by composite activity score</div>

<div class="summary">
  <div class="stat-card"><div class="value">{len(full_df)}</div><div class="label">Symbols Scanned</div></div>
  <div class="stat-card"><div class="value">{full_df['composite_score'].max():.2f}</div><div class="label">Top Score</div></div>
  <div class="stat-card"><div class="value">{full_df['composite_score'].median():.2f}</div><div class="label">Median Score</div></div>
  <div class="stat-card"><div class="value">{full_df['composite_score'].quantile(0.9):.2f}</div><div class="label">90th Percentile</div></div>
</div>

{charts_html}

<div class="chart">
<h2>Full Results — Top {len(top_df)}</h2>
<table>
<tr><th>#</th><th>Symbol</th><th>Mom</th><th>Vol</th><th>Price</th><th>Score</th><th>RSIx</th><th>BBsq</th><th>OBVd</th><th>VolR</th><th>MACD</th></tr>
{rows_html}
</table>
</div>

<p style="text-align:center;color:#888;font-size:12px;margin-top:2rem;">
Generated by quant screener · {timeframe} timeframe
</p>
</body>
</html>"""


def _build_features_wrapper(symbol: str, timeframe: str = "1d"):
    """Helper to load + feature-engineer a symbol."""
    try:
        df = load_csv(symbol, timeframe)
        import features
        return features.build_features(df)
    except Exception:
        return None
