from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

import data as data_mod
import features
import model as model_mod
import visuals
import backtest as backtest_mod
import live as live_mod
import download as download_mod
import replay as replay_mod
import screener as screener_mod
import screen_visuals as screen_viz_mod

OUT_DIR = Path("charts")


def analyze(
    symbol: str,
    timeframe: str = "1d",
    start: str | None = None,
    end: str | None = None,
    limit: int | None = None,
    horizon: int = 1,
    force_refresh: bool = False,
    api_key: str | None = None,
    target_mode: str = "direction",
) -> dict:
    OUT_DIR.mkdir(exist_ok=True)
    loader = data_mod.DataLoader(api_key=api_key)
    df = loader.load(
        symbol, timeframe, start=start, end=end, limit=limit,
        order="asc", force_refresh=force_refresh,
    )
    print(f"[data] {symbol} {timeframe}: {len(df)} rows "
          f"({df['timestamp'].min()} -> {df['timestamp'].max()})")

    feats = features.build_features(df)
    print("[features] engineered indicators ready")

    mdl = model_mod.PriceModel(horizon=horizon, target_mode=target_mode)
    mdl.fit(feats)
    print(f"[model] metrics: {json.dumps(mdl.metrics, indent=0)}")

    preds = mdl.predict(feats)

    safe = symbol.replace("/", "_")
    price_p = OUT_DIR / f"{safe}_price_mas.png"
    pred_p = OUT_DIR / f"{safe}_predictions.png"
    ind_p = OUT_DIR / f"{safe}_indicators.png"
    visuals.plot_price_and_mas(feats, symbol, str(price_p))
    visuals.plot_predictions(feats, preds, symbol, str(pred_p))
    visuals.plot_indicators(feats, symbol, str(ind_p))
    print(f"[charts] wrote {price_p}, {pred_p}, {ind_p}")

    latest = preds.dropna().iloc[-1]
    last_actual = df["close"].iloc[-1]
    summary = {
        "symbol": symbol,
        "timeframe": timeframe,
        "rows": int(len(df)),
        "last_close": float(last_actual),
        "predicted_next_close": float(latest["pred_price"]),
        "predicted_direction": int(latest["pred_direction"]),
        "predicted_return": float(latest["pred_return"]),
        "confidence": float(latest["pred_confidence"]),
        "metrics": mdl.metrics,
        "charts": [str(price_p), str(pred_p), str(ind_p)],
    }
    return summary


def _print_importances(importances: dict | None):
    if not importances:
        return
    print("\n=== TOP FEATURES ===")
    for name, val in sorted(importances.items(), key=lambda kv: kv[1], reverse=True)[:8]:
        print(f"  {name:<14} {val:.3f}")


def _run_benchmark(args) -> None:
    """Run replay (local CSV) and walk-forward (REST paginated) and compare."""
    # Replay path uses the local CSV (already downloaded, 0 API calls).
    rp = replay_mod.ReplayPredictor(
        symbol=args.symbol, timeframe=args.timeframe, horizon=args.horizon,
        train_rows=args.train_rows, train_frac=args.train_frac,
    )
    replay_res = rp.run(max_ticks=args.max_ticks, target_mode=args.target) if args.max_ticks else rp.run(target_mode=args.target)
    _print_importances(replay_res.get("importances"))

    # Walk-forward pulls via REST (uses the API cap budget).
    loader = data_mod.DataLoader(api_key=args.api_key)
    df = loader.load(args.symbol, args.timeframe, start=args.start, end=args.end,
                    limit=args.limit, order="asc")
    wb = backtest_mod.WalkForwardBacktest(
        horizon=args.horizon, train_window=args.train_window, step=args.step,
        target_mode=args.target,
    )
    wf_res = wb.run(df)
    safe = args.symbol.replace("/", "_")
    eq_p = OUT_DIR / f"{safe}_benchmark_equity.png"
    OUT_DIR.mkdir(exist_ok=True)
    try:
        visuals.plot_backtest_equity(wf_res["equity"], wf_res["buyhold"], f"{args.symbol} (walk-fwd)", str(eq_p))
    except Exception as e:
        print(f"[benchmark] chart skipped: {e}")

    print("\n=== BENCHMARK: replay vs walk-forward ===")
    print(f"{'metric':<22}{'replay':>14}{'walk-forward':>16}")
    print(f"{'accuracy':<22}{replay_res['accuracy']*100:>13.1f}%{wf_res['direction_accuracy']*100:>15.1f}%")
    print(f"{'strategy equity':<22}{replay_res['strategy_equity']:>14.3f}{wf_res['strategy_equity_final']:>16.3f}")
    print(f"{'buy & hold':<22}{replay_res['buyhold_equity']:>14.3f}{wf_res['buyhold_equity_final']:>16.3f}")
    print(f"{'trades':<22}{replay_res['n_trades']:>14}{wf_res['n_trades']:>16}")
    print(f"\ncharts: {eq_p}")


def main() -> None:
    p = argparse.ArgumentParser(description="Quant model: fetch, analyze, predict, plot.")
    p.add_argument("symbol", help="e.g. BTC/USD, AAPL, EUR/USD")
    p.add_argument("--timeframe", default="1d", help="1d, 1h, 1m, ...")
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--horizon", type=int, default=1, help="steps ahead to predict")
    p.add_argument("--target", default="direction",
                   choices=["direction", "vol_adj", "trend_5d", "tercile"],
                   help="target semantics: direction (up/down), vol_adj (risk-adjusted), "
                        "trend_5d (5-day trend), tercile (return terciles)")
    p.add_argument("--force-refresh", action="store_true")
    p.add_argument("--api-key", default=None)
    p.add_argument("--walk-forward", action="store_true",
                   help="run expanding-window out-of-sample backtest instead of a single fit")
    p.add_argument("--live", action="store_true",
                   help="train on history then stream live ticks with predictions")
    p.add_argument("--train-window", type=int, default=300)
    p.add_argument("--step", type=int, default=30)
    p.add_argument("--max-ticks", type=int, default=50)
    p.add_argument("--download", action="store_true",
                   help="bulk-download full history to data/<SYM>_<TF>.csv")
    CAT_CHOICES = ["stocks", "forex", "crypto", "etf", "index", "commodity",
                    "options", "futures", "economics", "bonds", "volatility",
                    "interest_rates", "all"]
    p.add_argument("--catalog", type=str, nargs="?", const="stocks", default=None,
                   choices=CAT_CHOICES,
                   help="list available symbols from the LSE vault catalog (all = everything)")
    p.add_argument("--download-all", type=str, nargs="?", const="stocks", default=None,
                   choices=CAT_CHOICES,
                   help="download CSVs for all symbols in a category (use --max-symbols to limit)")
    p.add_argument("--max-symbols", type=int, default=1000,
                   help="max symbols to download when using --download-all")
    p.add_argument("--replay", action="store_true",
                   help="train on CSV prefix, then replay rest as local 'live' ticks (no API)")
    p.add_argument("--benchmark", action="store_true",
                   help="run replay + walk-forward and print a side-by-side comparison")
    p.add_argument("--train-rows", type=int, default=None,
                   help="absolute rows to train on before replay (overrides --train-frac)")
    p.add_argument("--train-frac", type=float, default=0.8,
                   help="fraction of the CSV used for training when --train-rows is unset")
    p.add_argument("--screen", action="store_true",
                   help="scan local CSVs and rank by unusual activity signals")
    p.add_argument("--screen-viz", action="store_true",
                   help="generate a visual HTML report with charts for the screener")
    p.add_argument("--top-n", type=int, default=30,
                   help="number of top symbols to show in screener output")
    p.add_argument("--json", action="store_true", help="only print JSON summary")
    args = p.parse_args()

    if args.screen_viz:
        path = screen_viz_mod.generate_report(timeframe=args.timeframe, top_n=args.top_n)
        print(f"[screen-viz] report -> {path}")
        return

    if args.screen:
        report = screener_mod.screen_report(timeframe=args.timeframe, top_n=args.top_n)
        print(report)
        return

    if args.catalog:
        cat_cat = None if args.catalog == "all" else args.catalog
        cat = download_mod.list_catalog(cat_cat)
        print(f"[catalog] {len(cat)} symbols (category={args.catalog})")
        cols = [c for c in cat.columns if c in ("symbol", "name", "category", "dataset", "country", "first", "last")]
        if cols:
            print(cat[cols].head(40).to_string(index=False))
        else:
            print(cat.head(40).to_string(index=False))
        print(f"  ... {len(cat)} total")
        return

    if args.download_all:
        dl_cat = None if args.download_all == "all" else args.download_all
        paths = download_mod.bulk_download_all(
            category=dl_cat, timeframe=args.timeframe,
            max_symbols=args.max_symbols, api_key=args.api_key,
        )
        print(f"[download-all] wrote {len(paths)} files to data/")
        return

    if args.download:
        path = download_mod.bulk_download(
            args.symbol, args.timeframe, start=args.start, end=args.end, api_key=args.api_key
        )
        print(f"[download] done -> {path}")
        return

    if args.replay:
        rp = replay_mod.ReplayPredictor(
            symbol=args.symbol, timeframe=args.timeframe,
            horizon=args.horizon, train_rows=args.train_rows,
            train_frac=args.train_frac,
        )
        res = rp.run(max_ticks=args.max_ticks, target_mode=args.target)
        _print_importances(res.get("importances"))
        return

    if args.benchmark:
        _run_benchmark(args)
        return

    if args.live:
        lp = live_mod.LivePredictor(
            symbol=args.symbol, api_key=args.api_key, horizon=args.horizon,
            train_limit=args.limit or 400, target_mode=args.target,
        )
        lp.run(max_ticks=args.max_ticks)
        return

    if args.walk_forward:
        loader = data_mod.DataLoader(api_key=args.api_key)
        df = loader.load(args.symbol, args.timeframe, start=args.start, end=args.end,
                        limit=args.limit, order="asc", force_refresh=args.force_refresh)
        wb = backtest_mod.WalkForwardBacktest(
            horizon=args.horizon, train_window=args.train_window, step=args.step,
            target_mode=args.target,
        )
        res = wb.run(df)
        safe = args.symbol.replace("/", "_")
        eq_p = OUT_DIR / f"{safe}_walkforward_equity.png"
        OUT_DIR.mkdir(exist_ok=True)
        visuals.plot_backtest_equity(res["equity"], res["buyhold"], args.symbol, str(eq_p))
        print(f"[backtest] OOS predictions: {res['n_oos_predictions']}  "
              f"accuracy: {res['direction_accuracy']*100:.1f}%")
        print(f"[backtest] strategy return: {res['strategy_return']*100:+.1f}%  "
              f"trades: {res['n_trades']}")
        print(f"[backtest] strategy equity: {res['strategy_equity_final']:.3f}  "
              f"buy&hold: {res['buyhold_equity_final']:.3f}")
        print(f"[charts] {eq_p}")
        return

    summary = analyze(
        symbol=args.symbol,
        timeframe=args.timeframe,
        start=args.start,
        end=args.end,
        limit=args.limit,
        horizon=args.horizon,
        force_refresh=args.force_refresh,
        api_key=args.api_key,
        target_mode=args.target,
    )

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print("\n=== SUMMARY ===")
        direction = "UP" if summary["predicted_direction"] == 1 else "DOWN"
        print(f"{summary['symbol']} {summary['timeframe']} | last close: {summary['last_close']:.4f}")
        print(f"predicted next close: {summary['predicted_next_close']:.4f} "
              f"({direction}, {summary['predicted_return']*100:+.2f}%, "
              f"conf {summary['confidence']*100:.1f}%)")
        print(f"direction accuracy: {summary['metrics']['direction_accuracy']*100:.1f}%  "
              f"return R2: {summary['metrics']['return_r2']:.3f}")
        print(f"charts: {', '.join(summary['charts'])}")


if __name__ == "__main__":
    main()
