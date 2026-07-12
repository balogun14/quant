from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

import features
import model as model_mod
from download import load_csv

CHARTS = Path("charts")


class ReplayPredictor:
    """Train on the first `train_rows` of a local CSV, then replay the rest as
    if they were live ticks — no API calls.

    Keeps an *accumulating* feature buffer (each replayed bar is appended to
    history and run through build_features), so moving averages / RSI / MACD
    are correct at every step. Tracks a long/flat strategy equity curve and a
    trade log, then returns them for comparison against the walk-forward
    backtest."""

    def __init__(
        self, symbol: str, timeframe: str = "1d", horizon: int = 1,
        train_rows: int | None = None, train_frac: float = 0.8,
        confidence_floor: float = 0.55, epochs: int = 80, target_mode: str = "direction",
    ):
        self.symbol = symbol
        self.timeframe = timeframe
        self.horizon = horizon
        self.train_rows = train_rows
        self.train_frac = train_frac
        self.confidence_floor = confidence_floor
        self.epochs = epochs
        self.target_mode = target_mode
        self.model = model_mod.PriceModel(horizon=horizon, epochs=epochs, target_mode=target_mode)
        self._buffer = pd.DataFrame()

    def run(self, max_ticks: int | None = None, delay: float = 0.0, target_mode: str | None = None) -> dict:
        if target_mode:
            self.target_mode = target_mode
            self.model = model_mod.PriceModel(horizon=self.horizon, epochs=self.epochs, target_mode=self.target_mode)
        full = load_csv(self.symbol, self.timeframe)
        n = len(full)
        # Default to a fraction of the whole CSV; --train-rows overrides as an
        # absolute count. Either way we train on the bulk and replay the tail.
        n_train = self.train_rows if self.train_rows else max(200, int(n * self.train_frac))
        self._n_train = n_train
        if n <= n_train + self.horizon:
            raise ValueError(f"CSV has {n} rows; need > train_rows+horizon.")

        train = full.iloc[:n_train]
        feats = features.build_features(train)
        self.model.fit(feats, emit_metrics=True)
        self._buffer = feats.copy()
        print(f"[replay] trained on {len(feats)} rows | in-sample accuracy "
              f"{self.model.metrics['direction_accuracy']:.3f}")

        test = full.iloc[n_train:]
        if max_ticks:
            test = test.iloc[:max_ticks]

        # Actual class labels for the chosen target mode (primary horizon),
        # aligned to the test rows for scoring. Compute on the *featured* frame
        # (volatility etc. required), not the raw CSV slice.
        feats_full = features.build_features(full)
        test_feats = feats_full.iloc[n_train:]
        if max_ticks:
            test_feats = test_feats.iloc[:max_ticks]
        actual_labels_map, _, _ = model_mod.compute_labels(test_feats, (self.horizon,), self.model.target_mode)
        actual_labels = actual_labels_map[self.horizon]

        fee = 0.0005
        position = 0
        equity = 1.0
        equity_curve = []
        buyhold = 1.0
        buyhold_curve = []
        trades = []
        correct = 0
        n = 0

        for _, row in test.iterrows():
            new_row = pd.DataFrame([{
                "timestamp": row["timestamp"],
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"]),
            }])
            self._buffer = pd.concat([self._buffer, new_row], ignore_index=True)
            self._buffer = features.build_features(self._buffer)
            if len(self._buffer) > self._n_train + 200:
                self._buffer = self._buffer.iloc[-(self._n_train + 200):].reset_index(drop=True)

            rec = self.model.predict(self._buffer).iloc[-1]
            if n < len(actual_labels) and not np.isnan(actual_labels[n]):
                rec["_actual_label"] = actual_labels[n]
            else:
                rec["_actual_label"] = np.nan
            price = float(row["close"])
            direction = int(rec["pred_direction"])
            conf = float(rec["pred_confidence"])
            pred_return = float(rec["pred_return"])
            arrow = "UP" if direction == 1 else "DOWN"

            # Strategy: long when predicted UP with confidence >= floor.
            new_position = 1 if (direction == 1 and conf >= self.confidence_floor) else 0
            if new_position != position:
                trades.append({"timestamp": row["timestamp"], "action": "BUY" if new_position else "SELL",
                               "price": price, "conf": conf})
                position = new_position

            # Apply the actual next-bar return to the open position, minus fee on change.
            if n + self.horizon < len(test):
                actual_next = float(test.iloc[n + self.horizon]["close"])
                actual_return = actual_next / price - 1
                # Compare against the actual class label for this target mode.
                actual_label = int(rec["_actual_label"])
                correct += int(actual_label == int(rec["pred_label"]))
                strat_ret = position * actual_return - (fee if new_position != position else 0)
                equity *= (1 + strat_ret)
                buyhold *= (1 + actual_return)
            equity_curve.append(equity)
            buyhold_curve.append(buyhold)

            n += 1
            print(f"{row['timestamp']} {self.symbol} price={price:.4f} | "
                  f"pred {arrow} {pred_return*100:+.2f}% conf={conf*100:.1f}% "
                  f"pos={'LONG' if position else 'FLAT'} ({n}/{len(test)})")
            if delay:
                time.sleep(delay)

        acc = correct / max(1, n - self.horizon)
        eq_series = pd.Series(equity_curve)
        bh_series = pd.Series(buyhold_curve)
        trades_df = pd.DataFrame(trades)

        safe = self.symbol.replace("/", "_")
        chart = CHARTS / f"{safe}_replay_equity.png"
        CHARTS.mkdir(exist_ok=True)
        try:
            from visuals import plot_backtest_equity
            plot_backtest_equity(eq_series, bh_series, f"{self.symbol} (replay)", str(chart))
        except Exception as e:
            print(f"[replay] chart skipped: {e}")

        print(f"[replay] finished: {n} ticks, accuracy {acc*100:.1f}%, "
              f"strategy equity {equity:.3f}, buy&hold {buyhold:.3f}, "
              f"trades {len(trades)} (0 API calls).")
        print(f"[replay] chart: {chart}")
        return {
            "accuracy": acc,
            "strategy_equity": float(equity),
            "buyhold_equity": float(buyhold),
            "n_trades": len(trades),
            "equity": eq_series,
            "buyhold": bh_series,
            "trades": trades_df,
            "importances": self.model.importances,
        }
