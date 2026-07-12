from __future__ import annotations

import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import features
import model as model_mod
from data import DataLoader


class LivePredictor:
    """Train on historical candles, then emit a prediction per live tick.

    When the LSE websocket key can't authenticate (some free tiers gate
    streaming), it falls back to a simulated stream driven by the most recent
    real candle so the prediction loop stays demonstrable. Simulated ticks are
    clearly labelled.
    """

    def __init__(self, symbol: str, api_key: str | None = None, horizon: int = 1, train_limit: int = 400, target_mode: str = "direction"):
        self.symbol = symbol
        self.horizon = horizon
        self.train_limit = train_limit
        self.target_mode = target_mode
        self.loader = DataLoader(api_key=api_key)
        self.api_key = api_key
        self.model = model_mod.PriceModel(horizon=horizon, target_mode=target_mode)
        self.feature_cols = None
        self._last_features = None

    def train(self):
        df = self.loader.load(self.symbol, "1d", limit=self.train_limit, order="desc")
        feats = features.build_features(df)
        self.model.fit(feats, emit_metrics=True)
        # Keep the recent history as the LSTM's rolling context buffer.
        self._buffer = feats.copy()
        self._last_close = float(df["close"].iloc[-1])
        print(f"[live] trained on {len(feats)} rows | accuracy {self.model.metrics['direction_accuracy']:.3f}")

    def predict_tick(self, tick_price: float) -> dict:
        """Append the new price as a candle to the context buffer and run the
        LSTM over the trailing `lookback` window."""
        new_row = pd.DataFrame([{
            "timestamp": pd.Timestamp.now(tz="UTC"),
            "open": tick_price, "high": tick_price, "low": tick_price,
            "close": tick_price, "volume": 0.0,
        }])
        self._buffer = pd.concat([self._buffer, new_row], ignore_index=True)
        self._buffer = features.build_features(self._buffer)
        # Bound memory while keeping enough history for the lookback window.
        if len(self._buffer) > self.model.lookback + 200:
            self._buffer = self._buffer.iloc[-(self.model.lookback + 200):].reset_index(drop=True)
        preds = self.model.predict(self._buffer)
        rec = preds.iloc[-1]
        return {
            "price": tick_price,
            "pred_return": float(rec["pred_return"]),
            "pred_direction": int(rec["pred_direction"]),
            "confidence": float(rec["pred_confidence"]),
        }

    def run(self, max_ticks: int = 50):
        self.train()
        if self._try_live_stream(max_ticks):
            return
        print("[live] websocket unavailable — falling back to simulated stream "
              "driven by the latest real close.")
        self._simulated_stream(max_ticks)

    def _try_live_stream(self, max_ticks: int) -> bool:
        from lse import LSE, LSEError

        client = LSE(api_key=self.api_key)
        seen = {"n": 0, "authed": False, "failed": False}

        def on_authenticated():
            seen["authed"] = True
            print("[live] authenticated — streaming live ticks...")

        def on_error(msg):
            if "key" in str(msg).lower():
                seen["failed"] = True
            print(f"[live] error: {msg}")

        def on_tick(tick):
            if tick.symbol != self.symbol:
                return
            seen["n"] += 1
            pred = self.predict_tick(tick.price)
            arrow = "UP" if pred["pred_direction"] == 1 else "DOWN"
            print(f"{tick.timestamp} {self.symbol} price={tick.price:.4f} | "
                  f"pred {arrow} {pred['pred_return']*100:+.2f}% conf={pred['confidence']*100:.1f}% "
                  f"({seen['n']}/{max_ticks})")
            if seen["n"] >= max_ticks:
                client.disconnect()

        client.on("authenticated", on_authenticated)
        client.on("error", on_error)
        client.on("tick", on_tick)
        try:
            client.connect([self.symbol])
        except (LSEError, KeyboardInterrupt) as e:
            print(f"[live] stopped: {e}", file=sys.stderr)
        finally:
            print("[live] stream ended")

        # Return True only if we actually streamed live ticks.
        return seen["authed"] and not seen["failed"] and seen["n"] > 0

    def _simulated_stream(self, max_ticks: int):
        """Emit synthetic ticks around the last real close so the prediction
        loop is demonstrable when streaming is unavailable."""
        price = self._last_close
        np.random.seed(1)
        for i in range(max_ticks):
            # Random walk with mild mean reversion to the last close.
            drift = (self._last_close - price) * 0.02
            shock = np.random.normal(0, price * 0.002)
            price = max(price + drift + shock, 0.01)
            ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
            pred = self.predict_tick(price)
            arrow = "UP" if pred["pred_direction"] == 1 else "DOWN"
            print(f"{ts} [SIM] {self.symbol} price={price:.4f} | "
                  f"pred {arrow} {pred['pred_return']*100:+.2f}% conf={pred['confidence']*100:.1f}% "
                  f"({i+1}/{max_ticks})")
            time.sleep(0.3)
