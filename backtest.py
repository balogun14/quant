from __future__ import annotations

import numpy as np
import pandas as pd

import features
import model as model_mod


class WalkForwardBacktest:
    """Expanding-window, out-of-sample backtest.

    For each fold we train on `train_window` rows, predict the next
    `step` rows (never seen in training), then roll the window forward.
    This avoids the look-ahead bias of a single shuffled split.
    """

    def __init__(
        self,
        horizon: int = 1,
        train_window: int = 300,
        step: int = 30,
        confidence_floor: float = 0.55,
        epochs: int = 20,
        target_mode: str = "direction",
    ):
        self.horizon = horizon
        self.train_window = train_window
        self.step = step
        self.confidence_floor = confidence_floor
        self.epochs = epochs
        self.target_mode = target_mode

    def run(self, df: pd.DataFrame) -> dict:
        feats = features.build_features(df)
        n = len(feats)
        if n < self.train_window + self.step + self.horizon:
            raise ValueError("Not enough rows for walk-forward folds.")

        preds_records: list[dict] = []
        for start in range(0, n - self.train_window - self.horizon, self.step):
            train = feats.iloc[start:start + self.train_window]
            test = feats.iloc[start + self.train_window:]
            if len(test) <= self.horizon:
                continue

            mdl = model_mod.PriceModel(horizon=self.horizon, epochs=self.epochs,
                                       target_mode=self.target_mode)
            mdl.fit(train, emit_metrics=False)
            # LSTM needs preceding context, so predict on train+test together,
            # then merge predictions back to the original rows by timestamp for
            # exact alignment (warmup rows are dropped by predict()).
            combined = pd.concat([train, test], ignore_index=True)
            p = mdl.predict(combined)
            p = p[["timestamp", "pred_direction", "pred_return", "pred_price", "pred_confidence"]]
            # Keep only the out-of-sample (test) rows for this fold.
            test_ts = set(test["timestamp"])
            p = p[p["timestamp"].isin(test_ts)]
            for rec in p.to_dict("records"):
                preds_records.append(rec)

        preds_df = pd.DataFrame(preds_records).drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
        # Merge back to the full frame to get actual next-close returns.
        merged = feats[["timestamp", "close"]].merge(
            preds_df, on=["timestamp"], how="inner"
        )
        # Actual forward return matches make_targets logic.
        merged["actual_return"] = merged["close"].shift(-self.horizon) / merged["close"] - 1
        # Actual class label for the chosen target mode + primary horizon.
        actual_labels, _, _ = model_mod.compute_labels(feats, (self.horizon,), self.target_mode)
        merged["actual_label"] = actual_labels[self.horizon]

        scored = merged.dropna(subset=["actual_return", "actual_label"]).copy()
        # "Correct" = predicted class matches the actual class for this target mode.
        scored["correct"] = (scored["pred_label"] == scored["actual_label"]).astype(int)

        # Strategy: long when predicted UP (or top tercile) and conf >= floor;
        # tercile neutral (-1) stays flat.
        position = (
            (scored["pred_direction"] == 1) & (scored["pred_confidence"] >= self.confidence_floor)
        ).astype(int)
        strat_ret = position * scored["actual_return"]
        # Transaction/turnover friction: charge a small fee on position changes.
        fee = 0.0005
        changes = position.diff().abs().fillna(0)
        strat_ret_net = strat_ret - changes * fee

        equity = (1 + strat_ret_net.fillna(0)).cumprod()
        buyhold = (1 + scored["actual_return"].fillna(0)).cumprod()

        return {
            "n_oos_predictions": int(len(scored)),
            "direction_accuracy": float(scored["correct"].mean()),
            "strategy_return": float(strat_ret_net.sum()),
            "strategy_equity_final": float(equity.iloc[-1]),
            "buyhold_equity_final": float(buyhold.iloc[-1]),
            "n_trades": int(changes.sum()),
            "scored": scored,
            "equity": equity,
            "buyhold": buyhold,
        }
