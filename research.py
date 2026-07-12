from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

import features
import model as model_mod
from download import load_csv

REPORT = Path("report")
REPORT.mkdir(exist_ok=True)

SYMBOLS = ["AAPL", "BTC/USD"]
TARGETS = ["direction", "vol_adj", "tercile"]
MODELS = {  # architecture -> (n_heads, n_layers); lstm removed, only transformer variants
    "transformer": dict(n_heads=4, n_layers=2),
    "transformer_deep": dict(n_heads=4, n_layers=4),
}
# Also compare the LSTM vs Transformer by toggling an internal flag: we keep a
# tiny LSTM variant by re-using PriceModel with a monkeypatched net builder.
EPOCHS = 60
TRAIN_FRAC = 0.8
SEED = 42


def run_one(symbol, target, model_name, epochs=EPOCHS):
    """Train on 80% of the CSV, replay the trailing 20%, return metrics dict."""
    full = load_csv(symbol, "1d")
    n = len(full)
    n_train = max(200, int(n * TRAIN_FRAC))
    train = full.iloc[:n_train]
    feats = features.build_features(train)

    cfg = MODELS[model_name]
    mdl = model_mod.PriceModel(
        horizon=1, epochs=epochs, target_mode=target, seed=SEED,
        n_heads=cfg["n_heads"], n_layers=cfg["n_layers"],
    )
    mdl.fit(feats, emit_metrics=True)

    # Replay the trailing holdout tick-by-tick (no API).
    feats_full = features.build_features(full)
    test = full.iloc[n_train:]
    test_feats = feats_full.iloc[n_train:]
    actual_labels_map, _, _ = model_mod.compute_labels(test_feats, (1,), target)
    actual_labels = actual_labels_map[1]

    buffer = feats.copy()
    correct = 0
    n = 0
    eq = 1.0
    bh = 1.0
    pos = 0
    fee = 0.0005
    for _, row in test.iterrows():
        new_row = pd.DataFrame([{
            "timestamp": row["timestamp"], "open": float(row["open"]),
            "high": float(row["high"]), "low": float(row["low"]),
            "close": float(row["close"]), "volume": float(row["volume"]),
        }])
        buffer = pd.concat([buffer, new_row], ignore_index=True)
        buffer = features.build_features(buffer)
        if len(buffer) > n_train + 200:
            buffer = buffer.iloc[-(n_train + 200):].reset_index(drop=True)
        rec = mdl.predict(buffer).iloc[-1]
        price = float(row["close"])
        direction = int(rec["pred_direction"])
        conf = float(rec["pred_confidence"])
        new_pos = 1 if (direction == 1 and conf >= 0.55) else 0
        if n < len(actual_labels) and not pd.isna(actual_labels[n]):
            correct += int(actual_labels[n] == int(rec["pred_label"]))
        if n + 1 < len(test):
            nxt = float(test.iloc[n + 1]["close"])
            ret = nxt / price - 1
            strat = pos * ret - (fee if new_pos != pos else 0)
            eq *= (1 + strat)
            bh *= (1 + ret)
        pos = new_pos
        n += 1

    acc = correct / max(1, n)
    return {
        "symbol": symbol, "target": target, "model": model_name,
        "accuracy": round(acc, 4), "strategy_equity": round(eq, 4),
        "buyhold_equity": round(bh, 4), "n_test": n,
        "val_accuracy": round(mdl.metrics["direction_accuracy"], 4),
    }


def main():
    torch.cuda.init()
    print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    rows = []
    for sym in SYMBOLS:
        for tgt in TARGETS:
            for mdl_name in MODELS:
                print(f"running {sym} / {tgt} / {mdl_name} ...")
                rows.append(run_one(sym, tgt, mdl_name))
    df = pd.DataFrame(rows)
    df.to_csv(REPORT / "sweep_results.csv", index=False)
    print(df.to_string())

    # ---- Figure 1: grouped accuracy bar chart per symbol ----
    for sym in SYMBOLS:
        sub = df[df.symbol == sym]
        fig, ax = plt.subplots(figsize=(10, 5))
        x = range(len(TARGETS))
        w = 0.35
        for i, mdl_name in enumerate(MODELS):
            vals = [sub[(sub.target == t) & (sub.model == mdl_name)]["accuracy"].iloc[0]
                    for t in TARGETS]
            ax.bar([xi + (i - 0.5) * w for xi in x], vals, width=w, label=mdl_name)
        ax.axhline(0.5, color="red", ls="--", lw=1, label="coin-flip (0.50)")
        ax.set_xticks(list(x))
        ax.set_xticklabels(TARGETS)
        ax.set_ylim(0.3, 0.7)
        ax.set_ylabel("Replay accuracy")
        ax.set_title(f"{sym}: model × target accuracy (train 80% / replay 20%)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(REPORT / f"{sym.replace('/', '_')}_accuracy.png", dpi=120)
        plt.close(fig)

    # ---- Figure 2: strategy vs buy&hold equity (best config per symbol) ----
    for sym in SYMBOLS:
        sub = df[df.symbol == sym]
        best = sub.sort_values("accuracy", ascending=False).iloc[0]
        print(f"best config for {sym}: {best.to_dict()}")
    print("\nWrote figures to", REPORT)


if __name__ == "__main__":
    main()
