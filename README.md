# quant

A small quant model that fetches market data from the LSE vault (`lse-data`),
engineers technical features, trains a gradient-boosting price model, and
produces analysis, predictions, and charts. Built with `uv`.

## Setup

```bash
uv sync
set LSE_API_KEY=lse_live_xxxxxxxxxxxx   # your LSE key
```

## Usage

Single fit + prediction + 3 charts (`charts/`):

```bash
uv run python main.py BTC/USD --limit 400
uv run python main.py AAPL --timeframe 1h --start 2024-01-01
```

Walk-forward (out-of-sample) backtest with an equity curve:

```bash
uv run python main.py BTC/USD --limit 600 --walk-forward --train-window 300 --step 30
```

Live streaming predictions:

```bash
uv run python main.py BTC/USD --live --max-ticks 50
```

Compare replay (local) against walk-forward (REST) side-by-side:

```bash
uv run python main.py AAPL --timeframe 1d --benchmark --train-rows 400 --train-window 400 --step 50
```

## Model notes

`PriceModel` (in `model.py`) is now an **LSTM** (PyTorch, CPU), not gradient
boosting. A two-layer LSTM reads a 30-timestep window of engineered features
and has several heads:
- **multi-horizon direction classifiers** (1/3/5 steps ahead, balanced CE, softmax confidence)
- a **return regressor** (MSE) on the primary horizon

Jointly predicting 1/3/5-day directions gives the network richer supervision.
Features now include **volume** (log volume regime) and **On-Balance Volume
(OBV)** momentum, in addition to MA/EMA, RSI, MACD, Bollinger %B, price
momentum, and realized volatility. The `pred_direction`/`pred_return` columns
use the configured primary `horizon`; per-horizon columns
(`pred_direction_h3`, `pred_return_h5`, …) are also attached.

### Target modes (`--target`)

The class being predicted is configurable, because raw next-day up/down is
near-random on daily data:
- `direction` (default) — raw next-step up/down
- `vol_adj` — sign of the return normalised by rolling volatility (risk-adjusted)
- `trend_5d` — direction of the 5-day forward trend
- `tercile` — return terciles (0=down, 1=flat, 2=up), a 3-class problem

`vol_adj` typically beats `direction` on the same data (~53% vs ~46% replay
accuracy on AAPL), confirming the signal is in the *target* choice. The
backtest/replay score predictions against the actual class for the chosen mode.
- trained with an Adam optimizer, LR scheduler, class-balanced loss, dropout
- `predict()` uses a rolling `lookback` window of context per row
- confidence is the max softmax probability (calibrated, not pinned at 100%)
- PyTorch is installed from PyPI (`torch` 2.x CPU build)

### Known limitation

On 1-step daily data the LSTM lands around **47–56% directional accuracy** —
above coin-flip but not a trading edge by itself. The pipeline (data →
features → sequence model → OOS validation → charts) is sound and trustworthy;
the alpha is not. To push accuracy meaningfully you'd add multi-horizon targets,
volume/OBV and cross-asset features, or a Transformer/TCN architecture. This is
a baseline, not trading advice.

## Modules

- `data.py` — LSE vault fetch + Parquet caching, timeframe validation
- `download.py` — bulk paginated history download to `data/*.csv`, catalog listing, bulk-download-all
- `features.py` — MA/EMA, RSI, MACD, Bollinger (incl. %B), momentum, volatility, returns
- `model.py` — `PriceModel`: LSTM (PyTorch) direction classifier + return regressor
- `backtest.py` — expanding-window walk-forward backtest with long/flat strategy
- `replay.py` — train on CSV prefix, replay rest as local "live" ticks + equity curve
- `visuals.py` — price+MAs, predictions, indicators, equity-curve charts
- `live.py` — train-on-history then stream ticks (falls back to `[SIM]`)
- `screener.py` — stock screener: scan local CSVs for momentum, volume spikes, divergences, squeezes
- `main.py` — CLI orchestrator

## Free-tier strategy: download once, replay locally

The free LSE key throttles live websocket auth, so per-tick API calls don't
scale. Instead, bulk-download the full history to CSV once, then train and
"pretend live" by replaying the local file — zero API calls per tick:

```bash
# 1) Download the entire candle history to data/AAPL_1d.csv (pages the vault
#    in 5000-row chunks; AAPL pulls ~5,700 daily bars back to 2003).
uv run python main.py AAPL --timeframe 1d --download

# 2) Train on 80% of the CSV, replay the trailing 20% tick-by-tick (no API).
uv run python main.py AAPL --timeframe 1d --replay --train-frac 0.8

# ...or pin an absolute training size:
uv run python main.py AAPL --timeframe 1d --replay --train-rows 400
```

### Browsing and downloading stocks

See what's available in the LSE vault catalog (22,000+ instruments):

```bash
# US stocks
uv run python main.py AAPL --catalog stocks
# Crypto (BTC/USD, ETH/USD, etc.)
uv run python main.py BTC/USD --catalog crypto
# Forex pairs, ETFs, commodities, indices...
uv run python main.py EUR/USD --catalog forex
# Everything at once
uv run python main.py AAPL --catalog all
```

Bulk download entire categories for the screener:

```bash
# Grab the first 500 US stocks (daily)
uv run python main.py AAPL --download-all stocks --max-symbols 500 --timeframe 1d

# All crypto pairs
uv run python main.py BTC/USD --download-all crypto --timeframe 1d

# Everything (limited to 200 to avoid rate limits)
uv run python main.py AAPL --download-all all --max-symbols 200 --timeframe 1d
```

Then scan them all:

```bash
uv run python main.py AAPL --screen --top-n 10
```

This is the recommended path for feeding the model thousands of bars on the
free tier. By default `--replay` trains on 80% of the CSV (thousands of bars)
and replays the trailing 20% as live ticks, so the LSTM isn't starved for
training data. `--train-rows` overrides with an absolute count. The replay
keeps an accumulating feature buffer so moving averages, RSI and MACD are
correct at every step.

`--live` still exists for streaming when you have a streaming-enabled key; it
falls back to a labelled `[SIM]` stream if the websocket can't authenticate.

REST downloads and the websocket share one key, but on some free tiers the
websocket auth can be throttled/gated. When `--live` cannot authenticate, it
falls back to a **simulated stream** (clearly labelled `[SIM]`) driven by the
latest real close, so the prediction loop stays demonstrable. Swap in a
streaming-enabled key to get true live ticks.

## Stock screener

Scan your local CSV library for stocks showing unusual activity — momentum,
volume spikes, divergences, Bollinger squeezes. No AI model needed, just
plain technical signals from `features.py`:

```bash
# Scan all local 1d CSVs and rank by composite activity score
uv run python main.py AAPL --screen

# Show top 5
uv run python main.py AAPL --screen --top-n 5

# Scan hourly CSVs instead
uv run python main.py AAPL --screen --timeframe 1h
```

Each symbol gets a composite score and 7 signal flags. Higher score = more
"interesting" — something unusual is happening that's worth a closer look.

**How the signals work:**
- **Mom** — trend strength (z-score of 7/25-day momentum)
- **Vol** — volume surge relative to normal
- **OBVd** — price/volume divergence (price one way, money flow the other)
- **BBsq** — Bollinger squeeze (bands tightening, often precedes a breakout)
- **RSIx** — how far RSI is from neutral 50 (oversold/overbought)
- **VolR** — volatility regime change (calming down or heating up)
- **MACD** — momentum cross strength

## Caveat

This is a baseline, not trading advice. Direction accuracy on raw 1-step crypto
is near coin-flip; the value is the pipeline (data → features → model →
validation → charts), not the alpha.
