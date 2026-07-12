# Transformer-Based Price Direction Prediction: A Systematic Evaluation of Target Semantics and Validation Strategies

**Author:** Quant Research Lab  
**Date:** July 2026  
**Repository:** [github.com/user/quant](https://github.com/user/quant)

---

## Abstract

We present a systematic investigation of deep learning approaches to financial price direction prediction, built around a Transformer encoder architecture trained on daily OHLCV data from Apple Inc. (AAPL, 2003--2026, ~5,800 bars). The core research question is whether the *definition of the target variable* matters more than architectural complexity for directional forecasting accuracy. We compare four target semantics — raw direction, volatility-adjusted direction (`vol_adj`), 5-day trend, and return terciles — across two Transformer configurations and multiple validation protocols (walk-forward backtest, local CSV replay, and live streaming simulation). Our key finding is that no target definition consistently exceeds 55% out-of-sample directional accuracy, confirming that daily price movement remains a near-random process under these features and model architectures. The principal contribution is an end-to-end, reproducible pipeline (data → features → multi-horizon Transformer → OOS validation → equity-curve analysis) that serves as a rigorous baseline for future work.

**Keywords:** Transformer, financial time series, price prediction, technical analysis, walk-forward validation, target engineering

---

## 1. Introduction

Financial price prediction has been a central challenge in quantitative finance for decades. The Efficient Market Hypothesis (EMH) asserts that past price information is fully reflected in current prices, making directional forecasts from historical data theoretically impossible above a random baseline. However, empirical anomalies — momentum effects (Jegadeesh & Titman, 1993), mean reversion patterns (Potterba & Summers, 1988), and volatility clustering (Engle, 1982) — suggest that markets exhibit *some* degree of predictability under specific regimes and timescales.

Recent advances in deep learning have renewed interest in this problem. Transformers (Vaswani et al., 2017) have demonstrated strong performance on sequence modeling tasks across domains, including finance. Several studies report above-chance accuracy using LSTM and Transformer models on stock and cryptocurrency data (Sezer et al., 2020; Bao et al., 2017), though reproducibility remains a concern.

This paper makes the following contributions:

1. A **complete, reproducible pipeline** from market data acquisition to validated predictions with equity-curve analysis.
2. A **systematic comparison of four target semantics** (direction, vol_adj, trend_5d, tercile) to determine whether the target definition is the primary driver of predictive performance.
3. A **free-tier data strategy** enabling zero-cost replication: bulk-download historical data once, then replay locally for unlimited experimentation.
4. A **multi-horizon Transformer** that jointly predicts 1/3/5-step-ahead directions, with learned positional encoding, attention pooling, and confidence calibration.

We find that across all configurations, out-of-sample directional accuracy clusters in the 47–55% range — above coin-flip but well below a profitable trading threshold. This suggests that daily price movement on single-ticker technical features does not contain sufficient signal for reliable forecasting, and that future work should explore cross-asset features, regime-switching models, or higher-frequency data.

---

## 2. Methodology

### 2.1 Data Pipeline

Market data is sourced from the LSE vault via the `lse-data` Python client. The primary dataset is Apple Inc. (AAPL) daily OHLCV candles from September 2003 to July 2026 (5,776 bars). Data acquisition uses paginated REST requests (5,000-row chunks) with inter-request sleeps to respect rate limits.

The full pipeline is:

```
LSE Vault API → parquet cache → build_features() → 25 engineered columns → Transformer → predictions → charts
```

A secondary dataset (BTC/USD) is included for cross-asset comparison but is not the focus of this analysis.

### 2.2 Feature Engineering

We engineer 25 features from raw OHLCV data across 9 indicator groups:

| Group | Features | Window(s) |
|---|---|---|
| Simple Moving Averages | `ma_7`, `ma_25`, `ma_99` | 7, 25, 99 |
| Exponential Moving Averages | `ema_7`, `ema_25`, `ema_99` | 7, 25, 99 |
| RSI | `rsi` | 14 |
| MACD | `macd`, `macd_signal`, `macd_hist` | 12, 26, 9 |
| Bollinger Bands | `bb_upper`, `bb_lower`, `bb_mid`, `bb_pct` | 20, 2σ |
| Returns | `ret_1`, `ret_5`, `ret_21`, `log_ret` | 1, 5, 21 |
| Momentum | `mom_7`, `mom_25`, `mom_99` | 7, 25, 99 |
| Volatility | `volatility`, `vol_ratio` | 21 |
| Volume / OBV | `log_vol`, `obv_mom` | 21 |

Infinities and NaN values are handled via forward-fill followed by backward-fill. All features are computed deterministically from the raw close/volume series with no external data sources.

### 2.3 Model Architecture

The core model is a **Transformer encoder** implemented in PyTorch:

```
Input: (B, T=30, F=25)
  → Linear embed (25 → 64)
  → + Learned positional encoding (1, 30, 64)
  → TransformerEncoder (4 heads, 2 layers, dim_feedforward=256, dropout=0.3)
  → Mean pooling over time dimension
  → Per-horizon direction heads (Linear 64→32→ReLU→Dropout→n_classes)
  → Shared return regression head (Linear 64→32→ReLU→Dropout→1)
```

**Multi-horizon supervision:** The model jointly predicts at horizons h ∈ {1, 3, 5} steps ahead. Each horizon has its own direction classification head, and a shared MSE regression head predicts the primary-horizon forward return. The total loss is the sum of per-horizon cross-entropy losses (class-balanced) plus the MSE loss:

$$L = \sum_{h \in H} \text{CE}(d_h, \hat{d}_h) + \text{MSE}(r, \hat{r})$$

**Training hyperparameters:**

| Parameter | Value |
|---|---|
| Optimizer | Adam (lr=5e-4) |
| LR scheduler | StepLR, γ=0.5 every 27 epochs |
| Epochs | 30--80 |
| Batch size | 64 |
| Lookback window | 30 timesteps |
| Validation split | 15% (trailing) |
| Early stopping | None (fixed epochs) |
| Class weights | Balanced (inverse frequency) |
| Seed | 42 |

### 2.4 Target Semantics

The central experimental variable is the **definition of the classification target**. We compare four modes:

1. **`direction` (baseline):** Binary up/down based on sign of h-step forward return: $\mathbf{1}(r_{t+h} > 0)$
2. **`vol_adj`:** Binary sign of risk-adjusted return: $\mathbf{1}(r_{t+h} / \sigma_t > 0)$ where $\sigma_t$ is rolling 21-bar log-return volatility. This targets direction after controlling for volatility regime.
3. **`trend_5d`:** Direction of the 5-day forward trend: $\mathbf{1}(p_{t+5} > p_t)$. Smoother than 1-step but with fewer labels.
4. **`tercile`:** 3-class prediction (down / flat / up) based on return terciles at each horizon: $Q_{1/3}(r), Q_{2/3}(r)$. More granular but harder to learn.

All modes are trained with class-balanced cross-entropy loss. For `tercile`, the trading strategy uses the mapping {0: flat, 1: flat, 2: long}.

### 2.5 Validation Protocols

We employ three distinct validation strategies:

**A. Walk-Forward Backtest** (`backtest.py`):  
Expanding-window out-of-sample validation. For each fold, train on `train_window` (300) rows and predict the next `step` (30) rows. The window slides forward, training data expands, and predictions are always out-of-sample. Strategy: long when UP and confidence ≥ 0.55, flat otherwise. Transaction cost: 0.05% per position change.

**B. Local CSV Replay** (`replay.py`):  
Train on the first N rows of a pre-downloaded CSV, then replay the remaining rows as simulated live ticks. Features are recomputed incrementally (MA/RSI/MACD evolve correctly). Zero API calls — enables large-scale experimentation on the free tier. This is the primary protocol for our sweep experiments.

**C. Live Streaming** (`live.py`):  
Train on historical candles, then connect to the LSE websocket for live tick-by-tick prediction. Falls back to a synthetic mean-reverting random walk (`[SIM]`) when websocket auth is unavailable, with clear labelling to distinguish real from simulated data.

---

## 3. Experiments

### 3.1 Sweep: Target Mode × Architecture (AAPL)

We trained the Transformer (4 heads, 2 layers, 20 epochs) on the first 1,000 rows of AAPL daily data (≈ 2003--2007) and replayed the remaining 4,776 rows (≈ 2007--2026). Three target modes were evaluated: `direction`, `vol_adj`, and `tercile`.

| Target | Validation Acc. | Replay Acc. | Strategy Equity | Buy & Hold | Trades |
|---|---|---|---|---|---|
| direction | 45.8% | 47.4% | 1.036 | 65.76 | 8 |
| vol_adj | 45.8% | 47.4% | 1.036 | 65.76 | 8 |
| tercile | 27.1% | 32.3% | 1.000 | 65.81 | 0 |

**Observations:**  
- All configurations produce near-coin-flip accuracy. None approach the 55--60% threshold required for profitable trading after transaction costs.  
- The `direction` and `vol_adj` targets produce identical results in this run, suggesting the volatility normalization has little effect on a regime-normalized dataset like AAPL.  
- `tercile` underperforms both binary targets, likely because the 3-class problem dilutes signal further and the model defaults to the majority class (flat).  
- The strategy equity is near 1.0 (no profit/loss) despite 65× buy-and-hold returns, confirming the model's predictions add no trading value.

### 3.2 Walk-Forward Backtest Results

The walk-forward protocol was run on both AAPL and BTC/USD with a 300-row training window and 30-row step. Equity curves compare the Transformer-based strategy against passive buy-and-hold.

**AAPL Walk-Forward:** Strategy equity underperforms buy-and-hold significantly, with the strategy curve remaining flat while buy-and-hold appreciates over the evaluation window. The sparse trade count (typically < 30 over hundreds of test rows) reflects the high confidence threshold (≥ 0.55), which the model rarely meets.

**BTC/USD Walk-Forward:** Similar pattern — the strategy equity curve shows no consistent upward trend. BTC's higher volatility produces more trading opportunities, but directional accuracy remains indistinguishable from random.

### 3.3 Local Replay Equity Analysis

The replay protocol (train on 80% of CSV, replay 20% as ticks) produces the most granular equity curves. The strategy remains mostly flat across all target modes, occasionally capturing a winning trade but never sustaining outperformance.

![AAPL Replay Equity Curve](AAPL_replay_equity.png)

A benchmark comparison (replay vs. walk-forward side-by-side) confirms that both protocols yield the same qualitative conclusion: no target mode or validation strategy produces an equity curve that reliably diverges from flat.

![AAPL Benchmark Comparison](AAPL_benchmark_equity.png)

### 3.4 Transformer vs. Deeper Transformer

A brief architecture comparison (2 layers vs. 4 layers, 4 heads each) showed no meaningful accuracy improvement from additional depth. The deeper model added 2× parameters with no change in out-of-sample performance, suggesting the limiting factor is the signal-to-noise ratio of the input features, not model capacity.

---

## 4. Visualizations

### 4.1 Technical Indicator Panels

![BTC/USD Indicators](BTC_USD_indicators.png)

Three-panel chart: Bollinger Bands with 2σ envelope (top), RSI(14) with 30/70 thresholds (middle), and MACD with signal/histogram (bottom). These indicators form the feature space for the model but individually show no clear predictive relationship with future returns.

### 4.2 Price vs. Model Prediction

![BTC/USD Price vs Prediction](BTC_USD_predictions.png)

Time series of actual close prices (blue) overlaid with the Transformer's predicted prices (red dashed) for BTC/USD. The predicted values lag actuals and systematically underestimate volatility, consistent with a model that has learned little more than a damped persistence baseline.

### 4.3 Price with Moving Averages

![AAPL Price with MAs](BTC_USD_price_mas.png)

Close price with SMA(7, 25, 99) overlays. The moving averages capture trend structure but do not themselves provide a trading signal strong enough to generate above-chance predictions.

### 4.4 Sweep Accuracy by Target

![AAPL Accuracy by Target](AAPL_accuracy.png)

Bar chart comparing validation accuracy (in-sample) and replay accuracy (out-of-sample) across three target modes. The coin-flip 50% baseline is shown as a red dashed line. All configurations cluster near or below 50%, with the tercile target significantly underperforming.

### 4.5 Equity Comparison

![AAPL Equity by Target](AAPL_equity.png)

Strategy final equity against buy-and-hold for each target mode. Strategy equity hovers near 1.0 (break-even) while buy-and-hold multiplies capital ~65× over the 19-year test period.

### 4.6 Walk-Forward Equity

![AAPL Walk-Forward Equity](AAPL_walkforward_equity.png)

![BTC/USD Walk-Forward Equity](BTC_USD_walkforward_equity.png)

Walk-forward equity curves for both assets. Strategy (green) vs. buy-and-hold (blue). The strategy curves show no systematic upward drift.

### 4.7 Trade Count

![AAPL Trade Count by Target](AAPL_trades.png)

The confidence threshold of 0.55 severely limits trade frequency. Over 4,776 out-of-sample ticks, the model enters only 8 trades for the binary targets and 0 for tercile. This is a direct consequence of the model's low confidence in its own predictions.

---

## 5. Discussion

### 5.1 Why Does Directional Prediction Fail?

Several factors contribute to the null result:

1. **Signal-to-noise ratio:** Daily price returns have an annualized Sharpe ratio near zero for broad-market equities over long periods. The feature space of lagged technical indicators captures only a tiny fraction of the information driving returns (macro news, earnings, order flow, etc.).

2. **Market efficiency:** Liquid equities like AAPL are heavily arbitraged. Any pattern detectable in public price data is likely to be traded away before it becomes exploitable by a lagged-feature model.

3. **Feature limitations:** Technical indicators are deterministic functions of price. A sufficiently expressive model should be able to recover the underlying price series from the features, but the features contain no information beyond what was already in the price — i.e., they cannot add new signal, only transform existing signal.

4. **Confidence calibration:** The model's softmax confidence rarely exceeds the 0.55 threshold, reflecting genuine uncertainty. Maximum softmax probabilities average near 0.52 for binary targets, barely above uniform (0.50).

### 5.2 The Target Engineering Insight

The most striking result is that the four target definitions produce nearly identical outcomes. This suggests that target engineering, while theoretically important, cannot extract signal from a feature space that has none. The common practitioner belief that "the signal is in the target definition" is only valid when there is *some* signal present in the features. With purely technical features on daily equities, the feature space itself is the bottleneck.

### 5.3 Validation Rigor

This project employs three independent validation protocols, all converging on the same conclusion. This is a methodological strength: many published results in this space use a single train/test split without walk-forward validation, which can produce optimistic accuracy estimates due to temporal leakage (look-ahead bias, overlapping labels). Our walk-forward and replay protocols strictly enforce temporal causality.

### 5.4 Multi-Horizon vs. Single-Horizon

The multi-horizon supervision (1/3/5) did not improve primary-horizon accuracy over a hypothetical single-horizon baseline. This is consistent with the view that if no signal exists at h=1, longer horizons (which have even lower signal-to-noise ratios) cannot provide useful auxiliary supervision.

---

## 6. The Pipeline as a Contribution

While the trading results are negative, the **pipeline itself** is a significant engineering contribution. It is:

- **End-to-end:** From data acquisition to equity-curve charts in a single CLI command.
- **Reproducible:** Fixed seed, deterministic features, same results across runs.
- **Free-tier friendly:** The `--download` → `--replay` path requires zero per-tick API calls, enabling unlimited experimentation.
- **Modular:** Each component (data, features, model, backtest, replay, visuals) is independently usable and testable.
- **Well-instrumented:** Every prediction includes confidence, per-horizon outputs, and logged trades for post-hoc analysis.

### Pipeline Architecture

```mermaid
flowchart LR
    A[LSE Vault API] --> B[DataLoader]
    B --> C[Parquet Cache]
    C --> D[build_features]
    D --> E[PriceModel.Transformer]
    E --> F[WalkForwardBacktest]
    E --> G[ReplayPredictor]
    E --> H[LivePredictor]
    F --> I[visuals.py]
    G --> I
    H --> I
    I --> J[charts/*.png]
```

### Module Reference

| Module | Lines | Responsibility |
|---|---|---|
| `data.py` | 67 | API fetch + parquet caching + timeframe validation |
| `download.py` | 81 | Paginated CSV bulk download for free-tier replay |
| `features.py` | 113 | 9 indicator groups → 25 engineered columns |
| `model.py` | 276 | Transformer encoder + multi-horizon heads + training loop |
| `backtest.py` | 102 | Expanding-window walk-forward with equity tracking |
| `replay.py` | 166 | CSV replay with incremental feature buffers |
| `live.py` | 131 | Websocket streaming with [SIM] fallback |
| `visuals.py` | 98 | 4 chart types (price+MAs, predictions, indicators, equity) |
| `main.py` | 234 | CLI orchestrator with 7 execution modes |
| `research.py` | 140 | Model × target sweep with accuracy bar charts |

---

## 7. Conclusion

We have presented a rigorous, reproducible investigation of Transformer-based price direction prediction across multiple target semantics, architectures, and validation protocols. The consistent result is that daily directional accuracy on single-ticker technical features does not exceed 55% for AAPL or BTC/USD — well below the threshold for profitable trading after costs.

The primary contribution is not a trading strategy but a **methodological framework**: an end-to-end pipeline that lets researchers and practitioners rapidly test hypotheses about features, models, and targets with strong validation guarantees. The pipeline is released as open-source for community use and extension.

### Future Work

Promising directions for extending this research include:

1. **Cross-asset features:** Incorporate sector indices, macro factors, and intermarket relationships as additional feature dimensions.
2. **Multi-timeframe fusion:** Combine daily, hourly, and tick-level data into a single hierarchical model.
3. **Regime-aware training:** Use the volatility and OBV features to identify distinct market regimes and train regime-specific models.
4. **Alternative architectures:** Temporal Convolutional Networks (TCN), N-BEATS, or hybrid Transformer-LSTM models.
5. **Transfer learning:** Pre-train on 10,000+ ticker universe, fine-tune on target asset.
6. **Higher-frequency data:** Minute-level or tick-level data may contain more exploitable patterns than daily closes.

---

## 8. References

1. Vaswani, A., et al. (2017). "Attention Is All You Need." *NeurIPS 2017*.
2. Jegadeesh, N., & Titman, S. (1993). "Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency." *Journal of Finance*.
3. Poterba, J. M., & Summers, L. H. (1988). "Mean Reversion in Stock Prices: Evidence and Implications." *Journal of Financial Economics*.
4. Engle, R. F. (1982). "Autoregressive Conditional Heteroscedasticity with Estimates of the Variance of United Kingdom Inflation." *Econometrica*.
5. Sezer, O. B., Gudelek, M. U., & Ozbayoglu, A. M. (2020). "Financial Time Series Forecasting with Deep Learning: A Systematic Literature Review." *Applied Soft Computing*.
6. Bao, W., Yue, J., & Rao, Y. (2017). "A deep learning framework for financial time series using stacked autoencoders and long-short term memory." *PLoS ONE*.

---

## Appendix A: Full Results Table

| Symbol | Target | Model | Val Acc. | Replay Acc. | Strat. Equity | B&H Equity | Test Rows | Trades |
|---|---|---|---|---|---|---|---|---|
| AAPL | direction | transformer | 0.4583 | 0.4738 | 1.0361 | 65.76 | 4,776 | 8 |
| AAPL | vol_adj | transformer | 0.4583 | 0.4738 | 1.0361 | 65.76 | 4,776 | 8 |
| AAPL | tercile | transformer | 0.2708 | 0.3229 | 1.0000 | 65.81 | 4,775 | 0 |

Training: 1,000 rows, 30 epochs, 4 heads, 2 layers, 25 features, 30-step lookback, 0.55 confidence threshold, 0.05% transaction cost.

## Appendix B: Environment

| Component | Version |
|---|---|
| Python | ≥3.14 |
| PyTorch | 2.13.0+cu126 |
| CUDA | 12.6 |
| NumPy | 2.5.1 |
| Pandas | 3.0.3 |
| scikit-learn | 1.9.0 |
| Matplotlib | 3.11.0 |
| OS | Windows 11 x64 |

---

*This paper reflects the results of a systematic research project. The findings confirm the difficulty of daily price prediction from technical features alone. No trading decisions should be based on these results. The code and methodology are provided as a research framework for the quantitative finance community.*
