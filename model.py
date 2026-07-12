from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "ma_7", "ma_25", "ma_99",
    "ema_7", "ema_25", "ema_99",
    "mom_7", "mom_25", "mom_99",
    "rsi", "macd", "macd_signal", "macd_hist",
    "bb_upper", "bb_lower", "bb_mid", "bb_pct",
    "ret_1", "ret_5", "ret_21", "log_ret",
    "volatility", "vol_ratio",
    "log_vol", "obv_mom",
]

LOOKBACK = 30  # timesteps fed to the LSTM
DEFAULT_HORIZONS = (1, 3, 5)  # multi-horizon targets

# Target modes:
#   direction -> raw next-step up/down (near coin-flip on daily)
#   vol_adj   -> sign of return normalised by rolling volatility (risk-adjusted)
#   trend_5d  -> direction of the 5-day forward trend
#   tercile   -> return terciles (0=down, 1=flat, 2=up): a 3-class problem
VALID_TARGET_MODES = ("direction", "vol_adj", "trend_5d", "tercile")


def compute_labels(df: pd.DataFrame, horizons=DEFAULT_HORIZONS,
                   target_mode: str = "direction", threshold: float = 0.0):
    """Return (labels_by_horizon, fwd_return_by_horizon) for a target mode.

    `labels_by_horizon[h]` is an int array of class indices (0/1, or 0/1/2 for
    tercile). `fwd_return_by_horizon[h]` is the raw forward return (for the
    regressor / primary target).
    """
    if target_mode not in VALID_TARGET_MODES:
        raise ValueError(f"target_mode must be one of {VALID_TARGET_MODES}")
    close = df["close"]
    labels: dict = {}
    fwd: dict = {}
    for h in horizons:
        r = close.shift(-h) / close - 1.0
        if target_mode == "direction":
            lab = (r > threshold).astype(int)
        elif target_mode == "vol_adj":
            vol_i = df.get("volatility")
            if vol_i is None:
                raise ValueError("vol_adj needs 'volatility' feature (run build_features).")
            adj = r / (vol_i + 1e-9)
            lab = (adj > 0).astype(int)
        elif target_mode == "trend_5d":
            t = 5
            lab = (close.shift(-t) > close).astype(int)
        elif target_mode == "tercile":
            q = r.quantile([1 / 3, 2 / 3])
            lab = pd.cut(r, [-np.inf, q.iloc[0], q.iloc[1], np.inf], labels=[0, 1, 2])
        else:  # pragma: no cover
            raise ValueError(target_mode)
        # Keep as float so trailing NaN (no future label) survives; _make_windows
        # skips those rows. astype(int) would choke on the NaNs.
        labels[h] = lab.astype(float).to_numpy()
        fwd[h] = r.to_numpy(dtype=np.float32)

    n_classes = 3 if target_mode == "tercile" else 2
    return labels, fwd, n_classes


def _make_windows(X: np.ndarray, labels: dict, fwd: np.ndarray,
                  lookback: int, stride: int = 1):
    """Slide a window; label each window with every horizon's class + return."""
    primary = max(labels)
    xs, d_y, r_y = [], [], []
    for i in range(lookback, len(X), stride):
        if np.isnan(fwd[primary][i]):
            continue
        if any(np.isnan(labels[h][i]) for h in labels):
            continue
        xs.append(X[i - lookback:i])
        d_y.append(np.array([labels[h][i] for h in sorted(labels)], dtype=np.int64))
        r_y.append(fwd[primary][i])
    if not xs:
        return None, None, None
    return (np.array(xs, dtype=np.float32),
            np.array(d_y, dtype=np.int64),
            np.array(r_y, dtype=np.float32))


class TransformerNet(nn.Module):
    def __init__(self, n_features: int, n_horizons: int, n_classes: int = 2,
                 hidden: int = 64, n_heads: int = 4, n_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.hidden = hidden
        self.embed = nn.Linear(n_features, hidden)
        self.pos = nn.Parameter(torch.zeros(1, 30, hidden))  # learned positional encoding
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=n_heads, dim_feedforward=hidden * 4,
            dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.dir_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Dropout(dropout),
                          nn.Linear(32, n_classes))
            for _ in range(n_horizons)
        ])
        self.ret_head = nn.Sequential(
            nn.Linear(hidden, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, x):
        # x: (B, T, n_features) -> embed + positional encoding
        x = self.embed(x) + self.pos[:, :x.size(1), :]
        out = self.transformer(x)                 # (B, T, hidden)
        # Attention-pool: mean over the time axis (equally weighted context).
        pooled = out.mean(dim=1)                  # (B, hidden)
        dirs = [head(pooled) for head in self.dir_heads]
        ret = self.ret_head(pooled).squeeze(-1)
        return dirs, ret


def _label_to_direction(target_mode: str, label: int) -> int:
    """Map a predicted class label to a trading direction (1 up, 0 down, -1 hold)."""
    if target_mode == "tercile":
        return {0: 0, 1: -1, 2: 1}.get(int(label), -1)
    return int(label)  # binary: 0/1 already a direction


class PriceModel:
    """Multi-horizon Transformer price model with selectable target semantics.

    A Transformer encoder reads a `LOOKBACK`-length window of engineered
    features (with learned positional encoding) and predicts the class at
    several horizons (1/3/5 steps ahead) plus the primary forward return. The
    `target_mode` changes what "class" means: raw direction, volatility-
    adjusted direction, 5-day trend, or return terciles. Predicting multiple
    horizons jointly gives richer supervision.
    """

    def __init__(self, horizon: int = 1, horizons=DEFAULT_HORIZONS, lookback: int = LOOKBACK,
                 hidden: int = 64, n_heads: int = 4, n_layers: int = 2, epochs: int = 80,
                 batch_size: int = 64, lr: float = 5e-4, class_weight: bool = True,
                 target_mode: str = "direction", device: str | None = None, seed: int = 42):
        self.horizon = horizon
        self.horizons = tuple(sorted(horizons))
        self.lookback = lookback
        self.hidden = hidden
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.class_weight = class_weight
        self.target_mode = target_mode
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed
        self.scaler = StandardScaler()
        self.net = None
        self.metrics: dict = {}
        self.importances: dict = {}

    def _feature_matrix(self, df: pd.DataFrame) -> np.ndarray:
        missing = [c for c in FEATURE_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing features: {missing}. Run build_features() first.")
        return df[FEATURE_COLS].to_numpy(dtype=np.float32)

    def fit(self, df: pd.DataFrame, *, emit_metrics: bool = True):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        X_raw = self._feature_matrix(df)
        labels, fwd, self.n_classes = compute_labels(df, self.horizons, self.target_mode)
        primary = self.horizon if self.horizon in self.horizons else self.horizons[0]

        X = self.scaler.fit_transform(X_raw)
        Xw, dw, rw = _make_windows(X, labels, fwd, self.lookback)
        if Xw is None or len(Xw) < self.batch_size:
            raise ValueError(f"Not enough rows for lookback={self.lookback} windows "
                             f"(got {len(Xw)}).")
        n_features = Xw.shape[2]

        n_val = max(1, int(0.15 * len(Xw)))
        X_tr, X_val = Xw[:-n_val], Xw[-n_val:]
        d_tr, d_val = dw[:-n_val], dw[-n_val:]
        r_tr, r_val = rw[:-n_val], rw[-n_val:]

        self.net = TransformerNet(n_features, len(self.horizons), self.n_classes,
                                   self.hidden, self.n_heads, self.n_layers).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, self.epochs // 3), gamma=0.5)

        # Per-horizon, per-class weights (balance the classes).
        weights = []
        for h in range(len(self.horizons)):
            counts = np.bincount(d_tr[:, h], minlength=self.n_classes)
            w = torch.tensor([(len(d_tr) / (self.n_classes * max(1, c))) if self.class_weight else 1.0
                              for c in counts], dtype=torch.float32).to(self.device)
            weights.append(w)
        criterion_ret = nn.MSELoss()

        Xtr_t = torch.from_numpy(X_tr).to(self.device)
        dtr_t = torch.from_numpy(d_tr).to(self.device)
        rtr_t = torch.from_numpy(r_tr).to(self.device)

        self.net.train()
        for ep in range(self.epochs):
            idx = torch.randperm(len(X_tr))
            for s in range(0, len(X_tr), self.batch_size):
                b = idx[s:s + self.batch_size]
                xb, db, rb = Xtr_t[b], dtr_t[b], rtr_t[b]
                opt.zero_grad()
                dirs_out, r_out = self.net(xb)
                loss = criterion_ret(r_out, rb)
                for h, d_out in enumerate(dirs_out):
                    loss = loss + nn.functional.cross_entropy(d_out, db[:, h], weight=weights[h])
                loss.backward()
                opt.step()
            sched.step()

        if emit_metrics:
            self.net.eval()
            with torch.no_grad():
                d_val_out, r_val_out = self.net(torch.from_numpy(X_val).to(self.device))
                primary_idx = self.horizons.index(primary)
                d_pred = d_val_out[primary_idx].argmax(1).cpu().numpy()
                r_pred = r_val_out.cpu().numpy()
                d_true = d_val[:, primary_idx]
            self.metrics = {
                "direction_accuracy": float(accuracy_score(d_true, d_pred)),
                "return_mae": float(mean_absolute_error(r_val, r_pred)),
                "return_r2": float(r2_score(r_val, r_pred)) if np.std(r_val) > 0 else 0.0,
            }
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict for every row, returning per-horizon class labels + returns.
        `pred_label`/`pred_direction` use the primary horizon; per-horizon
        columns are also attached."""
        if self.net is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        X_raw = self._feature_matrix(df)
        X = self.scaler.transform(X_raw)
        n = len(X)

        out_label_primary, out_ret, out_conf = [], [], []
        per_horizon_label, per_horizon_ret = {h: [] for h in self.horizons}, {h: [] for h in self.horizons}
        idxs = []
        self.net.eval()
        with torch.no_grad():
            for i in range(self.lookback, n):
                xb = torch.from_numpy(X[i - self.lookback:i][None]).to(self.device)
                dirs_out, r_out = self.net(xb)
                probs_list = [torch.softmax(d, 1).cpu().numpy()[0] for d in dirs_out]
                ret_val = float(r_out.cpu().numpy()[0])
                labels_int = [int(p.argmax()) for p in probs_list]
                primary_idx = self.horizons.index(self.horizon) if self.horizon in self.horizons else 0
                out_label_primary.append(labels_int[primary_idx])
                out_ret.append(ret_val)
                out_conf.append(float(probs_list[primary_idx].max()))
                for h, lab in zip(self.horizons, labels_int):
                    per_horizon_label[h].append(lab)
                    per_horizon_ret[h].append(ret_val)
                idxs.append(i)

        res = df.iloc[idxs][["timestamp", "close"]].copy().reset_index(drop=True)
        res["pred_label"] = out_label_primary
        res["pred_direction"] = [_label_to_direction(self.target_mode, l) for l in out_label_primary]
        res["pred_return"] = out_ret
        res["pred_price"] = res["close"] * (1 + res["pred_return"])
        res["pred_confidence"] = out_conf
        for h in self.horizons:
            if h != self.horizon:
                res[f"pred_label_h{h}"] = per_horizon_label[h]
                res[f"pred_return_h{h}"] = per_horizon_ret[h]
        return res
