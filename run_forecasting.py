#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Forecasting Daily Electricity Load using Machine Learning Approaches:
Case Study in Indonesia

Design goals:
  A1  exact data accounting: 365 -> 273 train / 92 test -> 92 forecast samples
  A2  explicit, replicable fractal -> architecture decision rule (thresholds)
  A3/A5 one canonical pipeline => one canonical set of numbers
  A4  ablation isolating the fractal contribution (A -> D)
  A6  hyperparameter tuning with TimeSeriesSplit CV for every model
  A7  inference-only timing, measured consistently
  A8  leakage-free: Hurst/FD computed on the TRAINING window only
  B2  scaling explicitly: log1p + MinMaxScaler fit on train only
  B3  repeated runs (multiple seeds) => mean +/- SD
  B4  95% confidence intervals (t-distribution) for every metric
  B5  pairwise Nemenyi table + critical-difference diagram
  B6  positioning: fractal-informed model selection (ablation as evidence)

Stages ( --stage ):
  data | tune | tune_nn | final | stats | figures | all
"""

import argparse
import json
import random
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Runtime paths / input schema (configured by CLI; no import-time I/O)
# ----------------------------------------------------------------------------
DATA_PATH = None
RESULTS_DIR = None
FIGURES_DIR = None
DATE_COLUMN = None
TARGET_COLUMN = None
SHEET_NAME = 0

TEST_RATIO = 0.75
LAG_GRID = [7, 10, 14, 21]        # candidate lag windows (tuned, A6)
LR_GRID = [1e-3, 5e-4]            # candidate learning rates (tuned, A6)
DROPOUT_GRID = [0.0, 0.2, 0.3]    # candidate dropout rates (tuned, A6)
NN_EPOCHS_CV = 600                # epoch ceiling inside CV (matches final runs)
NN_PATIENCE_CV = 40               # patience inside CV folds (lr/dropout stage)
PATIENCE_GRID = [25, 45, 80]      # candidate early-stopping patience (tuned)
FINAL_MAX_EPOCHS = 600            # epoch ceiling for the final runs
FINAL_SEEDS = 10                  # repeated runs for neural models (B3)
ABLATION_SEEDS = 3                # seeds for ablation variants A/B/C
CV_SPLITS_TREE = 5
CV_SPLITS_NN = 3
LB_LAG = 10                       # Ljung-Box lag
ALPHA = 0.05

MODELS_ALL = ["ARIMA", "LSTM", "XGBoost", "GRU", "GRU+Fractal"]

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except Exception:
        pass


def load_daily():
    """Load and validate a chronological daily series from CSV or XLSX."""
    if DATA_PATH is None:
        raise ValueError("input path is not configured")
    suffix = DATA_PATH.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(DATA_PATH)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(DATA_PATH, sheet_name=SHEET_NAME)
    else:
        raise ValueError("input must be a CSV, XLSX, or XLS file")
    missing = [c for c in (DATE_COLUMN, TARGET_COLUMN) if c not in df.columns]
    if missing:
        raise ValueError(f"missing required column(s): {', '.join(missing)}")
    if len(df) < 40:
        raise ValueError("at least 40 daily observations are required")
    dates = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    values = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    if dates.isna().any():
        raise ValueError("date column contains missing or invalid dates")
    if values.isna().any() or not np.isfinite(values).all():
        raise ValueError("target column contains missing or non-finite values")
    if (values <= 0).any():
        raise ValueError("target values must be positive because MAPE is used")
    if dates.duplicated().any():
        raise ValueError("date column contains duplicate dates")
    if not dates.is_monotonic_increasing:
        raise ValueError("rows must be sorted by ascending date")
    if not dates.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("date column must be a complete daily sequence")
    out = df.copy()
    out["recdate"] = dates
    out["average_daily"] = values.astype(float)
    return out, out["average_daily"]


def split_bounds(n: int):
    train_size = int(n * TEST_RATIO)          # 273
    return train_size, n - train_size          # (273, 92)


# ----------------------------------------------------------------------------
# Fractal measures -- TRAINING WINDOW ONLY (A8, leakage-free)
# ----------------------------------------------------------------------------

def hurst_rs(ts, min_n=8, max_n=None):
    """Classical rescaled-range (R/S) Hurst exponent."""
    ts = np.asarray(ts, dtype=float)
    N = len(ts)
    if max_n is None:
        max_n = max(min_n, N // 4)
    ns, rs = [], []
    for n in range(min_n, max_n + 1):
        vals = []
        for start in range(0, N - n + 1, n):
            seg = ts[start:start + n]
            s = seg.std(ddof=1)
            if s <= 0:
                continue
            yy = np.cumsum(seg - seg.mean())
            vals.append((yy.max() - yy.min()) / s)
        if vals:
            ns.append(n)
            rs.append(np.mean(vals))
    if len(ns) < 3:
        raise ValueError("not enough subseries lengths for R/S regression")
    return float(np.polyfit(np.log(ns), np.log(rs), 1)[0])


def higuchi_fd(x, kmax=10):
    """Higuchi fractal dimension D, corrected implementation.

    Standard construction of k curves (Higuchi 1988):
        L(k) = sum_{m=1..k} [ (N-1) / (k^2 * n_m) * sum_i |x_{m+i k} - x_{m+(i-1) k}| ]
        L(k) ~ k^(1 - D)   =>   D = 1 - slope(log L vs log k)

    Sanity checks (synthetic, N=273, kmax=10): white noise 1.98 (expect ~2),
    random walk 1.57 (expect ~1.5), smooth sinusoid 1.10 (expect ~1).

    NOTE: the legacy implementation shipped with the original program returned
    ~0.06 for this dataset (an invalid fractal dimension, which must lie in
    [1, 2]); it is not used anywhere in this pipeline.
    """
    x = np.asarray(x, dtype=float)
    N = len(x)
    L = np.zeros(kmax)
    for k in range(1, kmax + 1):
        Lk = 0.0
        for m in range(1, k + 1):
            n = int(np.floor((N - m) / k))
            Lmk = 0.0
            if n > 0:
                for i in range(n):
                    Lmk += abs(x[m + i * k - 1] - x[m + (i + 1) * k - 1])
                Lmk *= (N - 1) / (n * k)
            Lk += Lmk
        L[k - 1] = Lk / k
    keep = L > 0
    slope = np.polyfit(np.log(np.arange(1, kmax + 1)[keep]),
                       np.log(L[keep]), 1)[0]
    return float(1.0 - slope)


# A2: explicit, replicable decision rule -------------------------------
FD_HIGH = 1.6        # Higuchi FD above this => high complexity (mid of [1, 2])
H_PERSISTENT = 0.7   # Hurst above this      => strong persistence
H_MODERATE = 0.6     # Hurst above this      => moderate-high persistence
H_ANTI = 0.4         # Hurst below this      => anti-persistence


def fractal_arch_rule(hurst: float, fd: float):
    """Replicable rule: fractal measures -> GRU configuration.

    Partition of the (H, FD) plane into four disjoint branches (total rule):
      1. H > 0.7 (strong persistence) OR FD > 1.6 (high complexity)
            -> deep stacked GRU 256-128-64
      2. H > 0.6 (moderate-high persistence)
            -> stacked GRU 128-64
      3. H < 0.4 (anti-persistence / mean reversion)
            -> single GRU 32 (reduced capacity)
      4. otherwise (0.4 <= H <= 0.6, moderate)
            -> single GRU 64
    The thresholds are the conventional Hurst interpretation bands
    (0.4 / 0.5 / 0.7) and the midpoint of the FD range [1, 2]; network
    capacity grows monotonically with the persistence/complexity of the
    training series.

    Returns (n_layers, units_list, branch_name).
    """
    if hurst > H_PERSISTENT or fd > FD_HIGH:
        return 3, [256, 128, 64], (
            "H > 0.7 or FD > 1.6 (high persistence / high complexity): "
            "deep stacked 256-128-64")
    if hurst > H_MODERATE:
        return 2, [128, 64], "0.6 < H <= 0.7 (moderate persistence): stacked 128-64"
    if hurst < H_ANTI:
        return 1, [32], "H < 0.4 (anti-persistence): single 32"
    return 1, [64], "0.4 <= H <= 0.6 (moderate): single 64"


# ----------------------------------------------------------------------------
# Features (B2: every transform fit on TRAIN only)
# ----------------------------------------------------------------------------

NN_BASE_CHANNELS = ["value", "dow_sin", "dow_cos", "roll7_mean", "roll7_std",
                    "t_dow_sin", "t_dow_cos"]          # 7 channels
NN_FRACTAL_CHANNELS = NN_BASE_CHANNELS + ["hurst", "fd"]  # 9 channels


class FeatureBuilder:
    """Per-day feature matrix. All transforms use information available <= t-1.

    value        : log1p(load), MinMaxScaler fit on TRAIN rows only
    calendar     : day-of-week of the step and (broadcast) of the target day
    rolling      : 7-day mean/std of the log series, computed up to t-1
    fractal      : Hurst & Higuchi FD of the TRAINING window only (A8)
    """

    def __init__(self, y: pd.Series, dates: pd.Series, train_size: int,
                 lags: int, hurst: float, fd: float):
        self.lags = lags
        self.n = len(y)
        self.train_size = train_size
        self.hurst = hurst
        self.fd = fd
        self.raw = y.to_numpy(dtype=float)

        logv = np.log1p(self.raw)
        dow = dates.dt.dayofweek.to_numpy()          # 0=Mon .. 6=Sun

        s = pd.Series(logv)
        roll_m = s.rolling(7).mean().shift(1).to_numpy()
        roll_s = s.rolling(7).std().shift(1).to_numpy()

        Z = pd.DataFrame({
            "value": logv,
            "dow_sin": np.sin(2 * np.pi * dow / 7),
            "dow_cos": np.cos(2 * np.pi * dow / 7),
            "roll7_mean": roll_m,
            "roll7_std": roll_s,
            "hurst": np.full(self.n, hurst),
            "fd": np.full(self.n, fd),
        })
        self.t_dow_sin = np.sin(2 * np.pi * dow / 7)
        self.t_dow_cos = np.cos(2 * np.pi * dow / 7)

        # fit per-column min/max on TRAIN rows only
        tr = Z.iloc[:train_size]
        self.mins, self.maxs = {}, {}
        for c in Z.columns:
            lo, hi = float(tr[c].min()), float(tr[c].max())
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                lo, hi = float(np.nanmin(Z[c])), float(np.nanmax(Z[c]))
                if hi <= lo:
                    hi = lo + 1.0
            self.mins[c], self.maxs[c] = lo, hi
        self.Z = (Z - pd.Series(self.mins)) / (pd.Series(self.maxs) -
                                               pd.Series(self.mins))
        # first rolling rows are undefined; they are never used as inputs
        # because training windows start at index >= lags + 7
        self.Z = self.Z.fillna(0.5)
        self.t_dow_sin_s = self._scale(self.t_dow_sin, "dow_sin")
        self.t_dow_cos_s = self._scale(self.t_dow_cos, "dow_cos")

    def _scale(self, arr, col):
        lo, hi = self.mins[col], self.maxs[col]
        return (np.asarray(arr) - lo) / (hi - lo)

    def train_start(self):
        """First target day whose full lag window has defined channels."""
        return self.lags + 7

    def sequences(self, idx_list, with_fractal: bool):
        """X (scaled), y_scaled, y_raw, ids for the given target days."""
        cols = [c for c in self.Z.columns
                if with_fractal or c not in ("hurst", "fd")]
        mat = self.Z[cols].to_numpy()
        v = self.Z["value"].to_numpy()
        lo, hi = self.mins["value"], self.maxs["value"]
        X, ys, yr, ids = [], [], [], []
        L = self.lags
        for i in idx_list:
            if i - L < 0:
                continue
            win = mat[i - L:i]
            cal = np.column_stack([np.full(L, self.t_dow_sin_s[i]),
                                   np.full(L, self.t_dow_cos_s[i])])
            X.append(np.hstack([win, cal]))
            ys.append(v[i])
            yr.append(np.expm1(v[i] * (hi - lo) + lo))
            ids.append(i)
        return (np.asarray(X, dtype="float32"), np.asarray(ys),
                np.asarray(yr), ids)

    def inverse_value(self, v_scaled):
        lo, hi = self.mins["value"], self.maxs["value"]
        return np.expm1(np.asarray(v_scaled) * (hi - lo) + lo)

    def tree_matrix(self, idx_list):
        """Flattened lag window of log-scaled load + rolling + target calendar."""
        v = self.Z["value"].to_numpy()
        rm = self.Z["roll7_mean"].to_numpy()
        rs = self.Z["roll7_std"].to_numpy()
        L = self.lags
        X, yr, ids = [], [], []
        for i in idx_list:
            if i - L < 0:
                continue
            feats = list(v[i - L:i]) + [rm[i - 1], rs[i - 1],
                                        self.t_dow_sin_s[i], self.t_dow_cos_s[i]]
            X.append(feats)
            yr.append(self.raw[i])
            ids.append(i)
        return np.asarray(X, dtype=float), np.asarray(yr), ids


def make_feature_builder(y, dates, train_size, lags, hurst, fd):
    return FeatureBuilder(y, dates, train_size, lags, hurst, fd)


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------

def eval_forecast(y_true, y_pred, t_infer=None):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    y_true = np.asarray(y_true, float).ravel()
    y_pred = np.asarray(y_pred, float).ravel()
    out = {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MAPE": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }
    if t_infer is not None:
        out["infer_s"] = t_infer
    return out


# ----------------------------------------------------------------------------
# ARIMA
# ----------------------------------------------------------------------------

def tune_arima(y, train_size):
    """AIC grid on the training window (documents the selection process)."""
    from statsmodels.tsa.arima.model import ARIMA
    train = y.iloc[:train_size]
    orders = [(6, 0, 4), (5, 0, 5), (7, 0, 3), (4, 0, 4), (5, 1, 4),
              (3, 1, 3), (2, 1, 2), (6, 1, 4), (8, 0, 4), (1, 1, 1)]
    rows, best = [], None
    for o in orders:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = ARIMA(train, order=o).fit()
            rows.append({"order": str(o), "AIC": float(res.aic)})
            if best is None or res.aic < best[1]:
                best = (o, float(res.aic))
        except Exception:
            continue
    pd.DataFrame(rows).to_excel(RESULTS_DIR / "tuning_arima.xlsx", index=False)
    return best[0]


def run_arima(y, train_size, test_size, order):
    from statsmodels.tsa.arima.model import ARIMA
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = time.perf_counter()
        fit = ARIMA(y.iloc[:train_size], order=order).fit()
        train_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    fc = np.asarray(fit.forecast(steps=test_size), dtype=float)
    infer_s = time.perf_counter() - t0
    return fc, infer_s, train_s


# ----------------------------------------------------------------------------
# XGBoost
# ----------------------------------------------------------------------------

def run_xgb(X_tr, y_tr, X_te, params, seed):
    import xgboost as xgb
    model = xgb.XGBRegressor(**params, random_state=seed,
                             objective="reg:squarederror", n_jobs=-1)
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    train_s = time.perf_counter() - t0
    _ = model.predict(X_te[:1])
    t0 = time.perf_counter()
    for _ in range(5):
        pred = model.predict(X_te)
    infer_s = (time.perf_counter() - t0) / 5
    return pred, infer_s, train_s


def tune_xgb(X, y, seed=42):
    """Random search over a documented grid with TimeSeriesSplit CV."""
    from sklearn.model_selection import TimeSeriesSplit
    from xgboost import XGBRegressor
    from sklearn.metrics import mean_squared_error
    rng = np.random.RandomState(seed)
    grid = {"max_depth": [3, 4, 5, 6],
            "n_estimators": [300, 500, 800],
            "learning_rate": [0.03, 0.05, 0.08],
            "subsample": [0.8],
            "colsample_bytree": [0.8]}
    combos = [{k: v[rng.randint(len(v))] for k, v in grid.items()}
              for _ in range(12)]
    combos.append({"max_depth": 6, "n_estimators": 300, "learning_rate": 0.05,
                   "subsample": 0.8, "colsample_bytree": 0.8})  # original setting
    tscv = TimeSeriesSplit(n_splits=CV_SPLITS_TREE)
    rows, best = [], None
    for j, p in enumerate(combos):
        scores = []
        for tr_i, va_i in tscv.split(X):
            m = XGBRegressor(**p, random_state=seed,
                             objective="reg:squarederror", n_jobs=-1)
            m.fit(X[tr_i], y[tr_i])
            scores.append(np.sqrt(mean_squared_error(
                y[va_i], m.predict(X[va_i]))))
        row = {"combo": j, **p, "cv_rmse_mean": float(np.mean(scores)),
               "cv_rmse_std": float(np.std(scores))}
        rows.append(row)
        if best is None or row["cv_rmse_mean"] < best[1]:
            best = (p, row["cv_rmse_mean"])
    pd.DataFrame(rows).to_excel(RESULTS_DIR / "tuning_xgb.xlsx", index=False)
    return best[0]


# ----------------------------------------------------------------------------
# Neural models
# ----------------------------------------------------------------------------

def build_nn(kind, lags, n_feat, units=None, lr=1e-3, arch_units=None,
             dropout=0.0):
    """kind: 'lstm' | 'gru' | 'gru_fractal' (stacked, rule-based)."""
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout
    from tensorflow.keras.optimizers import Adam

    model = Sequential()
    if kind == "lstm":
        model.add(LSTM(units, activation="relu",
                       input_shape=(lags, n_feat)))
        if dropout:
            model.add(Dropout(dropout))
    elif kind == "gru":
        model.add(GRU(units, activation="tanh", input_shape=(lags, n_feat)))
        if dropout:
            model.add(Dropout(dropout))
    elif kind == "gru_fractal":
        for k, u in enumerate(arch_units):
            kw = {"input_shape": (lags, n_feat)} if k == 0 else {}
            model.add(GRU(u, activation="tanh",
                          return_sequences=(k < len(arch_units) - 1), **kw))
            if dropout:
                model.add(Dropout(dropout))
    model.add(Dense(1))
    model.compile(optimizer=Adam(learning_rate=lr), loss="mse")
    return model


def train_nn(model, X_tr, y_tr, epochs, seed, val_frac=0.15, patience=25,
             verbose=0):
    """CV helper: early stopping inside a CV fold (fold-tail validation)."""
    from tensorflow.keras.callbacks import EarlyStopping
    set_seeds(seed)
    n = len(X_tr)
    n_val = max(1, int(n * val_frac))
    Xv, yv = X_tr[-n_val:], y_tr[-n_val:]
    Xf, yf = X_tr[:-n_val], y_tr[:-n_val]
    es = EarlyStopping(monitor="val_loss", patience=patience,
                       restore_best_weights=True)
    t0 = time.perf_counter()
    hist = model.fit(Xf, yf, validation_data=(Xv, yv), epochs=epochs,
                     batch_size=32, callbacks=[es], verbose=verbose)
    return (model, time.perf_counter() - t0, len(hist.history["loss"]),
            int(np.argmin(hist.history["val_loss"])) + 1)


def train_nn_fixed(model, X_tr, y_tr, epochs, seed, batch_size=32,
                   verbose=0):
    """Final-run protocol: train for a CV-selected number of epochs on the
    full training window, without a (noisy) internal validation split.

    The epoch budget is selected by time-series CV (median best epoch of the
    winning hyper-parameter configuration), so no test data is involved.
    """
    set_seeds(seed)
    t0 = time.perf_counter()
    hist = model.fit(X_tr, y_tr, epochs=epochs, batch_size=batch_size,
                     shuffle=True, verbose=verbose)
    return model, time.perf_counter() - t0, len(hist.history["loss"])


def nn_infer(model, X_te):
    _ = model.predict(X_te[:1], verbose=0)
    t0 = time.perf_counter()
    for _ in range(5):
        pred = model.predict(X_te, verbose=0)
    return pred.ravel(), (time.perf_counter() - t0) / 5


def cv_rmse_nn(kind, y, dates, train_size, lags, hurst, fd, arch_units, lr,
               splits=CV_SPLITS_NN, epochs=120, patience=12, dropout=0.0):
    """TimeSeriesSplit CV; returns (CV RMSE in MW, median best epoch)."""
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import mean_squared_error
    fb = make_feature_builder(y, dates, train_size, lags, hurst, fd)
    start = fb.train_start()
    X, ys, _, _ = fb.sequences(list(range(start, train_size)),
                               with_fractal=(kind == "gru_fractal"))
    scores, best_eps = [], []
    for k, (tr_i, va_i) in enumerate(TimeSeriesSplit(n_splits=splits).split(X)):
        set_seeds(1000 + k)
        if kind == "lstm":
            m = build_nn("lstm", lags, X.shape[2], units=50, lr=lr,
                         dropout=dropout)
        elif kind == "gru":
            m = build_nn("gru", lags, X.shape[2], units=64, lr=lr,
                         dropout=dropout)
        else:
            m = build_nn("gru_fractal", lags, X.shape[2], lr=lr,
                         arch_units=arch_units, dropout=dropout)
        m, _, ep, be = train_nn(m, X[tr_i], ys[tr_i], epochs=epochs,
                                seed=1000 + k, patience=patience, verbose=0)
        best_eps.append(be)
        pr = m.predict(X[va_i], verbose=0).ravel()
        scores.append(np.sqrt(mean_squared_error(
            fb.inverse_value(ys[va_i]), fb.inverse_value(pr))))
    return float(np.mean(scores)), float(np.median(best_eps))


# ----------------------------------------------------------------------------
# STAGE: data
# ----------------------------------------------------------------------------

def stage_data():
    df, y = load_daily()
    train_size, test_size = split_bounds(len(y))
    tr_dates = df["recdate"].iloc[:train_size]
    te_dates = df["recdate"].iloc[train_size:]

    # leakage-free fractal measures: TRAINING window only
    h_train = hurst_rs(y.iloc[:train_size].to_numpy())
    fd_train = higuchi_fd(y.iloc[:train_size].to_numpy())
    # legacy values (whole year) kept only for disclosure of the old leaky run
    h_full = hurst_rs(y.to_numpy())
    fd_full = higuchi_fd(y.to_numpy())

    layers, units, branch = fractal_arch_rule(h_train, fd_train)

    accounting = {
        "total_days": len(y),
        "date_range": f"{df['recdate'].min().date()} .. {df['recdate'].max().date()}",
        "missing_values": int(y.isna().sum()),
        "train_days": int(train_size),
        "train_range": f"{tr_dates.min().date()} .. {tr_dates.max().date()}",
        "test_days": int(test_size),
        "test_range": f"{te_dates.min().date()} .. {te_dates.max().date()}",
        "lag_window": "tuned in [7, 10, 14, 21]; see tuning_lag.xlsx",
        "test_forecast_samples": int(test_size),
        "note": ("test sequences reuse the last `lag` training days as context, "
                 "so the 92 test days yield exactly 92 forecast samples "
                 "(one per test day); no test sample is dropped"),
    }
    fract = {
        "hurst_train_only": round(h_train, 4),
        "fd_train_only": round(fd_train, 4),
        "hurst_full_series_legacy_leaky": round(h_full, 4),
        "fd_full_series_legacy_leaky": round(fd_full, 4),
        "rule_branch": branch,
        "selected_layers": layers,
        "selected_units": "-".join(map(str, units)),
        "thresholds": {"FD_high": FD_HIGH, "H_persistent": H_PERSISTENT,
                       "H_moderate": H_MODERATE, "H_anti": H_ANTI},
        "computed_from": "training window only (273 days, before any test use)",
    }
    (RESULTS_DIR / "data_accounting.json").write_text(
        json.dumps(accounting, indent=2))
    (RESULTS_DIR / "fractal_metrics.json").write_text(
        json.dumps(fract, indent=2))
    pd.DataFrame([accounting]).to_excel(RESULTS_DIR / "data_accounting.xlsx",
                                        index=False)
    pd.DataFrame([fract]).to_excel(RESULTS_DIR / "fractal_metrics.xlsx",
                                   index=False)
    print("[data] accounting:", json.dumps(accounting, indent=2))
    print("[data] fractal   :", json.dumps(fract, indent=2))


# ----------------------------------------------------------------------------
# STAGE: tune
# ----------------------------------------------------------------------------

def stage_tune():
    df, y = load_daily()
    dates = df["recdate"]
    train_size, _ = split_bounds(len(y))
    h = hurst_rs(y.iloc[:train_size].to_numpy())
    fd = higuchi_fd(y.iloc[:train_size].to_numpy())
    _, arch_units, _ = fractal_arch_rule(h, fd)

    # ---- ARIMA order ------------------------------------------------------
    best_order = tune_arima(y, train_size)
    print("[tune] ARIMA order (min AIC on train):", best_order)

    # ---- lag sweep: XGBoost proxy + proposed model (GRU+Fractal) ----------
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import mean_squared_error
    from xgboost import XGBRegressor
    lag_rows = []
    for L in LAG_GRID:
        fb = make_feature_builder(y, dates, train_size, L, h, fd)
        X, yr, _ = fb.tree_matrix(list(range(fb.train_start(), train_size)))
        sc = []
        for tr_i, va_i in TimeSeriesSplit(n_splits=CV_SPLITS_TREE).split(X):
            m = XGBRegressor(max_depth=5, n_estimators=300, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             random_state=42, objective="reg:squarederror",
                             n_jobs=-1)
            m.fit(X[tr_i], yr[tr_i])
            sc.append(np.sqrt(mean_squared_error(yr[va_i], m.predict(X[va_i]))))
        cv_xgb = float(np.mean(sc))
        cv_gf, _ = cv_rmse_nn("gru_fractal", y, dates, train_size, L, h, fd,
                              arch_units, lr=1e-3, splits=2, epochs=100,
                              patience=10)
        lag_rows.append({"lag": L, "xgb_cv_rmse": cv_xgb,
                         "gru_fractal_cv_rmse": cv_gf})
        print(f"[tune] lag {L}: xgb={cv_xgb:.1f} gru_fractal={cv_gf:.1f}")
    lag_df = pd.DataFrame(lag_rows)
    # normalise both columns and pick the lag with the lowest mean rank
    lag_df["rank_xgb"] = lag_df["xgb_cv_rmse"].rank()
    lag_df["rank_gf"] = lag_df["gru_fractal_cv_rmse"].rank()
    lag_df["mean_rank"] = lag_df[["rank_xgb", "rank_gf"]].mean(axis=1)
    lag_df = lag_df.sort_values("mean_rank")
    best_lag = int(lag_df.iloc[0]["lag"])
    lag_df.to_excel(RESULTS_DIR / "tuning_lag.xlsx", index=False)
    print("[tune] best lag:", best_lag)

    # ---- XGBoost hyperparameters (chosen lag) -----------------------------
    fb = make_feature_builder(y, dates, train_size, best_lag, h, fd)
    X, yr, _ = fb.tree_matrix(list(range(fb.train_start(), train_size)))
    xgb_params = tune_xgb(X, yr)
    print("[tune] XGBoost params:", xgb_params)

    # ---- neural hyper-parameters (chosen lag, TimeSeriesSplit CV) ---------
    # lr and dropout are selected by CV (patience fixed at NN_PATIENCE_CV);
    # the early-stopping patience is then selected per model from
    # PATIENCE_GRID by CV with the winning lr/dropout (no test data involved).
    lr_rows, pat_rows = [], []
    best_cfg = {}
    for name, kind in [("LSTM", "lstm"), ("GRU", "gru"),
                       ("GRU+Fractal", "gru_fractal")]:
        best = None
        for lr in LR_GRID:
            for do in DROPOUT_GRID:
                cv, med_ep = cv_rmse_nn(
                    kind, y, dates, train_size, best_lag, h, fd, arch_units,
                    lr=lr, dropout=do, epochs=NN_EPOCHS_CV,
                    patience=NN_PATIENCE_CV)
                row = {"model": name, "lr": lr, "dropout": do,
                       "cv_rmse_mean": cv, "cv_median_best_epoch": med_ep}
                lr_rows.append(row)
                print(f"[tune] {name} lr={lr} dropout={do} -> CV RMSE {cv:.2f}"
                      f" (CV median best epoch {med_ep:.0f})")
                if best is None or cv < best["cv_rmse_mean"]:
                    best = row
        best_pat, best_pat_cv = None, None
        for pat in PATIENCE_GRID:
            cv, med_ep = cv_rmse_nn(
                kind, y, dates, train_size, best_lag, h, fd, arch_units,
                lr=best["lr"], dropout=best["dropout"], epochs=NN_EPOCHS_CV,
                patience=pat)
            pat_rows.append({"model": name, "patience": pat,
                             "cv_rmse_mean": cv,
                             "cv_median_best_epoch": med_ep})
            print(f"[tune] {name} patience={pat} -> CV RMSE {cv:.2f}")
            if best_pat is None or cv < best_pat_cv:
                best_pat, best_pat_cv = pat, cv
        best["patience"] = best_pat
        best["cv_rmse_patience"] = best_pat_cv
        best_cfg[name] = best
        print(f"[tune] {name} winner lr={best['lr']} dropout="
              f"{best['dropout']} patience={best_pat} (CV {best_pat_cv:.2f})")
    with pd.ExcelWriter(RESULTS_DIR / "tuning_nn.xlsx") as xw:
        pd.DataFrame(lr_rows).to_excel(xw, sheet_name="LR_Dropout", index=False)
        pd.DataFrame(pat_rows).to_excel(xw, sheet_name="Patience", index=False)

    best_params = {
        "arima_order": list(best_order),
        "lag": best_lag,
        "xgb": xgb_params,
        "nn": {k: {"lr": v["lr"], "dropout": v["dropout"],
                   "cv_rmse": v["cv_rmse_mean"],
                   "patience": int(v["patience"]),
                   "cv_rmse_patience": v["cv_rmse_patience"]}
               for k, v in best_cfg.items()},
        "arch_units_rule": arch_units,
        "grid": {"lags": LAG_GRID, "lr": LR_GRID, "dropout": DROPOUT_GRID,
                 "patience": PATIENCE_GRID,
                 "xgb_max_depth": [3, 4, 5, 6],
                 "xgb_n_estimators": [300, 500, 800],
                 "xgb_learning_rate": [0.03, 0.05, 0.08],
                 "cv": "TimeSeriesSplit (5 folds trees / 3 folds neural)",
                 "final_training": (f"early stopping on a chronological "
                                    f"validation tail (15% of the training "
                                    f"window), patience in {PATIENCE_GRID} "
                                    f"selected per model by CV RMSE; max "
                                    f"{FINAL_MAX_EPOCHS} epochs, restore "
                                    f"best weights")},
    }
    (RESULTS_DIR / "best_params.json").write_text(
        json.dumps(best_params, indent=2, default=float))
    print("[tune] saved", RESULTS_DIR / "best_params.json")


def determine_epoch_budget(kind, y, dates, train_size, lags, hurst, fd,
                           arch_units, lr, dropout, seeds=5, val_frac=0.15,
                           max_epochs=400, patience=40):
    """Deterministic training-length selection for the final runs.

    A chronological validation tail (the last `val_frac` of the training
    window) is held out, early stopping locates the best epoch for `seeds`
    independent initialisations, and the median best epoch becomes the fixed
    training budget of the final runs. No test data is involved.
    """
    fb = make_feature_builder(y, dates, train_size, lags, hurst, fd)
    X, ys, _, _ = fb.sequences(list(range(fb.train_start(), train_size)),
                               with_fractal=(kind == "gru_fractal"))
    best_eps = []
    for s in range(seeds):
        set_seeds(s)
        if kind == "lstm":
            m = build_nn("lstm", lags, X.shape[2], units=50, lr=lr,
                         dropout=dropout)
        elif kind == "gru":
            m = build_nn("gru", lags, X.shape[2], units=64, lr=lr,
                         dropout=dropout)
        else:
            m = build_nn("gru_fractal", lags, X.shape[2], lr=lr,
                         arch_units=arch_units, dropout=dropout)
        m, _, _, be = train_nn(m, X, ys, epochs=max_epochs, seed=s,
                               val_frac=val_frac, patience=patience,
                               verbose=0)
        best_eps.append(be)
    return int(max(20, round(float(np.median(best_eps)))))


def stage_tune_nn():
    """Re-tune ONLY the neural part (lr x dropout, then early-stopping
    patience), keeping the already-final ARIMA order, lag window and XGBoost
    params untouched."""
    params = load_best_params()
    df, y = load_daily()
    dates = df["recdate"]
    train_size, _ = split_bounds(len(y))
    h = hurst_rs(y.iloc[:train_size].to_numpy())
    fd = higuchi_fd(y.iloc[:train_size].to_numpy())
    _, arch_units, _ = fractal_arch_rule(h, fd)
    best_lag = int(params["lag"])

    lr_rows, pat_rows = [], []
    best_cfg = {}
    for name, kind in [("LSTM", "lstm"), ("GRU", "gru"),
                       ("GRU+Fractal", "gru_fractal")]:
        # stage 1: learning rate x dropout (CV patience fixed at NN_PATIENCE_CV)
        best = None
        for lr in LR_GRID:
            for do in DROPOUT_GRID:
                cv, med_ep = cv_rmse_nn(
                    kind, y, dates, train_size, best_lag, h, fd, arch_units,
                    lr=lr, dropout=do, epochs=NN_EPOCHS_CV,
                    patience=NN_PATIENCE_CV)
                row = {"model": name, "lr": lr, "dropout": do,
                       "cv_rmse_mean": cv, "cv_median_best_epoch": med_ep}
                lr_rows.append(row)
                print(f"[tune_nn] {name} lr={lr} dropout={do} -> CV RMSE"
                      f" {cv:.2f} (CV median best epoch {med_ep:.0f})")
                if best is None or cv < best["cv_rmse_mean"]:
                    best = row
        # stage 2: early-stopping patience, with the winning lr/dropout
        best_pat, best_pat_cv = None, None
        for pat in PATIENCE_GRID:
            cv, med_ep = cv_rmse_nn(
                kind, y, dates, train_size, best_lag, h, fd, arch_units,
                lr=best["lr"], dropout=best["dropout"], epochs=NN_EPOCHS_CV,
                patience=pat)
            pat_rows.append({"model": name, "patience": pat,
                             "cv_rmse_mean": cv,
                             "cv_median_best_epoch": med_ep})
            print(f"[tune_nn] {name} patience={pat} -> CV RMSE {cv:.2f}")
            if best_pat is None or cv < best_pat_cv:
                best_pat, best_pat_cv = pat, cv
        best["patience"] = best_pat
        best["cv_rmse_patience"] = best_pat_cv
        best_cfg[name] = best
        print(f"[tune_nn] {name} winner lr={best['lr']} dropout="
              f"{best['dropout']} patience={best_pat} (CV {best_pat_cv:.2f})")
    with pd.ExcelWriter(RESULTS_DIR / "tuning_nn.xlsx") as xw:
        pd.DataFrame(lr_rows).to_excel(xw, sheet_name="LR_Dropout", index=False)
        pd.DataFrame(pat_rows).to_excel(xw, sheet_name="Patience", index=False)

    params["nn"] = {k: {"lr": v["lr"], "dropout": v["dropout"],
                        "cv_rmse": v["cv_rmse_mean"],
                        "patience": int(v["patience"]),
                        "cv_rmse_patience": v["cv_rmse_patience"]}
                    for k, v in best_cfg.items()}
    params["grid"]["dropout"] = DROPOUT_GRID
    params["grid"]["patience"] = PATIENCE_GRID
    params["grid"]["final_training"] = (
        f"early stopping on a chronological validation tail (15% of the "
        f"training window), patience in {PATIENCE_GRID} selected per model by "
        f"TimeSeriesSplit CV RMSE (3 folds) alongside the lr x dropout grid; "
        f"max {FINAL_MAX_EPOCHS} epochs, restore best weights")
    (RESULTS_DIR / "best_params.json").write_text(
        json.dumps(params, indent=2, default=float))
    print("[tune_nn] updated", RESULTS_DIR / "best_params.json",
          "->", json.dumps(params["nn"], default=float))


# ----------------------------------------------------------------------------
# STAGE: final runs
# ----------------------------------------------------------------------------

def load_best_params():
    return json.loads((RESULTS_DIR / "best_params.json").read_text())


def train_and_predict(kind, fb, train_size, n_days, arch_units, lr, units,
                      seed, patience=25, channels=None, dropout=0.0,
                      max_epochs=600):
    """Train one seed on the training window, predict the test window.

    kind: 'lstm' | 'gru' | 'gru_fractal'
    channels: optional slice of input channels (ablation A uses [:, :, :1])
    patience: early-stopping patience on the chronological validation tail
              (15% of the training window); best weights are restored.
    Returns (pred_mw, infer_s, train_s, epochs_used)
    """
    train_ids = list(range(fb.train_start(), train_size))
    test_ids = list(range(train_size, train_size + n_days))
    with_fr = kind == "gru_fractal"
    X_tr, y_tr, _, _ = fb.sequences(train_ids, with_fr)
    X_te, _, _, _ = fb.sequences(test_ids, with_fr)
    if channels is not None:
        X_tr = X_tr[:, :, channels]
        X_te = X_te[:, :, channels]
    if kind == "lstm":
        m = build_nn("lstm", fb.lags, X_tr.shape[2], units=units, lr=lr,
                     dropout=dropout)
    elif kind == "gru":
        m = build_nn("gru", fb.lags, X_tr.shape[2], units=units, lr=lr,
                     dropout=dropout)
    else:
        m = build_nn("gru_fractal", fb.lags, X_tr.shape[2], lr=lr,
                     arch_units=arch_units, dropout=dropout)
    m, train_s, ep, _ = train_nn(m, X_tr, y_tr, epochs=max_epochs, seed=seed,
                                 patience=patience, verbose=0)
    pred_scaled, infer_s = nn_infer(m, X_te)
    return fb.inverse_value(pred_scaled), infer_s, train_s, ep


def stage_final(seeds=None):
    seeds = seeds or FINAL_SEEDS
    params = load_best_params()
    df, y = load_daily()
    dates = df["recdate"]
    train_size, n_test = split_bounds(len(y))
    h = hurst_rs(y.iloc[:train_size].to_numpy())
    fd = higuchi_fd(y.iloc[:train_size].to_numpy())
    _, arch_units, branch = fractal_arch_rule(h, fd)
    L = int(params["lag"])
    lr_nn = {k: v["lr"] for k, v in params["nn"].items()}
    do_nn = {k: v.get("dropout", 0.0) for k, v in params["nn"].items()}
    pat_nn = {k: int(v.get("patience", 25)) for k, v in params["nn"].items()}
    MAX_EPOCHS = FINAL_MAX_EPOCHS

    fb = make_feature_builder(y, dates, train_size, L, h, fd)
    train_ids = list(range(fb.train_start(), train_size))
    test_ids = list(range(train_size, train_size + n_test))
    y_true = y.iloc[train_size:].to_numpy()

    runs, preds = [], {}

    # ---- ARIMA (deterministic, 1 run) -------------------------------------
    fc, t_inf, t_tr = run_arima(y, train_size, n_test,
                                tuple(params["arima_order"]))
    m = eval_forecast(y_true, fc, t_inf)
    runs.append({"model": "ARIMA", "run": 1, **m, "train_s": t_tr,
                 "epochs": np.nan})
    preds["ARIMA"] = [np.asarray(fc, float)]
    print("[final] ARIMA:", {k: round(v, 4) for k, v in m.items()})

    # ---- XGBoost (deterministic for a fixed seed; 1 documented run) -------
    X_te, y_te_raw, _ = fb.tree_matrix(test_ids)
    X_tr, y_tr_raw, _ = fb.tree_matrix(train_ids)
    pred, t_inf, t_tr = run_xgb(X_tr, y_tr_raw, X_te, dict(params["xgb"]), 42)
    m = eval_forecast(y_true, pred, t_inf)
    runs.append({"model": "XGBoost", "run": 1, **m, "train_s": t_tr,
                 "epochs": np.nan})
    preds["XGBoost"] = [np.asarray(pred, float)]
    print("[final] XGBoost:", {k: round(v, 4) for k, v in m.items()})

    # ---- Neural models: repeated runs (B3) --------------------------------
    nn_specs = [("LSTM", "lstm", lr_nn["LSTM"], 50),
                ("GRU", "gru", lr_nn["GRU"], 64),
                ("GRU+Fractal", "gru_fractal", lr_nn["GRU+Fractal"], None)]
    for name, kind, lr, units in nn_specs:
        for s in range(seeds):
            pred_mw, t_inf, t_tr, ep = train_and_predict(
                kind, fb, train_size, n_test, arch_units, lr, units, seed=s,
                patience=pat_nn[name], dropout=do_nn[name],
                max_epochs=MAX_EPOCHS)
            m = eval_forecast(y_true, pred_mw, t_inf)
            runs.append({"model": name, "run": s + 1, **m, "train_s": t_tr,
                         "epochs": ep})
            preds.setdefault(name, []).append(np.asarray(pred_mw, float))
            pd.DataFrame(runs).to_csv(RESULTS_DIR / "metrics_runs.csv",
                                      index=False)
            print(f"[final] {name} run {s+1}/{seeds}: "
                  f"MAE {m['MAE']:.2f} RMSE {m['RMSE']:.2f} R2 {m['R2']:.4f} "
                  f"infer {m['infer_s']:.4f}s")

    # ---- Ablation: isolate the fractal contribution (A4) ------------------
    # A: GRU, value channel only (lag-only, as in the original paper)
    # B: GRU, full engineered channels            (features contribution)
    # C: B + fractal channels H, FD               (fractal-feature contribution)
    # D: C + fractal-guided architecture          = headline GRU+Fractal,
    #    reuses the headline runs (no re-training)
    # variants A-C reuse the headline GRU protocol (same lr/dropout/patience)
    ablation = []
    for label, channels, with_fr in [
        ("A: GRU lag-only (64 units)", slice(0, 1), False),
        ("B: GRU + engineered features (64 units)", None, False),
        ("C: B + fractal features (64 units)", None, True),
    ]:
        for s in range(ABLATION_SEEDS):
            fb_a = fb
            train_ids_a = list(range(fb.train_start(), train_size))
            Xa, ya, _, _ = fb_a.sequences(train_ids_a, with_fr)
            Xte, _, _, _ = fb_a.sequences(test_ids, with_fr)
            if channels is not None:
                Xa = Xa[:, :, channels]
                Xte = Xte[:, :, channels]
            set_seeds(s)
            m_nn = build_nn("gru", L, Xa.shape[2], units=64, lr=lr_nn["GRU"],
                            dropout=do_nn["GRU"])
            m_nn, t_tr, ep, _ = train_nn(m_nn, Xa, ya, epochs=MAX_EPOCHS,
                                         seed=s, patience=pat_nn["GRU"],
                                         verbose=0)
            pr, t_inf = nn_infer(m_nn, Xte)
            pr_mw = fb.inverse_value(pr)
            mm = eval_forecast(y_true, pr_mw, t_inf)
            ablation.append({"variant": label, "run": s + 1, **mm})
            print(f"[final] ablation {label[0]} run {s+1}: R2 {mm['R2']:.4f}")
    # variant D = headline GRU+Fractal (first ABLATION_SEEDS runs)
    for s, p in enumerate(preds["GRU+Fractal"][:ABLATION_SEEDS]):
        mm = eval_forecast(y_true, p)
        ablation.append({
            "variant": "D: C + fractal-guided architecture (= GRU+Fractal)",
            "run": s + 1, **mm, "infer_s": runs[
                [i for i, r in enumerate(runs)
                 if r["model"] == "GRU+Fractal"][s]]["infer_s"]})
    pd.DataFrame(ablation).to_csv(RESULTS_DIR / "ablation_runs.csv", index=False)

    # ---- persist ----------------------------------------------------------
    pd.DataFrame(runs).to_csv(RESULTS_DIR / "metrics_runs.csv", index=False)
    rep = pd.DataFrame({"day_index": test_ids,
                        "date": dates.iloc[train_size:].to_numpy(),
                        "actual": y_true})
    for name, lst in preds.items():
        arr = np.vstack(lst)
        rep[name] = arr.mean(axis=0)          # representative (ensemble) run
        for k, p in enumerate(lst):
            pd.DataFrame({"day_index": test_ids, "actual": y_true,
                          "pred": p}).to_csv(
                RESULTS_DIR / "predictions" /
                f"{name.replace('+', '').replace(' ', '_')}_run{k+1}.csv",
                index=False)
    rep.to_csv(RESULTS_DIR / "predictions_representative.csv", index=False)
    print("[final] done ->", RESULTS_DIR / "metrics_runs.csv")


# ----------------------------------------------------------------------------
# STAGE: stats
# ----------------------------------------------------------------------------

def stage_stats():
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from scipy import stats as sps
    from scipy.stats import studentized_range
    from statsmodels.stats.diagnostic import acorr_ljungbox

    runs = pd.read_csv(RESULTS_DIR / "metrics_runs.csv")
    rep = pd.read_csv(RESULTS_DIR / "predictions_representative.csv")
    y_true = rep["actual"].to_numpy()

    # ---- mean +/- SD and 95% CI (B3, B4) ---------------------------------
    summary_rows, ci_rows = [], []
    for model, g in runs.groupby("model", sort=False):
        row, ci = {"model": model, "n_runs": len(g)}, {"model": model,
                                                       "n_runs": len(g)}
        for met in ["MAE", "MAPE", "RMSE", "R2", "infer_s"]:
            v = g[met].dropna().to_numpy()
            mu = float(v.mean())
            sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
            row[f"{met}_mean"], row[f"{met}_sd"] = mu, sd
            if len(v) > 1:
                half = sps.t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v))
            else:
                half = 0.0
            ci[f"{met}_lo"], ci[f"{met}_hi"] = mu - half, mu + half
        summary_rows.append(row)
        ci_rows.append(ci)
    summary = pd.DataFrame(summary_rows)
    ci_df = pd.DataFrame(ci_rows)
    summary.to_excel(RESULTS_DIR / "metrics_summary.xlsx", index=False)
    ci_df.to_excel(RESULTS_DIR / "ci_table.xlsx", index=False)
    print("[stats] metrics summary:\n", summary.to_string(index=False))

    # ---- descriptive statistics of predictions (Table II) -----------------
    desc = [{"series": "Actual", "Mean": y_true.mean(),
             "Std": y_true.std(ddof=1), "Min": y_true.min(),
             "Max": y_true.max()}]
    for model in MODELS_ALL:
        if model in rep.columns:
            p = rep[model].to_numpy()
            desc.append({"series": model, "Mean": p.mean(),
                         "Std": p.std(ddof=1), "Min": p.min(), "Max": p.max()})
    pd.DataFrame(desc).to_excel(RESULTS_DIR / "descriptive_stats.xlsx",
                                index=False)

    # ---- residual summary (Table V equivalent) ----------------------------
    res_rows = []
    for model in MODELS_ALL:
        if model not in rep.columns:
            continue
        p = rep[model].to_numpy()
        r = y_true - p
        res_rows.append({
            "model": model, "residual_mean": r.mean(),
            "residual_std": r.std(ddof=1), "residual_min": r.min(),
            "residual_max": r.max(),
            "MAE": mean_absolute_error(y_true, p),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, p))),
            "R2": r2_score(y_true, p)})
    pd.DataFrame(res_rows).to_excel(RESULTS_DIR / "residual_summary.xlsx",
                                    index=False)

    # ---- Ljung-Box (Table IV) ---------------------------------------------
    lb_rows = []
    for model in MODELS_ALL:
        if model not in rep.columns:
            continue
        r = y_true - rep[model].to_numpy()
        out = acorr_ljungbox(r, lags=[LB_LAG], return_df=True)
        stat, pval = float(out["lb_stat"].iloc[0]), float(out["lb_pvalue"].iloc[0])
        lb_rows.append({"model": model, "lag": LB_LAG, "LB_statistic": stat,
                        "p_value": pval,
                        "implication": "white noise (adequate)" if pval >= ALPHA
                        else "autocorrelation remains"})
    pd.DataFrame(lb_rows).to_excel(RESULTS_DIR / "ljung_box.xlsx", index=False)

    # ---- Friedman + Nemenyi pairwise + CD (B5) -----------------------------
    models = [m for m in MODELS_ALL if m in rep.columns]
    k, n = len(models), len(y_true)
    err = np.column_stack([np.abs(y_true - rep[m].to_numpy()) for m in models])
    ranks = np.apply_along_axis(sps.rankdata, 1, err)
    mean_rank = ranks.mean(axis=0)
    chi2, p_friedman = sps.friedmanchisquare(*[err[:, j] for j in range(k)])
    cd_val = float(studentized_range.ppf(0.95, k, np.inf) *
                   np.sqrt(k * (k + 1) / (6 * n)))
    pair_rows = []
    for i in range(k):
        for j in range(i + 1, k):
            q = abs(mean_rank[i] - mean_rank[j]) / np.sqrt(k * (k + 1) / (6 * n))
            p = float(studentized_range.sf(q, k, np.inf))
            pair_rows.append({"model_1": models[i], "model_2": models[j],
                              "rank_1": round(float(mean_rank[i]), 3),
                              "rank_2": round(float(mean_rank[j]), 3),
                              "diff_rank": round(abs(mean_rank[i] - mean_rank[j]), 3),
                              "q_stat": round(q, 3), "p_value": p,
                              "significant_0.05": bool(p < ALPHA)})
    with pd.ExcelWriter(RESULTS_DIR / "nemenyi_pairwise.xlsx") as xl:
        pd.DataFrame({"model": models, "mean_rank": mean_rank}) \
            .to_excel(xl, sheet_name="MeanRanks", index=False)
        pd.DataFrame(pair_rows).to_excel(xl, sheet_name="Pairwise", index=False)
        pd.DataFrame([{"friedman_chi2": chi2, "p_value": p_friedman,
                       "n_blocks": n, "k_models": k, "CD_0.05": cd_val}]) \
            .to_excel(xl, sheet_name="Friedman_CD", index=False)
    print(f"[stats] Friedman chi2={chi2:.4f} p={p_friedman:.4g} | "
          f"CD(0.05)={cd_val:.4f}")

    # ---- Diebold-Mariano: GRU vs GRU+Fractal ------------------------------
    dm_rows = []
    if "GRU" in rep.columns and "GRU+Fractal" in rep.columns:
        g, gf = rep["GRU"].to_numpy(), rep["GRU+Fractal"].to_numpy()
        for label, loss in [("MAE (absolute error)", np.abs),
                            ("RMSE (squared error)", lambda d: d ** 2)]:
            d = loss(y_true - g) - loss(y_true - gf)
            dm = d.mean() / np.sqrt(d.var(ddof=1) / len(d))
            p = 2 * (1 - sps.norm.cdf(abs(dm)))
            dm_rows.append({"comparison": "GRU vs GRU+Fractal", "loss": label,
                            "DM_statistic": dm, "p_value": p,
                            "mean_loss_diff": d.mean(), "n": len(d),
                            "significant_0.05": bool(p < ALPHA)})
    pd.DataFrame(dm_rows).to_excel(RESULTS_DIR / "dm_test.xlsx", index=False)

    # ---- peak-load analysis (residual narrative) --------------------------
    thr = np.percentile(y_true, 90)
    peak_rows = []
    for model in MODELS_ALL:
        if model not in rep.columns:
            continue
        p = rep[model].to_numpy()
        mask = y_true >= thr
        peak_rows.append({"model": model, "peak_n": int(mask.sum()),
                          "threshold_MW": thr,
                          "peak_MAE": mean_absolute_error(y_true[mask], p[mask]),
                          "peak_RMSE": float(np.sqrt(
                              mean_squared_error(y_true[mask], p[mask])))})
    pd.DataFrame(peak_rows).to_excel(RESULTS_DIR / "peak_load.xlsx", index=False)

    # ---- large-error days of the proposed model ---------------------------
    if "GRU+Fractal" in rep.columns:
        aerr = np.abs(y_true - rep["GRU+Fractal"].to_numpy())
        thr95 = np.percentile(aerr, 95)
        idx = np.argsort(aerr)[::-1][:8]
        big = pd.DataFrame({
            "date": pd.to_datetime(rep["date"]).iloc[idx].dt.date.to_numpy(),
            "actual": y_true[idx],
            "predicted": rep["GRU+Fractal"].to_numpy()[idx],
            "abs_error": aerr[idx]})
        big.to_excel(RESULTS_DIR / "large_errors.xlsx", index=False)

    print("[stats] saved: metrics_summary, ci_table, descriptive_stats, "
          "residual_summary, ljung_box, nemenyi_pairwise, dm_test, "
          "peak_load, large_errors")


# ----------------------------------------------------------------------------
# STAGE: figures
# ----------------------------------------------------------------------------

def stage_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats as sps
    from scipy.stats import studentized_range

    rep = pd.read_csv(RESULTS_DIR / "predictions_representative.csv")
    y_true = rep["actual"].to_numpy()
    dates = pd.to_datetime(rep["date"])
    models = [m for m in MODELS_ALL if m in rep.columns]

    # 1) forecast comparison
    plt.figure(figsize=(11, 5))
    plt.plot(dates, y_true, "k-", lw=2, label="Actual")
    styles = {"ARIMA": ":", "LSTM": "-.", "XGBoost": "--", "GRU": "-.",
              "GRU+Fractal": "--"}
    for m in models:
        plt.plot(dates, rep[m], styles.get(m, "--"), lw=1.4, label=m)
    plt.xlabel("Date")
    plt.ylabel("Electric Load (MW)")
    plt.title("Forecasts on the 92-day test set (mean across repeated runs)")
    plt.legend(ncol=3, fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig_forecast_comparison.png", dpi=300)
    plt.close()

    # 2) CD diagram (B5)
    err = np.column_stack([np.abs(y_true - rep[m].to_numpy()) for m in models])
    ranks = np.apply_along_axis(sps.rankdata, 1, err)
    mr = ranks.mean(axis=0)
    k, n = len(models), len(y_true)
    cd_val = float(studentized_range.ppf(0.95, k, np.inf) *
                   np.sqrt(k * (k + 1) / (6 * n)))
    order = np.argsort(mr)
    plt.figure(figsize=(8, 3.0))
    plt.hlines(0, mr.min() - 0.3, mr.max() + 0.4, color="gray", lw=1)
    for o in order:
        plt.scatter(mr[o], 0, s=140, zorder=3)
        plt.text(mr[o], 0.13, models[o], ha="center", fontsize=9)
        plt.text(mr[o], -0.18, f"{mr[o]:.2f}", ha="center", fontsize=8,
                 color="gray")
    x0 = mr[order[-1]]
    plt.hlines(-0.38, x0, x0 + cd_val, color="red", lw=3)
    plt.text(x0 + cd_val / 2, -0.50, f"CD = {cd_val:.2f}", color="red",
             ha="center", fontsize=9)
    plt.ylim(-0.65, 0.42)
    plt.yticks([])
    plt.xlabel("Average rank (lower is better)")
    plt.title("Critical Difference diagram (Nemenyi post-hoc, $\\alpha$ = 0.05)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig_cd_diagram.png", dpi=300)
    plt.close()

    # 3) R2 mean +- SD across runs
    runs = pd.read_csv(RESULTS_DIR / "metrics_runs.csv")
    plt.figure(figsize=(9, 3.6))
    order_models = list(MODELS_ALL)
    r2m = [runs.loc[runs.model == m, "R2"].mean() for m in order_models]
    r2s = [runs.loc[runs.model == m, "R2"].std(ddof=1)
           if (runs.model == m).sum() > 1 else 0 for m in order_models]
    plt.bar(order_models, r2m, yerr=r2s, capsize=4,
            color=["#888888", "#4c72b0", "#55a868", "#c44e52", "#8172b2"])
    plt.ylabel("R² (mean ± SD)")
    plt.title("Test-set R² across repeated runs")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig_r2_mean_sd.png", dpi=300)
    plt.close()

    # 4) ablation
    abl_path = RESULTS_DIR / "ablation_runs.csv"
    if abl_path.exists():
        abl = pd.read_csv(abl_path)
        g = abl.groupby("variant")["R2"].agg(["mean", "std"]).reset_index()
        plt.figure(figsize=(9.0, 3.8))
        plt.bar(g["variant"], g["mean"], yerr=g["std"].fillna(0), capsize=4,
                color="#4c72b0")
        plt.xticks(rotation=18, ha="right", fontsize=8)
        plt.ylabel("R² (mean ± SD)")
        plt.title("Ablation: contribution of engineered features and of the "
                  "fractal components")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "fig_ablation_r2.png", dpi=300)
        plt.close()

    # 5) residual ACF (replacement for the old Fig. 8)
    from statsmodels.tsa.stattools import acf
    fig, axes = plt.subplots(1, len(models), figsize=(15, 3), sharey=True)
    for ax, m in zip(axes, models):
        a = acf(y_true - rep[m].to_numpy(), nlags=20, fft=True)
        ax.bar(range(len(a)), a, width=0.4)
        ax.set_title(m, fontsize=9)
        ax.set_xlabel("lag")
    axes[0].set_ylabel("ACF")
    fig.suptitle("Residual autocorrelation (mean forecasts across runs)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig_residual_acf.png", dpi=300)
    plt.close()
    print("[figures] saved to", FIGURES_DIR)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def main():
    global DATA_PATH, RESULTS_DIR, FIGURES_DIR
    global DATE_COLUMN, TARGET_COLUMN, SHEET_NAME

    ap = argparse.ArgumentParser(
        description="Fractal-guided GRU forecasting of a daily electricity-load series. "
                    "Run --stage data first to validate inputs, then --stage all for the full pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--input", required=True, type=Path,
                    help="daily load CSV/XLSX/XLS file")
    ap.add_argument("--date-column", required=True,
                    help="date column name")
    ap.add_argument("--target-column", required=True,
                    help="positive daily-load target column name")
    ap.add_argument("--sheet", default="0",
                    help="Excel sheet name or zero-based index (default: 0)")
    ap.add_argument("--output-dir", required=True, type=Path,
                    help="directory for result tables, predictions, and figures")
    ap.add_argument("--stage", default="all",
                    choices=["data", "tune", "tune_nn", "final", "stats",
                             "figures", "all"])
    ap.add_argument("--seeds", type=int, default=FINAL_SEEDS)
    args = ap.parse_args()
    if args.seeds < 1:
        ap.error("--seeds must be at least 1")
    if not args.input.is_file():
        ap.error(f"input file not found: {args.input}")

    DATA_PATH = args.input.resolve()
    DATE_COLUMN = args.date_column
    TARGET_COLUMN = args.target_column
    SHEET_NAME = int(args.sheet) if args.sheet.isdigit() else args.sheet
    RESULTS_DIR = args.output_dir.resolve()
    FIGURES_DIR = RESULTS_DIR / "figures"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "predictions").mkdir(exist_ok=True)

    t0 = time.time()
    if args.stage in ("data", "all"):
        stage_data()
    if args.stage in ("tune", "all"):
        stage_tune()
    if args.stage == "tune_nn":
        stage_tune_nn()
    if args.stage in ("final", "all"):
        stage_final(seeds=args.seeds)
    if args.stage in ("stats", "all"):
        stage_stats()
    if args.stage in ("figures", "all"):
        stage_figures()
    print("done in %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
