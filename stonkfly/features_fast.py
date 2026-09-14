"""
stonkfly/features_fast.py
=========================
Vectorized feature computation that EXACTLY mirrors
MarketPreprocessor.compute_features (the live/backtest path).

Every indicator here is the same recursive definition (EMA, Wilder RMA,
RSI, ATR, ADX) computed over the full history instead of a rolling window,
so after the warmup (~400 bars) the values agree with the incremental
implementation to floating-point precision. Equivalence is enforced by
tests/test_no_lookahead.py.

This module exists so the Cortex can be trained on years of 1m data
(millions of bars) in minutes instead of hours, with zero train/serve skew.
"""

from __future__ import annotations

from typing import Dict, Any

import numpy as np
import pandas as pd
from scipy.signal import lfilter, lfilter_zi


def _ema_full(x: np.ndarray, span: int) -> np.ndarray:
    """EMA seeded with the first value (identical to market_preprocessor._ema)."""
    alpha = 2.0 / (span + 1.0)
    return _recursive_smooth(x, alpha)


def _rma_full(x: np.ndarray, span: int) -> np.ndarray:
    """Wilder RMA seeded with the first value (identical to _rma)."""
    return _recursive_smooth(x, 1.0 / span)


def _recursive_smooth(x: np.ndarray, alpha: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return x
    if len(x) == 1:
        return x.copy()
    # y[n] = alpha*x[n] + (1-alpha)*y[n-1], y[0] = x[0]
    b = [alpha]
    a = [1.0, -(1.0 - alpha)]
    zi = lfilter_zi(b, a) * x[0]
    y, _ = lfilter(b, a, x, zi=zi)
    return y


def _true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    prev_close = np.r_[close[0], close[:-1]]  # matches compute_atr seeding
    tr = np.maximum(
        high - low,
        np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)),
    )
    return tr


def _wilder_dmi(high, low, close, span: int = 14):
    up = np.diff(high, prepend=high[0])
    down = -np.diff(low, prepend=low[0])
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    prev_close = np.r_[close[0], close[:-1]]
    tr = np.maximum(
        high[1:] - low[1:],
        np.maximum(np.abs(high[1:] - prev_close[1:]), np.abs(low[1:] - prev_close[1:])),
    )
    # NOTE: market_preprocessor.compute_adx computes tr over bars [1:] and
    # dm over the same diffs; mirror that exactly.
    plus_dm = plus_dm[1:]
    minus_dm = minus_dm[1:]
    atr = _rma_full(tr, span)
    atr_safe = np.maximum(atr, 1e-12)
    plus_di = 100.0 * _rma_full(plus_dm, span) / atr_safe
    minus_di = 100.0 * _rma_full(minus_dm, span) / atr_safe
    denom = np.maximum(plus_di + minus_di, 1e-12)
    dx = 100.0 * np.abs(plus_di - minus_di) / denom
    adx = _rma_full(dx, span)
    out = np.zeros(len(close), dtype=np.float64)
    out[1:] = np.clip(adx, 0.0, 100.0)
    return out


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorized equivalent of MarketPreprocessor.compute_features for a whole
    1m history. `df` must contain open_time/open/high/low/close/volume,
    sorted ascending, deduped (historical_data.validate_clean output).

    Row t holds the features a decision-maker would see AT THE CLOSE of bar t
    using ONLY bars [0..t] — verified by tests/test_no_lookahead.py.
    """
    open_ = df["open"].to_numpy(dtype=np.float64)
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    close = df["close"].to_numpy(dtype=np.float64)
    volume = df["volume"].to_numpy(dtype=np.float64)
    n = len(close)

    out = pd.DataFrame(index=df.index)
    out["open_time"] = df["open_time"].to_numpy()

    # --- returns / volatility (RMS of last 30 1m returns) ---
    ret = np.zeros(n)
    ret[1:] = (close[1:] - close[:-1]) / close[:-1]
    sq = ret ** 2
    # rolling mean of last 30 squared returns (positions with >=30 samples)
    csum = np.cumsum(sq)
    idx = np.arange(n)
    rms30 = np.full(n, np.nan)
    mask30 = idx >= 30
    rms30[mask30] = np.sqrt((csum[mask30] - csum[idx[mask30] - 30]) / 30.0)
    out["volatility_pct"] = rms30

    # --- fixed-horizon momenta (percent) ---
    for name, k in [
        ("momentum_5m", 5), ("momentum_30m", 30), ("momentum_60m", 60),
        ("momentum_240m", 240), ("momentum_360m", 360),
    ]:
        m = np.full(n, np.nan)
        m[k:] = (close[k:] - close[:-k]) / close[:-k] * 100.0
        out[name] = m
    out["trend_5m"] = out["momentum_240m"]
    out["trend_15m"] = out["momentum_360m"]

    # --- ATR fast (span 14) and slow (span 105) ---
    tr = _true_range(high, low, close)
    atr_fast = _rma_full(tr, 14)
    atr_slow = _rma_full(tr, 105)
    out["atr_pct"] = atr_fast / close
    out["atr_slow_pct"] = atr_slow / close
    out["atr_15m_pct"] = out["atr_slow_pct"]

    # --- RSI (Wilder 14) ---
    deltas = np.zeros(n)
    deltas[1:] = close[1:] - close[:-1]
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = _rma_full(gains, 14)
    avg_loss = _rma_full(losses, 14)
    rs = avg_gain / np.maximum(avg_loss, 1e-12)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = np.where(avg_loss <= 1e-12, np.where(avg_gain > 0, 100.0, 50.0), rsi)
    out["rsi"] = rsi

    # --- EMA slope ---
    ema_fast = _ema_full(close, 9)
    ema_slow = _ema_full(close, 26)
    out["ema_slope"] = (ema_fast - ema_slow) / np.maximum(ema_slow, 1e-12)

    # --- ADX ---
    out["adx"] = _wilder_dmi(high, low, close, 14)

    # --- volume z-score (last 20) ---
    v_mean = pd.Series(volume).rolling(20).mean().to_numpy()
    v_std = pd.Series(volume).rolling(20).std(ddof=0).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        vz = (volume - v_mean) / np.maximum(v_std, 1e-9)
    out["volume_z"] = np.where(np.isfinite(vz), vz, 0.0)

    # --- candle anatomy (of bar t itself: the last completed candle) ---
    rng = high - low
    out["body_ratio"] = np.abs(close - open_) / np.where(rng > 0, rng, np.nan)
    hi20 = pd.Series(high).rolling(20).max().to_numpy()
    lo20 = pd.Series(low).rolling(20).min().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        rp = (close - lo20) / np.maximum(hi20 - lo20, 1e-12)
    out["range_position"] = np.clip(np.where(np.isfinite(rp), rp, 0.5), 0.0, 1.0)
    out["body_ratio"] = out["body_ratio"].fillna(0.0)

    # --- breakout-ignition flags (same definition as live path) ---
    prior_hi20 = pd.Series(high).rolling(20).max().shift(1).to_numpy()
    prior_lo20 = pd.Series(low).rolling(20).min().shift(1).to_numpy()
    out["prior_hi20"] = prior_hi20
    out["prior_lo20"] = prior_lo20
    body_ok = out["body_ratio"].to_numpy() > 0.5
    vol_ok = out["volume_z"].to_numpy() > 0.5
    out["breakout_up"] = (close > prior_hi20) & body_ok & vol_ok
    out["breakout_dn"] = (close < prior_lo20) & body_ok & vol_ok

    # --- synthetic/live-unavailable fields (consistent with backtest) ---
    out["spread_bps"] = 0.0
    out["imbalance"] = 0.0
    out["context_bias"] = 0.0
    out["context_regime"] = "NEUTRAL_CONSOLIDATION"
    out["price"] = close

    # --- market state classification (same if-chain as compute_features) ---
    adx_v = out["adx"].to_numpy()
    slope_v = out["ema_slope"].to_numpy()
    vol_v = out["volatility_pct"].to_numpy()
    mom5_v = out["momentum_5m"].to_numpy()
    state = np.full(n, "RANGE", dtype=object)
    for i in range(n):
        if np.isnan(vol_v[i]) or np.isnan(adx_v[i]) or np.isnan(mom5_v[i]):
            state[i] = "RANGE"
        elif adx_v[i] >= 25.0:
            state[i] = "TREND_UP" if slope_v[i] >= 0 else "TREND_DOWN"
        elif vol_v[i] < 0.0008:
            state[i] = "LOW_VOLATILITY_CHOP"
        elif vol_v[i] > 0.005:
            state[i] = "HIGH_VOLATILITY"
        elif abs(mom5_v[i]) < 0.10:
            state[i] = "LOW_VOLATILITY_CHOP"
        else:
            state[i] = "RANGE"
    out["market_state"] = state

    # Halve retained memory (4 GB CI boxes): cast numeric output to float32.
    for c in out.columns:
        if c not in ("market_state", "context_regime", "open_time"):
            out[c] = out[c].astype(np.float32)
    return out


def feature_row_to_dict(row: pd.Series) -> Dict[str, Any]:
    """Converts a features_fast row into the feature-dict shape used by the
    engine/cortex (matching MarketPreprocessor.compute_features output)."""
    return {
        "price": float(row["price"]),
        "volatility_pct": float(row["volatility_pct"]),
        "atr_pct": float(row["atr_pct"]),
        "atr_slow_pct": float(row["atr_slow_pct"]),
        "atr_15m_pct": float(row["atr_slow_pct"]),
        "rsi": float(row["rsi"]),
        "ema_slope": float(row["ema_slope"]),
        "adx": float(row["adx"]),
        "momentum_5m": float(row["momentum_5m"]),
        "momentum_30m": float(row["momentum_30m"]),
        "momentum_60m": float(row["momentum_60m"]),
        "momentum_240m": float(row["momentum_240m"]),
        "momentum_360m": float(row["momentum_360m"]),
        "trend_5m": float(row["momentum_240m"]),
        "trend_15m": float(row["momentum_360m"]),
        "volume_z": float(row["volume_z"]),
        "body_ratio": float(row["body_ratio"]),
        "range_position": float(row["range_position"]),
        "spread_bps": float(row["spread_bps"]),
        "imbalance": float(row["imbalance"]),
        "context_bias": float(row["context_bias"]),
        "context_regime": str(row["context_regime"]),
        "market_state": str(row["market_state"]),
        "prior_hi20": float(row["prior_hi20"]),
        "prior_lo20": float(row["prior_lo20"]),
        "breakout_up": bool(row["breakout_up"]),
        "breakout_dn": bool(row["breakout_dn"]),
    }
