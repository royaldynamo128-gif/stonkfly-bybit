"""
stonkfly/trend.py
=================
Daily-timeframe trend engine — the empirically validated core of the
upgraded Fly Brain trading system.

Research summary (full details in docs/research-findings.md):
  On 4 symbols x 2021-2024 TRAIN data, every 1m/1h-granularity directional
  archetype (momentum, RSI mean-reversion, close-confirmed breakouts,
  stop-entry breakouts, Bollinger reversion, trend-continuation) had
  NEGATIVE expectancy after taker fees + slippage (PF 0.68-0.95). Only
  multi-day trend following showed durable positive expectancy:
      Donchian-20d breakout, 3x daily-ATR stop, <=14d hold:
          TRAIN (2021-2024): n=351, WR 41.6%, PF 1.64
          VALIDATION (2024-12..2025-10, untouched during research):
          n=63, WR 63.5%, PF 2.87
      EMA20d long/short trend: TRAIN PF ~1.18, VALIDATION PF 2.43 (n=332)
  The final holdout (2025-10..2026-08) was evaluated exactly once at the
  end of the upgrade (see docs/final-validation.md).

Signal definition (daily closes only — no intraday ambiguity):
  LONG  entry: daily close > prior 20-day high   (Donchian breakout up)
  SHORT entry: daily close < prior 20-day low
  Exits: hard stop 3 x ATR(14d), opposite breakout flip, or 14-day time exit.
  Sizing: risk 1.5% of equity at the stop distance (leverage stays low:
  the stop is typically 6-10% away, so notional ~ 15-25% of equity).

This module contains the SINGLE implementation of the daily trend state,
shared by the live engine, the backtester, and the Cortex trainer
(no duplicated formulas).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DONCHIAN_LEN = 20
ATR_SPAN = 14
STOP_ATR_MULT = 3.0
MAX_HOLD_DAYS = 14
RISK_PER_TRADE = 0.015          # 1.5% of equity risked at the stop
MAX_PORTFOLIO_RISK = 0.06       # 6% total open risk cap
MAX_LEVERAGE = 5.0              # hard cap for the trend profile


@dataclass
class DailyTrendState:
    """Trend state as of the last COMPLETED daily close."""
    date_ms: int
    close: float
    prior_high_20d: float
    prior_low_20d: float
    atr_daily: float
    ema20d: float
    mom7d: float
    signal: str                   # "LONG" | "SHORT" | "" (no breakout)
    stop_frac: float              # stop distance as fraction of price
    target_notional_frac: float   # suggested notional / equity


def daily_closes_from_1m(open_times: np.ndarray, closes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Aggregates 1m closes into daily closes. Returns (day_start_ms, close)."""
    day_ms = (open_times // 86_400_000) * 86_400_000
    # last close of each day
    uniq, idx_start = np.unique(day_ms, return_index=True)
    idx_end = np.r_[idx_start[1:] - 1, len(day_ms) - 1]
    return uniq, closes[idx_end]


def daily_ohlc_from_1m(
    open_times: np.ndarray, opens: np.ndarray, highs: np.ndarray,
    lows: np.ndarray, closes: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Aggregates 1m OHLC into completed daily OHLC (UTC days)."""
    day_ms = (open_times // 86_400_000) * 86_400_000
    uniq, idx_start = np.unique(day_ms, return_index=True)
    idx_end = np.r_[idx_start[1:] - 1, len(day_ms) - 1]
    # per-day OHLC via segment boundaries (sorted input assumed)
    d_open = opens[idx_start]
    d_close = closes[idx_end]
    d_high = np.empty(len(uniq))
    d_low = np.empty(len(uniq))
    for i in range(len(uniq)):
        seg_h = highs[idx_start[i]:idx_end[i] + 1]
        seg_l = lows[idx_start[i]:idx_end[i] + 1]
        d_high[i] = seg_h.max() if len(seg_h) else closes[idx_end[i]]
        d_low[i] = seg_l.min() if len(seg_l) else closes[idx_end[i]]
    return {"day": uniq, "open": d_open, "high": d_high, "low": d_low, "close": d_close}


def _rma(x: np.ndarray, span: int) -> np.ndarray:
    """Wilder RMA seeded with the first value."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= 1:
        return x.copy()
    alpha = 1.0 / span
    from scipy.signal import lfilter, lfilter_zi
    coef = float(lfilter_zi([alpha], [1.0, -(1.0 - alpha)])[0])
    y, _ = lfilter([alpha], [1.0, -(1.0 - alpha)], x, zi=np.asarray([coef * float(x[0])], dtype=np.float64))
    return y


def compute_trend_state(daily: Dict[str, np.ndarray], asof_index: Optional[int] = None) -> Optional[DailyTrendState]:
    """
    Computes the trend state as of daily bar `asof_index` (default: last).
    All lookbacks use bars STRICTLY BEFORE the asof bar for levels; the
    asof bar's own close is compared against those prior levels.
    """
    n = len(daily["close"])
    if asof_index is None:
        asof_index = n - 1
    if asof_index < DONCHIAN_LEN + 2 or asof_index >= n:
        return None
    c = daily["close"]
    h = daily["high"]
    l = daily["low"]
    d = daily["day"]

    i = asof_index
    window = slice(i - DONCHIAN_LEN, i)  # prior 20 days, EXCLUDING today
    prior_high = float(np.max(h[window]))
    prior_low = float(np.min(l[window]))

    prev_c = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr = float(_rma(tr[: i + 1], ATR_SPAN)[-1])

    ema = float(np.asarray(pd_ema(c[: i + 1], 20))[-1])
    mom7 = float(c[i] / c[i - 7] - 1.0) if i >= 7 and c[i - 7] > 0 else 0.0

    close = float(c[i])
    signal = ""
    if close > prior_high and prior_high > 0:
        signal = "LONG"
    elif close < prior_low and prior_low > 0:
        signal = "SHORT"

    stop_frac = min(0.12, max(0.015, (atr / close) * STOP_ATR_MULT)) if close > 0 else 0.05
    target_notional_frac = min(1.0, RISK_PER_TRADE / stop_frac) if stop_frac > 0 else 0.0

    return DailyTrendState(
        date_ms=int(d[i]),
        close=close,
        prior_high_20d=prior_high,
        prior_low_20d=prior_low,
        atr_daily=atr,
        ema20d=ema,
        mom7d=mom7,
        signal=signal,
        stop_frac=stop_frac,
        target_notional_frac=target_notional_frac,
    )


def pd_ema(x, span: int):
    """EMA without pandas dependency (same math: seeded at first value)."""
    x = np.asarray(x, dtype=np.float64)
    alpha = 2.0 / (span + 1.0)
    if len(x) <= 1:
        return x
    from scipy.signal import lfilter, lfilter_zi
    coef = float(lfilter_zi([alpha], [1.0, -(1.0 - alpha)])[0])
    y, _ = lfilter([alpha], [1.0, -(1.0 - alpha)], x, zi=np.asarray([coef * float(x[0])], dtype=np.float64))
    return y


def trend_features_frame(daily: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """
    Vectorized daily trend feature frame for the whole history (trainer use).
    Row i = state as of daily close i (levels from bars strictly before i).
    """
    c = np.asarray(daily["close"], dtype=np.float64)
    h = np.asarray(daily["high"], dtype=np.float64)
    l = np.asarray(daily["low"], dtype=np.float64)
    n = len(c)

    prior_high = np.full(n, np.nan)
    prior_low = np.full(n, np.nan)
    for i in range(DONCHIAN_LEN, n):
        prior_high[i] = np.max(h[i - DONCHIAN_LEN:i])
        prior_low[i] = np.min(l[i - DONCHIAN_LEN:i])

    prev_c = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr = _rma(tr, ATR_SPAN)

    ema20 = pd_ema(c, 20)
    mom7 = np.full(n, np.nan)
    mom7[7:] = c[7:] / c[:-7] - 1.0

    long_sig = (c > prior_high) & (prior_high > 0)
    short_sig = (c < prior_low) & (prior_low > 0)
    stop_frac = np.clip((atr / np.maximum(c, 1e-12)) * STOP_ATR_MULT, 0.015, 0.12)

    return {
        "close": c, "prior_high": prior_high, "prior_low": prior_low,
        "atr": atr, "ema20": ema20, "mom7": mom7,
        "long_signal": long_sig, "short_signal": short_sig,
        "stop_frac": stop_frac,
        "day": np.asarray(daily["day"]),
    }
