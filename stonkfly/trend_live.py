"""
stonkfly/trend_live.py
======================
Live daily-trend monitor: fetches daily klines from Bybit (public endpoint)
and computes the Donchian-20d breakout state via stonkfly.trend (the SINGLE
shared implementation). Refreshed at most once per hour; used by the run
loop to propose trend entries and to gate fly-brain proposals by trend
alignment (veto-only).
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

import numpy as np

from .trend import compute_trend_state, trend_features_frame, daily_ohlc_from_1m

logger = logging.getLogger("stonkfly.trend_live")

DAY_MS = 86_400_000
REFRESH_SECONDS = 3600.0


class DailyTrendMonitor:
    def __init__(self, client, symbol: str, cache_dir: Optional[str] = None):
        self.client = client
        self.symbol = symbol
        self._last_fetch = 0.0
        self._state = None
        self._daily: Optional[Dict[str, np.ndarray]] = None

    def _fetch_daily(self) -> Optional[Dict[str, np.ndarray]]:
        res = self.client.fetch_klines(symbol=self.symbol, interval="D", limit=200)
        if res.get("status") != "ok":
            return None
        raw = res.get("result", {}).get("list", [])
        if len(raw) < 30:
            return None
        rows = sorted(raw, key=lambda c: int(c[0]))
        day = np.array([int(c[0]) for c in rows], dtype=np.int64)
        # Bybit daily klines are [start, open, high, low, close, volume, turnover]
        o = np.array([float(c[1]) for c in rows], dtype=np.float64)
        h = np.array([float(c[2]) for c in rows], dtype=np.float64)
        l = np.array([float(c[3]) for c in rows], dtype=np.float64)
        c = np.array([float(c[4]) for c in rows], dtype=np.float64)
        if np.any(c <= 0):
            return None
        # The last daily candle may still be forming: drop it (completed only)
        return {"day": day[:-1], "open": o[:-1], "high": h[:-1], "low": l[:-1], "close": c[:-1]}

    def refresh(self, force: bool = False) -> Optional[Dict[str, Any]]:
        now = time.time()
        if not force and self._state is not None and (now - self._last_fetch) < REFRESH_SECONDS:
            return self._state_dict()
        daily = self._fetch_daily()
        if daily is None:
            logger.warning("Daily klines unavailable for %s; keeping previous state", self.symbol)
            return self._state_dict()
        self._daily = daily
        self._state = compute_trend_state(daily)
        self._last_fetch = now
        return self._state_dict()

    def _state_dict(self) -> Optional[Dict[str, Any]]:
        if self._state is None:
            return None
        return {
            "date_ms": self._state.date_ms,
            "close": self._state.close,
            "prior_high_20d": self._state.prior_high_20d,
            "prior_low_20d": self._state.prior_low_20d,
            "atr_daily": self._state.atr_daily,
            "ema20d": self._state.ema20d,
            "mom7d": self._state.mom7d,
            "signal": self._state.signal,
            "stop_frac": self._state.stop_frac,
            "target_notional_frac": self._state.target_notional_frac,
        }

    def allows_side(self, side: str) -> bool:
        """Veto-only alignment gate: fly-brain BUY proposals are allowed when
        the daily trend is not SHORT (and vice versa)."""
        st = self._state_dict()
        if st is None:
            return True  # no state -> do not veto (fail-open for proposals; sizing stays bounded)
        if st["signal"] == "LONG":
            return side != "SELL"
        if st["signal"] == "SHORT":
            return side != "BUY"
        # No active breakout: allow only continuation WITH the 20d EMA slope
        if st["close"] >= st["ema20d"]:
            return side != "SELL"
        return side != "BUY"
