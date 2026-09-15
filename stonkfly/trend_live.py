"""
stonkfly/trend_live.py
======================
Live daily-trend monitor: fetches daily klines from Bybit (public endpoint)
and computes the Donchian-20d breakout state via stonkfly.trend (the SINGLE
shared implementation). Refreshed at most once per hour; used by the run
loop to propose trend entries and to gate fly-brain proposals by trend
alignment (veto-only).

v3 additions (long/short intelligence phase):
  - Builds the live CONDITION CONTEXT (trend/btc regime, momentum state,
    liquidation-cascade proxy, volatility/volume terciles, distance to the
    20d range) from completed daily candles.
  - Applies the validated DirectionPolicy (models/direction_policy.json) as
    an additional veto-only gate on every proposal (trend engine's own and
    the fly brain's), with the decision + reason surfaced to telemetry.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .trend import compute_trend_state, trend_features_frame, daily_ohlc_from_1m

logger = logging.getLogger("stonkfly.trend_live")

DAY_MS = 86_400_000
REFRESH_SECONDS = 3600.0


class DailyTrendMonitor:
    def __init__(self, client, symbol: str, cache_dir: Optional[str] = None,
                 direction_policy=None):
        self.client = client
        self.symbol = symbol
        self._last_fetch = 0.0
        self._state = None
        self._daily: Optional[Dict[str, np.ndarray]] = None
        self._btc_daily: Optional[Dict[str, np.ndarray]] = None
        self._funding_rate: Optional[float] = None
        self.direction_policy = direction_policy  # DirectionPolicy or None

    def _fetch_daily(self, symbol: Optional[str] = None) -> Optional[Dict[str, np.ndarray]]:
        symbol = symbol or self.symbol
        res = self.client.fetch_klines(symbol=symbol, interval="D", limit=200)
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
        v = np.array([float(c[5]) for c in rows], dtype=np.float64)
        if np.any(c <= 0):
            return None
        # The last daily candle may still be forming: drop it (completed only)
        return {
            "day": day[:-1], "open": o[:-1], "high": h[:-1],
            "low": l[:-1], "close": c[:-1], "volume": v[:-1],
        }

    def _fetch_funding(self) -> Optional[float]:
        """Latest funding rate for the symbol (graceful: None on failure)."""
        try:
            res = self.client.fetch_funding_rate(self.symbol)  # type: ignore[attr-defined]
            if isinstance(res, dict):
                r = res.get("result", {}).get("fundingRate")
                if r is not None:
                    return float(r)
        except Exception:
            pass
        return None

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
        # BTC reference regime (market-wide risk factor); own regime for BTC
        if self.symbol != "BTCUSDT":
            self._btc_daily = self._fetch_daily("BTCUSDT") or self._btc_daily
        else:
            self._btc_daily = daily
        self._funding_rate = self._fetch_funding()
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

    # ------------------------------------------------------------- conditions
    def condition_context(self) -> Dict[str, Any]:
        """Live condition values for the DirectionPolicy (all from completed
        daily candles; funding best-effort)."""
        from .direction_intel import build_daily_conditions

        if self._daily is None or len(self._daily.get("close", [])) < 30:
            return {}
        daily = self._daily
        n = len(daily["close"])
        # funding: known at decision time (latest fix)
        fr = np.full(n, self._funding_rate if self._funding_rate is not None else 0.0)
        btc = self._btc_daily
        btc_aligned = None
        if btc is not None:
            # align BTC series to the traded symbol's day grid (last common day)
            m = min(len(btc["close"]), n)
            if m >= 30:
                btc_aligned = {k: btc[k][len(btc[k]) - m:] for k in
                               ("day", "open", "high", "low", "close", "volume")}
                daily = {k: daily[k][n - m:] for k in
                         ("day", "open", "high", "low", "close", "volume")}
                fr = fr[n - m:]
        cond = build_daily_conditions(
            daily, funding_rate=fr, taker_buy_ratio=None, btc_daily=btc_aligned,
        )
        return {k: str(cond[k][-1]) for k in cond if k in (
            "trend_regime", "btc_regime", "mtf_align", "momentum_state",
            "funding_state", "liq_pressure", "liq_side", "dist_range",
            "vol_tercile", "volume_tercile",
        )}

    # ------------------------------------------------------------- policy gate
    def policy_verdict(self, side: str) -> Dict[str, Any]:
        """DirectionPolicy verdict for a proposed side. Fail-open ONLY when no
        policy is loaded or no context is available (documented)."""
        if self.direction_policy is None:
            return {"applied": False, "allowed": True, "preferred": "BOTH",
                    "reason": "no direction policy loaded"}
        ctx = self.condition_context()
        if not ctx:
            return {"applied": False, "allowed": True, "preferred": "BOTH",
                    "reason": "condition context unavailable; policy not applied"}
        allowed, reason = self.direction_policy.decide(side, ctx)
        return {
            "applied": True,
            "allowed": bool(allowed),
            "preferred": self.direction_policy.preferred(ctx),
            "reason": reason,
            "context": ctx,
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
