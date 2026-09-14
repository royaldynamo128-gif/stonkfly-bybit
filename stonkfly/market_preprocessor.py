"""
stonkfly/market_preprocessor.py
===============================
Efficient market preprocessing, multi-timeframe aggregation, contextual filtering
(BTC/ETH context for the traded symbol), technical feature engineering, and
adaptive information gating to protect the fly brain from unnecessary load.

All features are computed ONLY from completed candles and the current quote —
no future information can enter (verified by tests/test_no_lookahead.py).
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

logger = logging.getLogger("stonkfly.preprocessor")


_ZI_CACHE: dict = {}


def _smooth(values: np.ndarray, alpha: float) -> np.ndarray:
    """First-value-seeded exponential recursion at C speed (scipy.lfilter).

    y[0] = x[0]; y[n] = alpha*x[n] + (1-alpha)*y[n-1].
    Identical math to the original python loop; the per-alpha lfilter_zi
    coefficient is cached (it was 35% of backtest runtime when recomputed).
    """
    values = np.asarray(values, dtype=np.float64)
    if len(values) <= 1:
        return values.copy()
    from scipy.signal import lfilter, lfilter_zi

    coef = _ZI_CACHE.get(alpha)
    if coef is None:
        coef = float(lfilter_zi([alpha], [1.0, -(1.0 - alpha)])[0])
        _ZI_CACHE[alpha] = coef
    zi = np.asarray([coef * float(values[0])], dtype=np.float64)
    y, _ = lfilter([alpha], [1.0, -(1.0 - alpha)], values, zi=zi)
    return y


def _ema(values: np.ndarray, span: int) -> np.ndarray:
    """Standard exponential moving average over a 1-D array."""
    if len(values) == 0:
        return values
    return _smooth(values, 2.0 / (span + 1.0))


def _rma(values: np.ndarray, span: int) -> np.ndarray:
    """Wilder's smoothed moving average (used by RSI/ATR/ADX)."""
    if len(values) == 0:
        return values
    return _smooth(values, 1.0 / span)


def compute_atr(candles: List[Dict[str, float]], span: int = 14) -> float:
    """Average True Range (in price units) over completed candles."""
    if len(candles) < 2:
        return 0.0
    highs = np.array([c["high"] for c in candles], dtype=np.float64)
    lows = np.array([c["low"] for c in candles], dtype=np.float64)
    closes = np.array([c["close"] for c in candles], dtype=np.float64)
    prev_closes = np.r_[closes[0], closes[:-1]]
    tr = np.maximum(highs - lows, np.maximum(np.abs(highs - prev_closes), np.abs(lows - prev_closes)))
    atr = float(_rma(tr, span)[-1])
    return atr if math.isfinite(atr) else 0.0


def compute_rsi(closes: np.ndarray, span: int = 14) -> float:
    """Wilder RSI in [0, 100]."""
    if len(closes) < span + 1:
        return 50.0
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = float(_rma(gains, span)[-1])
    avg_loss = float(_rma(losses, span)[-1])
    if avg_loss <= 1e-12:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    rsi = 100.0 - 100.0 / (1.0 + rs)
    return float(min(100.0, max(0.0, rsi)))


def compute_adx(candles: List[Dict[str, float]], span: int = 14) -> float:
    """ADX trend strength in [0, 100] (Wilder). High = trending, low = ranging."""
    if len(candles) < span + 2:
        return 0.0
    highs = np.array([c["high"] for c in candles], dtype=np.float64)
    lows = np.array([c["low"] for c in candles], dtype=np.float64)
    closes = np.array([c["close"] for c in candles], dtype=np.float64)
    up_move = np.diff(highs)
    down_move = -np.diff(lows)
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    prev_closes = closes[:-1]
    tr = np.maximum(
        highs[1:] - lows[1:],
        np.maximum(np.abs(highs[1:] - prev_closes), np.abs(lows[1:] - prev_closes)),
    )
    atr = _rma(tr, span)
    if atr[-1] <= 1e-12:
        return 0.0
    plus_di = 100.0 * _rma(plus_dm, span) / np.maximum(atr, 1e-12)
    minus_di = 100.0 * _rma(minus_dm, span) / np.maximum(atr, 1e-12)
    dx = 100.0 * np.abs(plus_di - minus_di) / np.maximum(plus_di + minus_di, 1e-12)
    adx = float(_rma(dx, span)[-1])
    return float(min(100.0, max(0.0, adx)))


def propose_signal(features: Dict[str, Any], momentum_threshold: float = 0.0008) -> str:
    """
    Breakout-ignition proposal (BUY/SELL/HOLD) used by the backtester and the
    Cortex training pipeline. In live trading the fly brain's decoded side
    plays this role; both are gated by the same engine + Cortex.

    Selected by train-segment research (2021-2024, 4 symbols): closes that
    break the prior 20-bar extreme WITH a decisive candle body and volume
    confirmation show 54-64% take-profit-before-stop rates at 2:1 geometry,
    versus ~35% for raw momentum / RSI-extreme entries (negative expectancy
    after fees). This is a classic volatility-contraction-breakout pattern,
    chosen on TRAIN data and confirmed on VALIDATION before any holdout use.
    """
    if bool(features.get("breakout_up", False)):
        return "BUY"
    if bool(features.get("breakout_dn", False)):
        return "SELL"
    return "HOLD"


class MarketPreprocessor:
    """
    Processes streaming market feeds into compact, noise-reduced representations.
    Aggregates multi-timeframe candles, filters BTC/ETH context, and gates neural
    execution based on state-change thresholds.
    """

    def __init__(
        self,
        gate_threshold: float = 0.25,
        max_gate_seconds: float = 180.0,
        symbol: str = "XRPUSDT",
    ):
        self.gate_threshold = gate_threshold
        self.max_gate_seconds = max_gate_seconds
        self.symbol = symbol

        self.last_inferred_state: Optional[Dict[str, float]] = None
        self.last_inference_time: float = 0.0
        self.last_neural_decision: Dict[str, Any] = {"side": "HOLD", "gate_active": False}

        # Multi-timeframe candle caches for the primary symbol
        self.candles_1m: List[Dict[str, float]] = []
        self.candles_5m: List[Dict[str, float]] = []
        self.candles_15m: List[Dict[str, float]] = []

    # ------------------------------------------------------------- candles
    def update_candles(self, klines_1m: List[Dict[str, float]]) -> None:
        """Stores 1m candles and constructs 5m and 15m resampled candles."""
        if not klines_1m:
            return
        # Drop the still-forming candle: only completed candles are usable.
        now_ms = int(time.time() * 1000)
        completed = [k for k in klines_1m if k.get("start", 0) + 60_000 <= now_ms]
        if not completed:
            completed = klines_1m[:-1] or []
        self._ingest_candles(completed)

    def update_candles_for_backtest(self, klines_1m: List[Dict[str, float]]) -> None:
        """Backtest variant: the final candle is complete at decision time
        (decisions happen at the candle close), so no wall-clock filtering.
        Skips the display-only 5m/15m resample (features do not use it)."""
        if not klines_1m:
            return
        completed = [k for k in klines_1m if k.get("close", 0) > 0 and k.get("start", 0) > 0]
        if not completed:
            return
        self.candles_1m = completed[-960:]

    def _ingest_candles(self, completed: List[Dict[str, float]]) -> None:
        completed = [k for k in completed if k.get("close", 0) > 0 and k.get("start", 0) > 0]
        if not completed:
            return
        self.candles_1m = completed[-960:]

        # 5m/15m rollups are display/compat artifacts now: features use
        # fixed-horizon momenta. Resample a short tail only (fast path).
        self.candles_5m = self._resample_klines(self.candles_1m[-250:], bucket_seconds=300)[-48:]
        self.candles_15m = self._resample_klines(self.candles_1m[-720:], bucket_seconds=900)[-24:]

    def _resample_klines(self, klines: List[Dict[str, float]], bucket_seconds: int) -> List[Dict[str, float]]:
        buckets: Dict[int, List[Dict[str, float]]] = {}
        for k in klines:
            bucket_start = (k["start"] // 1000 // bucket_seconds) * bucket_seconds * 1000
            if bucket_start not in buckets:
                buckets[bucket_start] = []
            buckets[bucket_start].append(k)

        resampled = []
        for b_time in sorted(buckets.keys()):
            group = buckets[b_time]
            resampled.append({
                "start": b_time,
                "open": group[0]["open"],
                "high": max(c["high"] for c in group),
                "low": min(c["low"] for c in group),
                "close": group[-1]["close"],
                "volume": sum(c["volume"] for c in group),
            })
        return resampled

    # ------------------------------------------------------------- context
    def filter_context(self, btc_snap: Dict[str, Any], eth_snap: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extracts filtered contextual signals from BTC and ETH.
        They are NOT trading targets; strictly market-regime context.
        """
        btc_change = btc_snap.get("pct_change_1m", 0.0)
        eth_change = eth_snap.get("pct_change_1m", 0.0)
        avg_change = (btc_change + eth_change) / 2.0

        if avg_change > 0.25:
            regime = "STRONG_BULL_FLOW"
            bias = 1.0
        elif avg_change < -0.25:
            regime = "STRONG_BEAR_PRESSURE"
            bias = -1.0
        elif avg_change > 0.08:
            regime = "MILD_BULL"
            bias = 0.5
        elif avg_change < -0.08:
            regime = "MILD_BEAR"
            bias = -0.5
        else:
            regime = "NEUTRAL_CONSOLIDATION"
            bias = 0.0

        return {
            "btc_price": btc_snap.get("last", 0.0),
            "btc_change_1m": btc_change,
            "eth_price": eth_snap.get("last", 0.0),
            "eth_change_1m": eth_change,
            "regime": regime,
            "macro_bias": bias,
        }

    # ------------------------------------------------------------- features
    def compute_features(
        self,
        quote: Dict[str, Any],
        orderbook: Dict[str, Any],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Computes normalized technical + structural features for the traded symbol.
        Every input is information available at decision time (no look-ahead).
        """
        price = float(quote.get("last", 0.0) or quote.get("bid", 0.0))
        bid = float(quote.get("bid", price))
        ask = float(quote.get("ask", price))
        spread = max(0.0, ask - bid)
        spread_bps = (spread / price * 10000.0) if price > 0 else 0.0

        imbalance = float(orderbook.get("imbalance", 0.0))
        book_depth = float(orderbook.get("total_depth", 0.0))

        closes = np.array([c["close"] for c in self.candles_1m], dtype=np.float64)
        volumes = np.array([c["volume"] for c in self.candles_1m], dtype=np.float64)
        close_now = float(closes[-1]) if len(closes) else price

        if len(closes) > 5:
            returns = np.diff(closes) / closes[:-1]
            # Volatility as the RMS of recent 1m returns (fraction of price).
            volatility_pct = float(np.sqrt(np.mean(returns[-30:] ** 2))) if len(returns) >= 30 else float(np.std(returns))
            momentum_5m = float((closes[-1] - closes[-6]) / closes[-6]) if len(closes) >= 6 else 0.0
        else:
            volatility_pct = 0.001
            momentum_5m = 0.0

        # ATR: fast (1m microstructure) and slow (trade-geometry horizon).
        # The slow ATR (RMA-105 over 1m true range ~= 15m-scale range) defines
        # stop/target distances; 1m-scale targets cannot clear round-trip
        # friction. Both are exactly reproducible by the vectorized trainer
        # (stonkfly.features_fast) — verified by tests/test_no_lookahead.py.
        atr_price = compute_atr(self.candles_1m, span=14)
        atr_pct = (atr_price / price) if price > 0 else 0.0
        atr_slow_price = compute_atr(self.candles_1m, span=105)
        atr_slow_pct = (atr_slow_price / price) if price > 0 else 0.0

        rsi_14 = compute_rsi(closes, span=14) if len(closes) > 14 else 50.0

        # EMA trend structure on 1m
        if len(closes) >= 26:
            ema_fast = float(_ema(closes, 9)[-1])
            ema_slow = float(_ema(closes, 26)[-1])
            ema_slope = float((ema_fast - ema_slow) / ema_slow) if ema_slow > 0 else 0.0
        else:
            ema_fast = ema_slow = float(closes[-1]) if len(closes) else price
            ema_slope = 0.0

        # ADX trend strength on 1m
        adx_14 = compute_adx(self.candles_1m, span=14)

        # Fixed-horizon momenta (shift-based: exactly reproducible by the
        # vectorized trainer — no partial-bucket resample ambiguity).
        def _mom(n: int) -> float:
            return float((closes[-1] - closes[-1 - n]) / closes[-1 - n]) * 100.0 if len(closes) > n else 0.0

        momentum_30m = _mom(30)
        momentum_60m = _mom(60)
        momentum_240m = _mom(240)   # ~4h trend
        momentum_360m = _mom(360)   # ~6h trend
        # Backward-compatible aliases
        trend_5m = momentum_240m
        trend_15m = momentum_360m
        # Candle anatomy of the last completed bar: body ratio + range position
        body_ratio = 0.0
        range_position = 0.5
        prior_hi20 = prior_lo20 = 0.0
        if self.candles_1m:
            lc = self.candles_1m[-1]
            rng = lc["high"] - lc["low"]
            body_ratio = abs(lc["close"] - lc["open"]) / rng if rng > 0 else 0.0
            if len(closes) >= 20:
                hi20 = max(c["high"] for c in self.candles_1m[-20:])
                lo20 = min(c["low"] for c in self.candles_1m[-20:])
                range_position = (lc["close"] - lo20) / (hi20 - lo20) if hi20 > lo20 else 0.5
            # Prior 20-bar extremes EXCLUDING the current (decision) bar
            if len(self.candles_1m) >= 21:
                prior = self.candles_1m[-21:-1]
                prior_hi20 = max(c["high"] for c in prior)
                prior_lo20 = min(c["low"] for c in prior)

        # Volume z-score (activity filter)
        if len(volumes) >= 20:
            v_mean = float(np.mean(volumes[-20:]))
            v_std = float(np.std(volumes[-20:]))
            volume_z = float((volumes[-1] - v_mean) / v_std) if v_std > 1e-9 else 0.0
        else:
            volume_z = 0.0

        # Breakout-ignition flags: close beyond prior 20-bar extreme with a
        # decisive body and above-average participation.
        vol_ok = volume_z > 0.5
        body_ok = body_ratio > 0.5
        breakout_up = bool(prior_hi20 > 0 and close_now > prior_hi20 and body_ok and vol_ok)
        breakout_dn = bool(prior_lo20 > 0 and close_now < prior_lo20 and body_ok and vol_ok)

        # Refined market regime classification (trend/range/volatile)
        regime = context.get("regime", "NEUTRAL_CONSOLIDATION")
        if adx_14 >= 25.0:
            market_state = "TREND_UP" if ema_slope >= 0 else "TREND_DOWN"
        elif volatility_pct < 0.0008:  # < 0.08% per 1m bar
            market_state = "LOW_VOLATILITY_CHOP"
        elif volatility_pct > 0.005:  # > 0.5% per 1m bar
            market_state = "HIGH_VOLATILITY"
        else:
            market_state = "RANGE"
        if regime == "NEUTRAL_CONSOLIDATION" and market_state == "RANGE" and abs(momentum_5m * 100.0) < 0.10:
            market_state = "LOW_VOLATILITY_CHOP"

        return {
            "price": price,
            "bid": bid,
            "ask": ask,
            "spread": spread,
            "spread_bps": spread_bps,
            "imbalance": imbalance,
            "book_depth": book_depth,
            "volatility": volatility_pct * 100.0,      # percent per 1m bar
            "volatility_pct": volatility_pct,           # fraction per 1m bar
            "atr": atr_price,
            "atr_pct": atr_pct,
            "atr_slow": atr_slow_price,
            "atr_slow_pct": atr_slow_pct,
            "atr_15m_pct": atr_slow_pct,  # backward-compatible alias
            "rsi": rsi_14,
            "ema_slope": ema_slope,
            "adx": adx_14,
            "momentum_5m": momentum_5m * 100.0,         # percent over ~5 bars
            "trend_5m": trend_5m,
            "trend_15m": trend_15m,
            "momentum_30m": momentum_30m,
            "momentum_60m": momentum_60m,
            "momentum_240m": momentum_240m,
            "momentum_360m": momentum_360m,
            "body_ratio": body_ratio,
            "range_position": range_position,
            "volume_z": volume_z,
            "context_bias": context.get("macro_bias", 0.0),
            "context_regime": regime,
            "market_state": market_state,
            "prior_hi20": prior_hi20,
            "prior_lo20": prior_lo20,
            "breakout_up": breakout_up,
            "breakout_dn": breakout_dn,
        }

    # ------------------------------------------------------------- gating
    def evaluate_gate(self, features: Dict[str, Any], now: float) -> Tuple[bool, float]:
        """
        Adaptive Information Gate: evaluates whether the market state has
        materially changed relative to the last neural observation.
        Returns: (should_infer, state_delta)
        """
        if self.last_inferred_state is None:
            return True, 1.0

        time_since_last = now - self.last_inference_time
        if time_since_last >= self.max_gate_seconds:
            return True, 1.0  # Periodic refresh requirement

        prev = self.last_inferred_state
        price_delta = abs(features["price"] - prev["price"]) / max(0.0001, prev["price"]) * 100.0
        imbalance_delta = abs(features["imbalance"] - prev["imbalance"])
        volatility_delta = abs(features["volatility"] - prev["volatility"])
        context_delta = abs(features["context_bias"] - prev["context_bias"])

        composite_delta = (
            (price_delta * 3.0)
            + (imbalance_delta * 0.5)
            + (volatility_delta * 0.2)
            + (context_delta * 0.3)
        )

        should_infer = composite_delta >= self.gate_threshold
        return should_infer, composite_delta

    def commit_inference(self, features: Dict[str, Any], neural_output: Dict[str, Any], now: float) -> None:
        """Records the state at which neural inference was performed."""
        self.last_inferred_state = {
            "price": features["price"],
            "imbalance": features["imbalance"],
            "volatility": features["volatility"],
            "context_bias": features["context_bias"],
        }
        self.last_inference_time = now
        self.last_neural_decision = dict(neural_output)
