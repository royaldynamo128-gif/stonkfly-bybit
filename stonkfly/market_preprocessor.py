"""
stonkfly/market_preprocessor.py
===============================
Efficient market preprocessing, multi-timeframe aggregation, contextual filtering
(BTC/ETH filtered for XRP relevance), and adaptive information gating to protect
the fly brain from unnecessary computational load.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

logger = logging.getLogger("stonkfly.preprocessor")


class MarketPreprocessor:
    """
    Processes streaming market feeds into compact, noise-reduced representations.
    Aggregates multi-timeframe XRP candles, filters BTC/ETH context, and
    gates neural execution based on state change thresholds.
    """

    def __init__(
        self,
        gate_threshold: float = 0.25,
        max_gate_seconds: float = 180.0,
    ):
        self.gate_threshold = gate_threshold
        self.max_gate_seconds = max_gate_seconds

        self.last_inferred_state: Optional[Dict[str, float]] = None
        self.last_inference_time: float = 0.0
        self.last_neural_decision: Dict[str, Any] = {"side": "HOLD", "gate_active": False}

        # Multi-timeframe candle caches for XRP
        self.candles_1m: List[Dict[str, float]] = []
        self.candles_5m: List[Dict[str, float]] = []
        self.candles_15m: List[Dict[str, float]] = []

    def update_candles(self, klines_1m: List[Dict[str, float]]) -> None:
        """Stores 1m candles and constructs 5m and 15m resampled candles."""
        if not klines_1m:
            return
        self.candles_1m = klines_1m[-60:]

        # Resample to 5m candles
        self.candles_5m = self._resample_klines(self.candles_1m, bucket_seconds=300)[-24:]
        # Resample to 15m candles
        self.candles_15m = self._resample_klines(self.candles_1m, bucket_seconds=900)[-12:]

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

    def filter_context(self, btc_snap: Dict[str, Any], eth_snap: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extracts filtered contextual signals from BTC and ETH.
        Does NOT treat them as trading targets; strictly identifies market regime.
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

    def compute_features(
        self,
        xrp_quote: Dict[str, Any],
        orderbook: Dict[str, Any],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Computes normalized technical and structural features for XRP, including
        multi-timeframe trends, volatility estimation, and chop regime identification.
        """
        price = float(xrp_quote.get("last", 0.0) or xrp_quote.get("bid", 0.0))
        bid = float(xrp_quote.get("bid", price))
        ask = float(xrp_quote.get("ask", price))
        spread = max(0.0, ask - bid)
        spread_bps = (spread / price * 10000.0) if price > 0 else 0.0

        imbalance = float(orderbook.get("imbalance", 0.0))

        # Volatility from recent 1m candles
        closes = [c["close"] for c in self.candles_1m]
        if len(closes) > 5:
            returns = np.diff(closes) / closes[:-1]
            volatility = float(np.std(returns)) * 100.0
            momentum_5m = float((closes[-1] - closes[max(0, len(closes) - 5)]) / closes[max(0, len(closes) - 5)]) * 100.0
        else:
            volatility = 0.10
            momentum_5m = 0.0

        # Multi-timeframe trend analysis (1m, 5m, 15m)
        trend_15m = 0.0
        if self.candles_15m and len(self.candles_15m) > 1:
            c15 = [c["close"] for c in self.candles_15m]
            trend_15m = float((c15[-1] - c15[0]) / c15[0]) * 100.0

        # Refine regime: detect low-volatility chop (where trading fees destroy scalps)
        regime = context.get("regime", "NEUTRAL_CONSOLIDATION")
        if regime == "NEUTRAL_CONSOLIDATION" and volatility < 0.15 and abs(momentum_5m) < 0.10:
            regime = "LOW_VOLATILITY_CHOP"

        return {
            "price": price,
            "bid": bid,
            "ask": ask,
            "spread": spread,
            "spread_bps": spread_bps,
            "imbalance": imbalance,
            "volatility": volatility,
            "volatility_pct": volatility / 100.0,
            "momentum_5m": momentum_5m,
            "trend_15m": trend_15m,
            "context_bias": context.get("macro_bias", 0.0),
            "context_regime": regime,
        }

    def evaluate_gate(self, features: Dict[str, Any], now: float) -> Tuple[bool, float]:
        """
        Adaptive Information Gate:
        Evaluates whether current market state has materially changed relative to
        the last neural observation state.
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

        # Composite change metric
        composite_delta = (
            (price_delta * 3.0)
            + (imbalance_delta * 0.5)
            + (volatility_delta * 0.2)
            + (context_delta * 0.3)
        )

        should_infer = composite_delta >= self.gate_threshold
        return should_infer, composite_delta

    def commit_inference(self, features: Dict[str, Any], neural_output: Dict[str, Any], now: float) -> None:
        """Records state at which neural inference was performed."""
        self.last_inferred_state = {
            "price": features["price"],
            "imbalance": features["imbalance"],
            "volatility": features["volatility"],
            "context_bias": features["context_bias"],
        }
        self.last_inference_time = now
        self.last_neural_decision = dict(neural_output)
