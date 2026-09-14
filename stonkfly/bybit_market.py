"""
stonkfly/bybit_market.py
========================
Bybit market feed with real-time WebSocket streaming, multi-timeframe
aggregation, orderbook depth imbalance, and BTC/ETH filtered context.
Generates the structured 320x180 composite RGB frames for the fly brain.

v2 fixes:
  - CRITICAL: removed the fabricated fallback quote (old code silently
    traded on hardcoded 1.3550/1.3552 prices when the API was offline).
    Now the snapshot raises MarketDataUnavailable and the run loop skips
    the tick — the bot never trades on invented prices.
  - Primary symbol is configurable; features, gating and the composite
    frame work for ANY linear symbol (was hardcoded to XRPUSDT, which
    silently disabled the cost-hurdle for every other symbol).
  - Quote staleness guard: quotes older than 30s are refused.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np
from .bybit_client import BybitDemoClient
from .bybit_ws import BybitDemoWebSocket
from .composite_display import generate_composite_frame
from .config import D
from .market import Quote
from .market_preprocessor import MarketPreprocessor

logger = logging.getLogger("stonkfly.bybit_market")

MAX_QUOTE_AGE_SECONDS = 30.0


class MarketDataUnavailable(RuntimeError):
    """Raised when no fresh, real market quote can be obtained."""


class BybitMarket:
    """
    Real-time market data feed for Bybit (demo trading consumes live prices).
    Combines WebSocket streaming with REST fallback and adaptive information
    gating. Never fabricates prices.
    """

    def __init__(
        self,
        products: List[str] = ("XRPUSDT",),
        client: Optional[BybitDemoClient] = None,
        use_ws: bool = True,
    ):
        self.products = [p.replace("-", "").replace("/", "").upper() for p in products]
        self.primary_symbol = self.products[0] if self.products else "XRPUSDT"
        self.client = client or BybitDemoClient()
        self.meta: Dict[str, Dict[str, Any]] = {}
        self.history: Dict[str, List[float]] = {p: [] for p in self.products}

        self.ws: Optional[BybitDemoWebSocket] = None
        if use_ws:
            self.ws = BybitDemoWebSocket(primary_symbol=self.primary_symbol)
            self.ws.start()

        self.preprocessor = MarketPreprocessor(
            gate_threshold=0.25,
            max_gate_seconds=180.0,
            symbol=self.primary_symbol,
        )
        self.last_features: Dict[str, Any] = {}
        self.last_context: Dict[str, Any] = {}
        self.last_gate_status: Dict[str, Any] = {"should_infer": True, "delta": 1.0}
        self._consecutive_failures = 0

    def close(self) -> None:
        if self.ws:
            self.ws.stop()

    # ------------------------------------------------------------------ util
    def _load_meta(self, product: str) -> Dict[str, Any]:
        info = self.client.fetch_instrument_info(symbol=product)
        lot_filter = info.get("lotSizeFilter", {}) or {}
        price_filter = info.get("priceFilter", {}) or {}
        meta = {
            "base_increment": D(lot_filter.get("qtyStep", "0.1")),
            "quote_increment": D(price_filter.get("tickSize", "0.0001")),
            "price_increment": D(price_filter.get("tickSize", "0.0001")),
            "min_base": D(lot_filter.get("minOrderQty", "0.1")),
            "min_quote": D(lot_filter.get("minNotionalValue", "5.0")),
            "max_order_qty": float(lot_filter.get("maxOrderQty", "0") or 0),
            "tick_size": float(price_filter.get("tickSize", "0.0001") or 0.0001),
            "qty_step": float(lot_filter.get("qtyStep", "0.1") or 0.1),
        }
        return meta

    def _fetch_rest_quote(self, product: str) -> tuple[float, float]:
        tick_res = self.client.fetch_ticker(symbol=product)
        if tick_res.get("status") == "ok":
            items = tick_res.get("result", {}).get("list", [])
            if items:
                t = items[0]
                b_str = t.get("bid1Price") or t.get("lastPrice")
                a_str = t.get("ask1Price") or t.get("lastPrice")
                bid_price = float(b_str or 0.0)
                ask_price = float(a_str or 0.0)
                if bid_price > 0 and ask_price > 0:
                    return bid_price, ask_price
        return 0.0, 0.0

    # ------------------------------------------------------------------ core
    def snapshot(self) -> Dict[str, Quote]:
        result = {}
        ws_snap = self.ws.get_snapshot() if self.ws else None
        primary = self.primary_symbol

        for product in self.products:
            # 0. Seed price history from real klines once
            if not self.history[product]:
                kline_res = self.client.fetch_klines(symbol=product, interval="1", limit=1000)
                if kline_res.get("status") == "ok":
                    raw_list = kline_res.get("result", {}).get("list", [])
                    sorted_candles = sorted(raw_list, key=lambda c: int(c[0]))
                    self.history[product] = [float(c[4]) for c in sorted_candles if float(c[4]) > 0]

            # 1. Instrument metadata (cached)
            if product not in self.meta:
                self.meta[product] = self._load_meta(product)
            meta = self.meta[product]

            bid_price, ask_price = 0.0, 0.0

            # 2. WebSocket feed first (primary symbol only)
            if ws_snap and ws_snap["connected"] and product == primary:
                q = ws_snap["primary"]
                quote_age = time.time() - q.get("updated", 0.0)
                if q["bid"] > 0 and q["ask"] > 0 and quote_age <= MAX_QUOTE_AGE_SECONDS:
                    bid_price, ask_price = q["bid"], q["ask"]
                if ws_snap["klines_1m"]:
                    self.preprocessor.update_candles(ws_snap["klines_1m"])

            # 3. REST fallback
            if bid_price <= 0 or ask_price <= 0:
                bid_price, ask_price = self._fetch_rest_quote(product)

            # 4. NO FABRICATED PRICES. Refuse the tick instead.
            if bid_price <= 0 or ask_price <= 0:
                self._consecutive_failures += 1
                raise MarketDataUnavailable(
                    f"No live quote for {product} (WS={'up' if ws_snap and ws_snap['connected'] else 'down'}, "
                    f"REST failed, failures={self._consecutive_failures})"
                )
            self._consecutive_failures = 0

            bid = D(f"{bid_price:.6f}".rstrip("0").rstrip(".") or "0")
            ask = D(f"{ask_price:.6f}".rstrip("0").rstrip(".") or "0")
            if ask < bid:
                ask = bid

            quote = Quote(
                product=product,
                bid=bid,
                ask=ask,
                timestamp=time.time(),
                base_increment=meta["base_increment"],
                quote_increment=meta["quote_increment"],
                price_increment=meta["price_increment"],
                minimum_quote=meta["min_quote"],
                minimum_base=meta["min_base"],
            )
            result[product] = quote

            # 5. Features + context + gating (primary symbol only)
            if product == primary:
                ctx = self.preprocessor.filter_context(ws_snap["btc"], ws_snap["eth"]) if ws_snap else {
                    "btc_price": 0.0, "btc_change_1m": 0.0, "eth_price": 0.0,
                    "eth_change_1m": 0.0, "regime": "NEUTRAL_CONSOLIDATION", "macro_bias": 0.0,
                }
                quote_dict = dict(ws_snap["primary"]) if ws_snap else {}
                quote_dict.setdefault("bid", bid_price)
                quote_dict.setdefault("ask", ask_price)
                if not quote_dict.get("last"):
                    quote_dict["last"] = (bid_price + ask_price) / 2.0
                book = dict(ws_snap["orderbook"]) if ws_snap else {}
                book.setdefault("imbalance", 0.0)
                book.setdefault("total_depth", 0.0)

                feats = self.preprocessor.compute_features(quote_dict, book, ctx)
                should_infer, delta = self.preprocessor.evaluate_gate(feats, time.time())
                self.last_features = feats
                self.last_context = ctx
                self.last_gate_status = {"should_infer": should_infer, "delta": delta}

        return result

    def record(self, quotes: Dict[str, Quote]) -> None:
        for p, q in quotes.items():
            mid = float((q.bid + q.ask) / 2)
            if mid > 0:
                self.history[p].append(mid)
                self.history[p] = self.history[p][-240:]

    def get_frame(self, product: str, quotes: Dict[str, Quote]) -> np.ndarray:
        """Renders the 320x180 composite RGB sensory canvas for the fly brain."""
        q = quotes[product]
        bid = float(q.bid)
        ask = float(q.ask)

        candles = self.preprocessor.candles_1m
        if not candles and self.history[product]:
            # Convert raw price history into synthetic candles (visualization only)
            candles = [
                {"open": p, "high": p * 1.0005, "low": p * 0.9995, "close": p, "volume": 100}
                for p in self.history[product][-30:]
            ]

        imbalance = self.last_features.get("imbalance", 0.0)
        volatility = self.last_features.get("volatility", 0.1)

        return generate_composite_frame(
            product=product,
            xrp_candles=candles,
            bid=bid,
            ask=ask,
            imbalance=imbalance,
            volatility=volatility,
            context=self.last_context,
        )
