"""
stonkfly/bybit_market.py
========================
High-performance Bybit Demo market feed with real-time WebSocket streaming,
multi-timeframe XRP aggregation, orderbook depth imbalance, and BTC/ETH filtered context.
Generates structured 320x180 composite RGB frames for the Virtual Fly Brain.
"""

from __future__ import annotations

import logging
import time
from decimal import Decimal
from typing import Any, Dict, List, Optional

import numpy as np
from .bybit_client import BybitDemoClient
from .bybit_ws import BybitDemoWebSocket
from .composite_display import generate_composite_frame
from .config import D
from .market import Quote
from .market_preprocessor import MarketPreprocessor

logger = logging.getLogger("stonkfly.bybit_market")


class BybitMarket:
    """
    Real-time market data feed for Bybit Demo Trading.
    Combines WebSocket streaming with REST fallback and adaptive information gating.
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

        # WebSocket Streaming & Preprocessor
        self.ws: Optional[BybitDemoWebSocket] = None
        if use_ws:
            self.ws = BybitDemoWebSocket()
            self.ws.start()

        self.preprocessor = MarketPreprocessor(gate_threshold=0.25, max_gate_seconds=180.0)
        self.last_features: Dict[str, Any] = {}
        self.last_context: Dict[str, Any] = {}
        self.last_gate_status: Dict[str, Any] = {"should_infer": True, "delta": 1.0}

    def close(self) -> None:
        if self.ws:
            self.ws.stop()

    def snapshot(self) -> Dict[str, Quote]:
        result = {}
        ws_snap = self.ws.get_snapshot() if self.ws else None

        for product in self.products:
            # 0. Initialize history if empty
            if not self.history[product]:
                kline_res = self.client.fetch_klines(symbol=product, interval="1", limit=60)
                if kline_res.get("status") == "ok":
                    raw_list = kline_res.get("result", {}).get("list", [])
                    sorted_candles = sorted(raw_list, key=lambda c: int(c[0]))
                    self.history[product] = [float(c[4]) for c in sorted_candles]

            # 1. Fetch metadata if missing
            if product not in self.meta:
                info = self.client.fetch_instrument_info(symbol=product)
                lot_filter = info.get("lotSizeFilter", {})
                price_filter = info.get("priceFilter", {})
                self.meta[product] = {
                    "base_increment": D(lot_filter.get("qtyStep", "0.1")),
                    "quote_increment": D(price_filter.get("tickSize", "0.0001")),
                    "price_increment": D(price_filter.get("tickSize", "0.0001")),
                    "min_base": D(lot_filter.get("minOrderQty", "0.1")),
                    "min_quote": D(lot_filter.get("minNotionalValue", "5.0")),
                }

            meta = self.meta[product]
            bid_price, ask_price = 0.0, 0.0

            # 2. Try WebSocket feed first
            if ws_snap and ws_snap["connected"] and product == "XRPUSDT":
                xrp = ws_snap["xrp"]
                if xrp["bid"] > 0 and xrp["ask"] > 0:
                    bid_price = xrp["bid"]
                    ask_price = xrp["ask"]
                # Update klines
                if ws_snap["klines_1m"]:
                    self.preprocessor.update_candles(ws_snap["klines_1m"])

            # 3. Fallback to REST if WS quote not ready
            if bid_price <= 0 or ask_price <= 0:
                tick_res = self.client.fetch_ticker(symbol=product)
                if tick_res.get("status") == "ok":
                    items = tick_res.get("result", {}).get("list", [])
                    if items:
                        t = items[0]
                        b_str = t.get("bid1Price") or t.get("lastPrice")
                        a_str = t.get("ask1Price") or t.get("lastPrice")
                        bid_price = float(b_str or 0.0)
                        ask_price = float(a_str or 0.0)

            if bid_price <= 0 or ask_price <= 0:
                # Emergency fallback if API offline
                bid_price, ask_price = 1.3550, 1.3552

            bid = D(f"{bid_price:.4f}")
            ask = D(f"{ask_price:.4f}")
            if ask < bid:
                ask = bid

            now_ts = time.time()
            quote = Quote(
                product=product,
                bid=bid,
                ask=ask,
                timestamp=now_ts,
                base_increment=meta["base_increment"],
                quote_increment=meta["quote_increment"],
                price_increment=meta["price_increment"],
                minimum_quote=meta["min_quote"],
                minimum_base=meta["min_base"],
            )
            result[product] = quote

            # Update preprocessor features and context
            if ws_snap and product == "XRPUSDT":
                ctx = self.preprocessor.filter_context(ws_snap["btc"], ws_snap["eth"])
                feats = self.preprocessor.compute_features(ws_snap["xrp"], ws_snap["orderbook"], ctx)
                should_infer, delta = self.preprocessor.evaluate_gate(feats, now_ts)
                self.last_features = feats
                self.last_context = ctx
                self.last_gate_status = {"should_infer": should_infer, "delta": delta}

        return result

    def record(self, quotes: Dict[str, Quote]) -> None:
        for p, q in quotes.items():
            mid = float((q.bid + q.ask) / 2)
            self.history[p].append(mid)
            self.history[p] = self.history[p][-120:]

    def get_frame(self, product: str, quotes: Dict[str, Quote]) -> np.ndarray:
        """Renders 320x180 composite RGB sensory canvas for the fly brain."""
        q = quotes[product]
        bid = float(q.bid)
        ask = float(q.ask)

        candles = self.preprocessor.candles_1m
        if not candles and self.history[product]:
            # Convert raw price history into synthetic 1m candles for visualization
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
