"""
stonkfly/bybit_ws.py
===================
Real-time public WebSocket market feed client for Bybit V5 Linear.
Subscribes to live tickers, orderbook depth, and 1m klines for the PRIMARY
trading symbol (any linear contract), plus contextual feeds for BTCUSDT and
ETHUSDT.

v2 changes:
  - Primary symbol is configurable (was hardcoded XRPUSDT).
  - Orderbook depth 50 (was 1) for a meaningful imbalance signal.
  - Kline subscription follows the primary symbol.
  - Quote staleness guard: `is_connected()` requires a fresh message.

Hard Safety Rules (unchanged):
  - Read-only public channels; no API keys transmitted.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Dict, List, Optional
import websocket

logger = logging.getLogger("stonkfly.bybit_ws")

# Bybit Demo Trading executes orders against live production market prices.
WS_PUBLIC_URL = "wss://stream.bybit.com/v5/public/linear"


class BybitDemoWebSocket:
    """
    Background WebSocket thread for streaming Bybit linear public market data.
    Maintains thread-safe in-memory cache for the primary symbol, BTC and ETH.
    """

    def __init__(self, url: str = WS_PUBLIC_URL, primary_symbol: str = "XRPUSDT"):
        self.url = url
        self.primary = primary_symbol.upper()
        self._ws: Optional[websocket.WebSocketApp] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._running = False
        self._connected = False
        self._last_msg_time = 0.0

        # Cached market state for the primary symbol
        self.quote: Dict[str, Any] = {
            "bid": 0.0,
            "ask": 0.0,
            "last": 0.0,
            "mark": 0.0,
            "bid_size": 0.0,
            "ask_size": 0.0,
            "funding": 0.0,
            "updated": 0.0,
        }
        self.orderbook: Dict[str, Any] = {
            "bids": [],
            "asks": [],
            "imbalance": 0.0,   # (bid_vol - ask_vol) / (bid_vol + ask_vol)
            "spread": 0.0,
            "total_depth": 0.0,
            "updated": 0.0,
        }
        self.btc: Dict[str, Any] = {
            "last": 0.0,
            "history": [],
            "pct_change_1m": 0.0,
            "updated": 0.0,
        }
        self.eth: Dict[str, Any] = {
            "last": 0.0,
            "history": [],
            "pct_change_1m": 0.0,
            "updated": 0.0,
        }
        self.klines_1m: List[Dict[str, float]] = []

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="bybit-ws-feed")
        self._thread.start()
        logger.info("Bybit WebSocket worker started (primary=%s).", self.primary)

    def stop(self) -> None:
        self._running = False
        if self._ws:
            try:
                self._ws.close()
            except Exception:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        logger.info("Bybit WebSocket worker stopped.")

    def is_connected(self) -> bool:
        return self._connected and (time.time() - self._last_msg_time < 30.0)

    def _run_loop(self) -> None:
        while self._running:
            try:
                self._ws = websocket.WebSocketApp(
                    self.url,
                    on_open=self._on_open,
                    on_message=self._on_message,
                    on_error=self._on_error,
                    on_close=self._on_close,
                )
                self._ws.run_forever(ping_interval=20, ping_payload='{"op":"ping"}')
            except Exception as e:
                logger.warning("Bybit WS exception: %s. Reconnecting in 3s...", e)
            if self._running:
                time.sleep(3.0)

    def _on_open(self, ws: websocket.WebSocketApp) -> None:
        logger.info("Bybit WebSocket connected to %s", self.url)
        self._connected = True
        self._last_msg_time = time.time()
        sub_msg = {
            "op": "subscribe",
            "args": [
                f"tickers.{self.primary}",
                "tickers.BTCUSDT",
                "tickers.ETHUSDT",
                f"orderbook.50.{self.primary}",
                f"kline.1.{self.primary}",
            ],
        }
        ws.send(json.dumps(sub_msg))

    def _on_close(self, ws: websocket.WebSocketApp, close_status_code: Any, close_msg: Any) -> None:
        self._connected = False
        logger.warning("Bybit WebSocket closed: %s (%s)", close_status_code, close_msg)

    def _on_error(self, ws: websocket.WebSocketApp, error: Any) -> None:
        logger.error("Bybit WebSocket error: %s", error)

    def _on_message(self, ws: websocket.WebSocketApp, message: str) -> None:
        now = time.time()
        self._last_msg_time = now
        try:
            data = json.loads(message)
        except Exception:
            return

        topic = data.get("topic", "")
        payload = data.get("data")
        if not topic or not payload:
            return

        try:
            with self._lock:
                self._handle_message(topic, payload, now)
        except Exception as e:  # a malformed packet must never kill the feed
            logger.debug("WS message handling note (%s): %s", topic, e)

    def _handle_message(self, topic: str, payload: Any, now: float) -> None:
        if topic == f"tickers.{self.primary}":
            if isinstance(payload, dict):
                q = self.quote
                for src, dst in [
                    ("bid1Price", "bid"), ("ask1Price", "ask"), ("lastPrice", "last"),
                    ("markPrice", "mark"), ("bid1Size", "bid_size"),
                    ("ask1Size", "ask_size"), ("fundingRate", "funding"),
                ]:
                    v = payload.get(src)
                    if v not in (None, ""):
                        try:
                            q[dst] = float(v)
                        except (TypeError, ValueError):
                            pass
                q["updated"] = now

        elif topic == "tickers.BTCUSDT":
            self._update_context(self.btc, payload, now)
        elif topic == "tickers.ETHUSDT":
            self._update_context(self.eth, payload, now)

        elif topic == f"orderbook.50.{self.primary}" or topic.startswith(f"orderbook."):
            if isinstance(payload, dict):
                bids = payload.get("b", [])
                asks = payload.get("a", [])
                bid_vol = sum(float(b[1]) for b in bids if len(b) >= 2) if bids else 0.0
                ask_vol = sum(float(a[1]) for a in asks if len(a) >= 2) if asks else 0.0
                total_vol = bid_vol + ask_vol
                imbalance = (bid_vol - ask_vol) / total_vol if total_vol > 0 else 0.0

                if bids and float(bids[0][0]) > 0:
                    self.quote["bid"] = float(bids[0][0])
                    self.quote["bid_size"] = float(bids[0][1])
                if asks and float(asks[0][0]) > 0:
                    self.quote["ask"] = float(asks[0][0])
                    self.quote["ask_size"] = float(asks[0][1])

                spread = max(0.0, self.quote["ask"] - self.quote["bid"])
                self.orderbook = {
                    "bids": bids[:50],
                    "asks": asks[:50],
                    "imbalance": imbalance,
                    "spread": spread,
                    "total_depth": total_vol,
                    "updated": now,
                }

        elif topic == f"kline.1.{self.primary}":
            candles = payload if isinstance(payload, list) else [payload]
            for c in candles:
                if not isinstance(c, dict):
                    continue
                candle_data = {
                    "start": int(c.get("start", 0) or 0),
                    "open": float(c.get("open", 0.0) or 0.0),
                    "high": float(c.get("high", 0.0) or 0.0),
                    "low": float(c.get("low", 0.0) or 0.0),
                    "close": float(c.get("close", 0.0) or 0.0),
                    "volume": float(c.get("volume", 0.0) or 0.0),
                }
                if candle_data["start"] <= 0 or candle_data["close"] <= 0:
                    continue
                if not self.klines_1m or self.klines_1m[-1]["start"] != candle_data["start"]:
                    self.klines_1m.append(candle_data)
                    if len(self.klines_1m) > 960:
                        self.klines_1m.pop(0)
                else:
                    self.klines_1m[-1] = candle_data

    def _update_context(self, ctx: Dict[str, Any], payload: Any, now: float) -> None:
        if isinstance(payload, dict) and payload.get("lastPrice"):
            try:
                last = float(payload["lastPrice"])
            except (TypeError, ValueError):
                return
            ctx["last"] = last
            ctx["history"].append((now, last))
            # Trim history to 5 minutes
            ctx["history"] = [h for h in ctx["history"] if now - h[0] <= 300]
            if len(ctx["history"]) > 1:
                # Price ~60s ago: newest entry older than 60s, else the oldest we have.
                oldest_1m = next(
                    (h[1] for h in ctx["history"] if now - h[0] <= 60),
                    ctx["history"][0][1],
                )
                if oldest_1m > 0:
                    ctx["pct_change_1m"] = ((last - oldest_1m) / oldest_1m) * 100.0
            ctx["updated"] = now

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "primary": dict(self.quote),
                "orderbook": dict(self.orderbook),
                "btc": {
                    "last": self.btc["last"],
                    "pct_change_1m": self.btc["pct_change_1m"],
                    "updated": self.btc["updated"],
                },
                "eth": {
                    "last": self.eth["last"],
                    "pct_change_1m": self.eth["pct_change_1m"],
                    "updated": self.eth["updated"],
                },
                "klines_1m": list(self.klines_1m),
                "connected": self.is_connected(),
            }


# Backwards-compatible alias: some callers construct with the old name.
class BybitDemoWebSocketFeed(BybitDemoWebSocket):
    pass
