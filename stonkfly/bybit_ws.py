"""
stonkfly/bybit_ws.py
===================
Real-time public WebSocket market feed client for Bybit Demo/Testnet (V5 Linear).
Subscribes to live tickers, orderbook depth, and klines for XRPUSDT, plus
contextual feeds for BTCUSDT and ETHUSDT.

Hard Safety Rules:
  - Connects strictly to Bybit Testnet/Demo stream endpoint.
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
WS_DEMO_URL = "wss://stream.bybit.com/v5/public/linear"


class BybitDemoWebSocket:
    """
    Background WebSocket thread for streaming Bybit Demo linear market data.
    Maintains thread-safe in-memory cache for XRPUSDT, BTCUSDT, and ETHUSDT.
    """

    def __init__(self, url: str = WS_DEMO_URL):
        self.url = url
        self._ws: Optional[websocket.WebSocketApp] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._running = False
        self._connected = False
        self._last_msg_time = 0.0

        # Cached Market State
        self.xrp: Dict[str, Any] = {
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
            "imbalance": 0.0,  # (bid_vol - ask_vol) / (bid_vol + ask_vol)
            "spread": 0.0,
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
        logger.info("Bybit Demo WebSocket worker started.")

    def stop(self) -> None:
        self._running = False
        if self._ws:
            self._ws.close()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        logger.info("Bybit Demo WebSocket worker stopped.")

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
        logger.info("Bybit Demo WebSocket connected to %s", self.url)
        self._connected = True
        self._last_msg_time = time.time()
        # Subscribe to required channels
        sub_msg = {
            "op": "subscribe",
            "args": [
                "tickers.XRPUSDT",
                "tickers.BTCUSDT",
                "tickers.ETHUSDT",
                "orderbook.1.XRPUSDT",
                "kline.1.XRPUSDT",
            ],
        }
        ws.send(json.dumps(sub_msg))

    def _on_close(self, ws: websocket.WebSocketApp, close_status_code: Any, close_msg: Any) -> None:
        self._connected = False
        logger.warning("Bybit Demo WebSocket closed: %s (%s)", close_status_code, close_msg)

    def _on_error(self, ws: websocket.WebSocketApp, error: Any) -> None:
        logger.error("Bybit Demo WebSocket error: %s", error)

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

        with self._lock:
            # 1. XRPUSDT Ticker
            if topic == "tickers.XRPUSDT":
                if isinstance(payload, dict):
                    if "bid1Price" in payload and payload["bid1Price"]:
                        self.xrp["bid"] = float(payload["bid1Price"])
                    if "ask1Price" in payload and payload["ask1Price"]:
                        self.xrp["ask"] = float(payload["ask1Price"])
                    if "lastPrice" in payload and payload["lastPrice"]:
                        self.xrp["last"] = float(payload["lastPrice"])
                    if "markPrice" in payload and payload["markPrice"]:
                        self.xrp["mark"] = float(payload["markPrice"])
                    if "bid1Size" in payload and payload["bid1Size"]:
                        self.xrp["bid_size"] = float(payload["bid1Size"])
                    if "ask1Size" in payload and payload["ask1Size"]:
                        self.xrp["ask_size"] = float(payload["ask1Size"])
                    if "fundingRate" in payload and payload["fundingRate"]:
                        self.xrp["funding"] = float(payload["fundingRate"])
                    self.xrp["updated"] = now

            # 2. BTCUSDT Context Ticker
            elif topic == "tickers.BTCUSDT":
                if isinstance(payload, dict) and "lastPrice" in payload and payload["lastPrice"]:
                    last_btc = float(payload["lastPrice"])
                    self.btc["last"] = last_btc
                    self.btc["history"].append((now, last_btc))
                    # Trim history to 5 mins (300s)
                    self.btc["history"] = [h for h in self.btc["history"] if now - h[0] <= 300]
                    if len(self.btc["history"]) > 1:
                        oldest_1m = next((h[1] for h in self.btc["history"] if now - h[0] <= 60), self.btc["history"][0][1])
                        self.btc["pct_change_1m"] = ((last_btc - oldest_1m) / oldest_1m) * 100.0
                    self.btc["updated"] = now

            # 3. ETHUSDT Context Ticker
            elif topic == "tickers.ETHUSDT":
                if isinstance(payload, dict) and "lastPrice" in payload and payload["lastPrice"]:
                    last_eth = float(payload["lastPrice"])
                    self.eth["last"] = last_eth
                    self.eth["history"].append((now, last_eth))
                    self.eth["history"] = [h for h in self.eth["history"] if now - h[0] <= 300]
                    if len(self.eth["history"]) > 1:
                        oldest_1m = next((h[1] for h in self.eth["history"] if now - h[0] <= 60), self.eth["history"][0][1])
                        self.eth["pct_change_1m"] = ((last_eth - oldest_1m) / oldest_1m) * 100.0
                    self.eth["updated"] = now

            # 4. XRPUSDT Orderbook Depth 1
            elif topic == "orderbook.1.XRPUSDT":
                if isinstance(payload, dict):
                    bids = payload.get("b", [])
                    asks = payload.get("a", [])
                    bid_vol = sum(float(b[1]) for b in bids) if bids else 0.0
                    ask_vol = sum(float(a[1]) for a in asks) if asks else 0.0
                    total_vol = bid_vol + ask_vol
                    imbalance = (bid_vol - ask_vol) / total_vol if total_vol > 0 else 0.0
                    
                    if bids and float(bids[0][0]) > 0:
                        self.xrp["bid"] = float(bids[0][0])
                        self.xrp["bid_size"] = float(bids[0][1])
                    if asks and float(asks[0][0]) > 0:
                        self.xrp["ask"] = float(asks[0][0])
                        self.xrp["ask_size"] = float(asks[0][1])

                    spread = max(0.0, self.xrp["ask"] - self.xrp["bid"])
                    self.orderbook = {
                        "bids": bids,
                        "asks": asks,
                        "imbalance": imbalance,
                        "spread": spread,
                        "updated": now,
                    }

            # 5. XRPUSDT 1m Kline
            elif topic == "kline.1.XRPUSDT":
                candles = payload if isinstance(payload, list) else [payload]
                for c in candles:
                    candle_data = {
                        "start": int(c.get("start", 0)),
                        "open": float(c.get("open", 0.0)),
                        "high": float(c.get("high", 0.0)),
                        "low": float(c.get("low", 0.0)),
                        "close": float(c.get("close", 0.0)),
                        "volume": float(c.get("volume", 0.0)),
                    }
                    if not self.klines_1m or self.klines_1m[-1]["start"] != candle_data["start"]:
                        self.klines_1m.append(candle_data)
                        if len(self.klines_1m) > 120:
                            self.klines_1m.pop(0)
                    else:
                        self.klines_1m[-1] = candle_data

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "xrp": dict(self.xrp),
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
