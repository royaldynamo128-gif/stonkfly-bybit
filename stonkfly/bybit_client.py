"""
stonkfly/bybit_client.py
========================
Official Bybit V5 Unified Trading REST Client specifically and strictly restricted
to the Bybit Demo Trading environment (https://api-demo.bybit.com).

HARD SAFETY RULES:
  - Connects ONLY to https://api-demo.bybit.com.
  - Hard-fails if any other domain (e.g. api.bybit.com or testnet) is specified.
  - Zero live-money order execution possible through this client.
  - Never logs or exposes API secret keys.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
from pathlib import Path
import time
from decimal import Decimal
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode
import requests

logger = logging.getLogger("stonkfly.bybit_client")

DEMO_DOMAIN = "api-demo.bybit.com"


class BybitDemoClient:
    """
    Client for interacting strictly with Bybit V5 Unified Trading Demo REST API.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        domain: str = DEMO_DOMAIN,
    ) -> None:
        # HARD SAFETY CHECK: Refuse any non-demo domain
        if domain != DEMO_DOMAIN:
            raise RuntimeError(
                f"SAFETY VIOLATION: Stonkfly Bybit client strictly forbids domain '{domain}'. "
                f"Only '{DEMO_DOMAIN}' (Bybit Demo Trading) is permitted."
            )
        self.domain = DEMO_DOMAIN
        self.base_url = f"https://{self.domain}"

        self.api_key = api_key or os.getenv("BYBIT_DEMO_API_KEY", "")
        self.api_secret = api_secret or os.getenv("BYBIT_DEMO_API_SECRET", "")
        if not (self.api_key and self.api_secret):
            env_file = Path(__file__).resolve().parent.parent / ".env"
            if env_file.exists():
                try:
                    from dotenv import load_dotenv
                    load_dotenv(env_file)
                except ImportError:
                    pass
                self.api_key = self.api_key or os.getenv("BYBIT_DEMO_API_KEY", "")
                self.api_secret = self.api_secret or os.getenv("BYBIT_DEMO_API_SECRET", "")

        self._time_offset_ms: int = 0
        self._instrument_cache: Dict[str, Dict[str, Any]] = {}

    def is_authenticated(self) -> bool:
        return bool(self.api_key and self.api_secret)

    def _generate_signature(
        self, timestamp: str, recv_window: str, payload: str
    ) -> str:
        param_str = f"{timestamp}{self.api_key}{recv_window}{payload}"
        return hmac.new(
            self.api_secret.encode("utf-8"),
            param_str.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def sync_server_time(self) -> int:
        """Fetches server time from Bybit Demo and updates local time offset."""
        url = f"{self.base_url}/v5/market/time"
        try:
            start_local = int(time.time() * 1000)
            res = requests.get(url, timeout=5)
            end_local = int(time.time() * 1000)
            if res.status_code == 200:
                data = res.json()
                if data.get("retCode") == 0 and "time" in data:
                    server_time = int(data["time"])
                    latency = (end_local - start_local) // 2
                    self._time_offset_ms = (server_time + latency) - end_local
                    logger.info("Bybit Demo server time synced. Offset: %d ms", self._time_offset_ms)
                    return self._time_offset_ms
        except Exception as e:
            logger.warning("Failed to sync server time: %s", e)
        return 0

    def _request(
        self, method: str, endpoint: str, params: Optional[Dict[str, Any]] = None, data: Optional[Dict[str, Any]] = None, auth: bool = True
    ) -> Dict[str, Any]:
        url = f"{self.base_url}{endpoint}"
        max_retries = 3

        for attempt in range(max_retries):
            headers = {
                "Content-Type": "application/json",
                "X-Referer": "stonkfly-bybit-demo",
            }

            if auth:
                if not self.is_authenticated():
                    return {
                        "status": "error",
                        "retCode": -1,
                        "retMsg": "Bybit Demo API credentials not configured",
                    }

                now_ms = int(time.time() * 1000) + self._time_offset_ms
                timestamp = str(now_ms)
                recv_window = "5000"

                if method.upper() == "GET":
                    query_str = ""
                    if params:
                        # URL-encode exactly as requests would, so the HMAC
                        # signature matches the wire request byte-for-byte.
                        query_str = urlencode(params, doseq=True)
                    payload = query_str
                else:
                    payload = json.dumps(data) if data else ""

                signature = self._generate_signature(timestamp, recv_window, payload)
                headers.update({
                    "X-BAPI-API-KEY": self.api_key,
                    "X-BAPI-SIGN": signature,
                    "X-BAPI-TIMESTAMP": timestamp,
                    "X-BAPI-RECV-WINDOW": recv_window,
                })

            try:
                if method.upper() == "GET":
                    req_url = f"{url}?{query_str}" if (auth and query_str) else url
                    req_params = None if (auth and query_str) else params
                    res = requests.get(req_url, headers=headers, params=req_params, timeout=10)
                else:
                    res = requests.post(url, headers=headers, json=data, timeout=10)

                # Retry on rate limits or 5xx server errors
                if res.status_code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                    sleep_sec = 0.5 * (2 ** attempt)
                    logger.warning("Bybit Demo transient HTTP %d on %s, retrying in %.2fs...", res.status_code, endpoint, sleep_sec)
                    time.sleep(sleep_sec)
                    continue

                if res.status_code != 200:
                    return {
                        "status": "error",
                        "status_code": res.status_code,
                        "retCode": -1,
                        "retMsg": f"HTTP {res.status_code}: {res.text[:200]}",
                    }

                resp_json = res.json()
                ret_code = resp_json.get("retCode", -1)
                ret_msg = resp_json.get("retMsg", "")

                if ret_code == 0:
                    return {
                        "status": "ok",
                        "retCode": 0,
                        "retMsg": ret_msg,
                        "result": resp_json.get("result", {}),
                    }
                elif ret_code == 10010:
                    logger.error("Bybit Demo IP Unmatched: current public IP is not in API key whitelist.")
                    return {
                        "status": "error",
                        "retCode": 10010,
                        "retMsg": "Unmatched IP: please whitelist current public IP in Bybit Demo API settings",
                        "result": {},
                    }
                elif ret_code in (10002, 10006) and attempt < max_retries - 1:  # Rate limit or timestamp error
                    if ret_code == 10002:  # timestamp error, re-sync time
                        self.sync_server_time()
                    time.sleep(0.5 * (2 ** attempt))
                    continue
                else:
                    return {
                        "status": "error",
                        "retCode": ret_code,
                        "retMsg": ret_msg,
                        "result": resp_json.get("result", {}),
                    }

            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                if attempt < max_retries - 1:
                    sleep_sec = 0.5 * (2 ** attempt)
                    logger.warning("Bybit Demo connection/timeout on %s (%s), retrying in %.2fs...", endpoint, e, sleep_sec)
                    time.sleep(sleep_sec)
                    continue
                logger.error("Bybit Demo request timed out after retries (%s %s): %s", method, endpoint, e)
                return {
                    "status": "error",
                    "retCode": -1,
                    "retMsg": f"Connection/Timeout: {e}",
                }
            except Exception as e:
                logger.error("Bybit Demo request failed (%s %s): %s", method, endpoint, e)
                return {
                    "status": "error",
                    "retCode": -1,
                    "retMsg": str(e),
                }

    # Public Market Data Endpoints
    def fetch_server_time(self) -> Dict[str, Any]:
        return self._request("GET", "/v5/market/time", auth=False)

    def fetch_ticker(self, symbol: str = "BTCUSDT", category: str = "linear") -> Dict[str, Any]:
        return self._request(
            "GET",
            "/v5/market/tickers",
            params={"category": category, "symbol": symbol},
            auth=False,
        )

    def fetch_orderbook(self, symbol: str = "BTCUSDT", category: str = "linear", limit: int = 1) -> Dict[str, Any]:
        return self._request(
            "GET",
            "/v5/market/orderbook",
            params={"category": category, "symbol": symbol, "limit": limit},
            auth=False,
        )

    def fetch_klines(
        self, symbol: str = "BTCUSDT", interval: str = "1", limit: int = 120, category: str = "linear"
    ) -> Dict[str, Any]:
        return self._request(
            "GET",
            "/v5/market/kline",
            params={"category": category, "symbol": symbol, "interval": interval, "limit": limit},
            auth=False,
        )

    def fetch_instrument_info(self, symbol: str = "BTCUSDT", category: str = "linear") -> Dict[str, Any]:
        if symbol in self._instrument_cache:
            return self._instrument_cache[symbol]
        res = self._request(
            "GET",
            "/v5/market/instruments-info",
            params={"category": category, "symbol": symbol},
            auth=False,
        )
        if res.get("status") == "ok":
            items = res.get("result", {}).get("list", [])
            if items:
                self._instrument_cache[symbol] = items[0]
                return items[0]
        return {}

    def fetch_funding_rate(self, symbol: str = "BTCUSDT", category: str = "linear") -> Dict[str, Any]:
        """Latest funding rate (public). Used by the direction intelligence."""
        return self._request(
            "GET",
            "/v5/market/funding",
            params={"category": category, "symbol": symbol},
            auth=False,
        )

    # Authenticated Demo Trading Endpoints
    def fetch_wallet_balance(self, account_type: str = "UNIFIED") -> Dict[str, Any]:
        res = self._request("GET", "/v5/account/wallet-balance", params={"accountType": account_type}, auth=True)
        if res.get("status") == "ok":
            items = res.get("result", {}).get("list", [])
            if items:
                acc = items[0]
                total_equity = float(acc.get("totalEquity", 0.0) or 0.0)
                wallet_bal = float(acc.get("totalWalletBalance", 0.0) or 0.0)
                total_margin_balance = float(acc.get("totalMarginBalance", 0.0) or 0.0)
                total_available_balance = float(acc.get("totalAvailableBalance", 0.0) or 0.0)
                total_initial_margin = float(acc.get("totalInitialMargin", 0.0) or 0.0)
                total_maintenance_margin = float(acc.get("totalMaintenanceMargin", 0.0) or 0.0)
                account_im_rate = float(acc.get("accountIMRate", 0.0) or 0.0)
                coins = acc.get("coin", [])
                usdt_coin = next((c for c in coins if c.get("coin") == "USDT"), {})
                usdt_equity = float(usdt_coin.get("equity", 0.0) or 0.0)
                usdt_balance = float(usdt_coin.get("walletBalance", 0.0) or 0.0)
                unrealized_pnl = float(usdt_coin.get("unrealisedPnl", 0.0) or 0.0)
                return {
                    "status": "ok",
                    "retCode": 0,
                    "retMsg": "OK",
                    "total_equity": total_equity,
                    "total_wallet_balance": wallet_bal,
                    "total_margin_balance": total_margin_balance or total_equity,
                    "total_available_balance": total_available_balance or total_equity,
                    "total_initial_margin": total_initial_margin,
                    "total_maintenance_margin": total_maintenance_margin,
                    "account_im_rate": account_im_rate,
                    "usdt_equity": usdt_equity or total_equity,
                    "usdt_balance": usdt_balance or wallet_bal,
                    "unrealized_pnl": unrealized_pnl,
                }
        return res

    def fetch_positions(self, symbol: str = "BTCUSDT", category: str = "linear") -> Dict[str, Any]:
        res = self._request("GET", "/v5/position/list", params={"category": category, "symbol": symbol}, auth=True)
        if res.get("status") == "ok":
            items = res.get("result", {}).get("list", [])
            positions = []
            for p in items:
                size = float(p.get("size", 0.0) or 0.0)
                if size > 0:
                    positions.append({
                        "symbol": p.get("symbol"),
                        "side": p.get("side"),  # "Buy" or "Sell"
                        "size": size,
                        "avg_price": float(p.get("avgPrice", 0.0) or 0.0),
                        "mark_price": float(p.get("markPrice", 0.0) or 0.0),
                        "liq_price": float(p.get("liqPrice", 0.0) or 0.0),
                        "unrealised_pnl": float(p.get("unrealisedPnl", 0.0) or 0.0),
                        "leverage": float(p.get("leverage", 1.0) or 1.0),
                        "position_im": float(p.get("positionIM", 0.0) or 0.0),
                        "position_value": float(p.get("positionValue", 0.0) or 0.0),
                    })
            return {
                "status": "ok",
                "retCode": 0,
                "retMsg": "OK",
                "positions": positions,
            }
        return res

    def set_leverage(
        self,
        symbol: str = "XRPUSDT",
        buy_leverage: str = "100",
        sell_leverage: str = "100",
        category: str = "linear",
    ) -> Dict[str, Any]:
        """
        Sets leverage for a linear derivative contract on Bybit Demo.
        retCode 110043 indicates leverage is already at requested level.
        """
        body = {
            "category": category,
            "symbol": symbol,
            "buyLeverage": str(buy_leverage),
            "sellLeverage": str(sell_leverage),
        }
        res = self._request("POST", "/v5/position/set-leverage", data=body, auth=True)
        if res.get("retCode") in (0, 110043):
            return {
                "status": "ok",
                "retCode": 0,
                "retMsg": "OK",
                "leverage": float(buy_leverage),
            }
        return res

    def fetch_risk_limit(self, symbol: str = "XRPUSDT", category: str = "linear") -> Dict[str, Any]:
        return self._request(
            "GET",
            "/v5/market/risk-limit",
            params={"category": category, "symbol": symbol},
            auth=False,
        )

    @staticmethod
    def round_step(value: float, step: float, mode: str = "down") -> float:
        """Rounds a quantity to the exchange step. mode: down|nearest."""
        if step <= 0:
            return value
        factor = 1.0 / step
        scaled = value * factor
        if mode == "nearest":
            rounded = round(scaled)
        else:
            rounded = math.floor(scaled + 1e-9)
        result = rounded / factor
        # Guard against float artifacts like 0.30000000000000004
        return round(result, 10)

    @staticmethod
    def round_tick(value: float, tick: float) -> float:
        """Rounds a price to the instrument tick size (nearest)."""
        if tick <= 0:
            return value
        return round(round(value / tick) * tick, 10)

    def place_demo_order(
        self,
        symbol: str = "XRPUSDT",
        side: str = "Buy",  # "Buy" or "Sell"
        qty: float = 10.0,
        price: Optional[float] = None,
        order_type: str = "Market",
        time_in_force: str = "IOC",
        reduce_only: bool = False,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        category: str = "linear",
        qty_step: Optional[float] = None,
        tick_size: Optional[float] = None,
    ) -> Dict[str, Any]:
        # Exchange-conformant rounding BEFORE the wire request.
        if qty_step and qty_step > 0:
            qty = self.round_step(qty, qty_step)
        body: Dict[str, Any] = {
            "category": category,
            "symbol": symbol,
            "side": side.capitalize(),
            "orderType": order_type.capitalize(),
            "qty": f"{qty:.10f}".rstrip("0").rstrip("."),
            "timeInForce": time_in_force,
            "reduceOnly": reduce_only,
        }
        if price is not None and order_type.lower() == "limit":
            if tick_size and tick_size > 0:
                price = self.round_tick(price, tick_size)
            body["price"] = f"{price:.10f}".rstrip("0").rstrip(".")
        if stop_loss is not None:
            if tick_size and tick_size > 0:
                stop_loss = self.round_tick(stop_loss, tick_size)
            body["stopLoss"] = f"{stop_loss:.10f}".rstrip("0").rstrip(".")
        if take_profit is not None:
            if tick_size and tick_size > 0:
                take_profit = self.round_tick(take_profit, tick_size)
            body["takeProfit"] = f"{take_profit:.10f}".rstrip("0").rstrip(".")

        res = self._request("POST", "/v5/order/create", data=body, auth=True)
        if res.get("status") == "ok":
            order_id = res.get("result", {}).get("orderId", "")
            return {
                "status": "ok",
                "retCode": 0,
                "retMsg": "OK",
                "executed": True,  # accepted by the matching engine
                "order_id": order_id,
            }
        return res

    def fetch_order(self, order_id: str, symbol: str = "XRPUSDT", category: str = "linear") -> Dict[str, Any]:
        """Fetches a single order's true state (fill verification)."""
        return self._request(
            "GET",
            "/v5/order/realtime",
            params={"category": category, "symbol": symbol, "orderId": order_id},
            auth=True,
        )

    def cancel_demo_order(self, symbol: str = "XRPUSDT", order_id: str = "", category: str = "linear") -> Dict[str, Any]:
        body = {
            "category": category,
            "symbol": symbol,
            "orderId": order_id,
        }
        return self._request("POST", "/v5/order/cancel", data=body, auth=True)

    def set_trading_stop(
        self,
        symbol: str = "XRPUSDT",
        take_profit: Optional[float] = None,
        stop_loss: Optional[float] = None,
        trailing_stop: Optional[float] = None,
        tp_size: Optional[float] = None,
        sl_size: Optional[float] = None,
        tp_trigger_by: str = "LastPrice",
        sl_trigger_by: str = "LastPrice",
        tpsl_mode: str = "Full",
        tp_order_type: str = "Market",
        sl_order_type: str = "Market",
        position_idx: int = 0,
        category: str = "linear",
    ) -> Dict[str, Any]:
        """
        Configures Stop Loss, Take Profit, and Trailing Stop on an open Bybit Demo position.
        Endpoint: POST /v5/position/trading-stop
        """
        body: Dict[str, Any] = {
            "category": category,
            "symbol": symbol,
            "positionIdx": position_idx,
            "tpslMode": tpsl_mode,
            "tpOrderType": tp_order_type,
            "slOrderType": sl_order_type,
            "tpTriggerBy": tp_trigger_by,
            "slTriggerBy": sl_trigger_by,
        }
        if take_profit is not None:
            body["takeProfit"] = f"{take_profit:.10f}".rstrip("0").rstrip(".")
        if stop_loss is not None:
            body["stopLoss"] = f"{stop_loss:.10f}".rstrip("0").rstrip(".")
        if trailing_stop is not None:
            body["trailingStop"] = f"{trailing_stop:.10f}".rstrip("0").rstrip(".")
        if tp_size is not None:
            body["tpSize"] = str(tp_size)
        if sl_size is not None:
            body["slSize"] = str(sl_size)

        return self._request("POST", "/v5/position/trading-stop", data=body, auth=True)

    def fetch_executions(
        self,
        symbol: str = "XRPUSDT",
        category: str = "linear",
        limit: int = 20,
    ) -> Dict[str, Any]:
        """
        Fetches official trade execution history (fills, exact prices, deducted fees).
        Endpoint: GET /v5/execution/list
        """
        params = {
            "category": category,
            "symbol": symbol,
            "limit": str(limit),
        }
        return self._request("GET", "/v5/execution/list", params=params, auth=True)

    def fetch_closed_pnl(
        self,
        symbol: str = "XRPUSDT",
        category: str = "linear",
        limit: int = 10,
        cursor: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Fetches official closed PnL history for positions closed on Bybit Demo.
        Endpoint: GET /v5/position/closed-pnl
        """
        params = {
            "category": category,
            "symbol": symbol,
            "limit": str(limit),
        }
        if cursor:
            params["cursor"] = cursor
        return self._request("GET", "/v5/position/closed-pnl", params=params, auth=True)


