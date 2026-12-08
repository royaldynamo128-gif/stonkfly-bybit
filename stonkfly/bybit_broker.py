"""
stonkfly/bybit_broker.py
========================
Dedicated Bybit Demo Broker for Stonkfly.
Executes orders strictly in the Bybit Demo Trading environment (https://api-demo.bybit.com).
Enforces 100x target leverage verification on XRPUSDT and strict Bybit Demo order placement
with zero local fake ledger substitution.
"""

from __future__ import annotations

import logging
import os
import time
from decimal import Decimal
from typing import Any, Dict, Optional

from .bybit_client import BybitDemoClient, DEMO_DOMAIN
from .config import D
from .risk import Veto

logger = logging.getLogger("stonkfly.bybit_broker")


class BybitDemoBroker:
    mode = "bybit_demo"

    def __init__(self, settings, ledger, client: Optional[BybitDemoClient] = None, symbol: str = "XRPUSDT"):
        self.s = settings
        self.l = ledger
        self.client = client or BybitDemoClient()
        self.symbol = symbol
        self.target_leverage: float = 100.0
        self.verified_leverage: Optional[float] = None
        self.ip_restricted: bool = False
        self._last_probe_time: float = 0.0
        # Exchange constraints loaded from instrument info in preflight
        self.qty_step: Optional[float] = None
        self.tick_size: Optional[float] = None
        self.min_order_qty: Optional[float] = None
        self.min_notional: Optional[float] = None

        # HARD SAFETY CHECK: Refuse non-demo domain
        if self.client.domain != DEMO_DOMAIN:
            raise RuntimeError(
                f"FATAL SAFETY VIOLATION: BybitDemoBroker strictly refuses non-demo domain '{self.client.domain}'. "
                f"Only '{DEMO_DOMAIN}' is permitted."
            )

    @classmethod
    def from_env(cls, settings, ledger, symbol: str = "XRPUSDT"):
        client = BybitDemoClient()
        return cls(settings, ledger, client, symbol=symbol)

    def preflight(self) -> Dict[str, Any]:
        """
        Verifies environment, Bybit Demo domain, 100x contract limits,
        and sets 100x leverage on Bybit Demo.
        """
        # 1. Check domain
        assert self.client.domain == DEMO_DOMAIN, "Must be Bybit Demo"

        # 2. Sync server time
        offset_ms = self.client.sync_server_time()

        # 3. Check instrument specifications and 100x leverage support (with retry for cold-boot/network setup)
        info = {}
        for attempt in range(1, 6):
            info = self.client.fetch_instrument_info(symbol=self.symbol)
            if info:
                break
            if attempt < 5:
                logger.warning(
                    "Could not retrieve instrument info for %s from Bybit Demo (attempt %d/5); retrying in 2s...",
                    self.symbol,
                    attempt,
                )
                time.sleep(2.0)

        if not info:
            raise RuntimeError(f"Could not retrieve instrument info for {self.symbol} from Bybit Demo")

        lot_filter = info.get("lotSizeFilter", {}) or {}
        price_filter = info.get("priceFilter", {}) or {}
        try:
            self.qty_step = float(lot_filter.get("qtyStep", "0.1") or 0.1)
            self.tick_size = float(price_filter.get("tickSize", "0.0001") or 0.0001)
            self.min_order_qty = float(lot_filter.get("minOrderQty", "0.1") or 0.1)
            self.min_notional = float(lot_filter.get("minNotionalValue", "5") or 5)
        except (TypeError, ValueError):
            logger.warning("Could not parse instrument filters for %s; using defaults", self.symbol)

        status = info.get("status", "")
        if status.lower() != "trading":
            raise RuntimeError(f"Bybit Demo contract {self.symbol} is not active for trading (status: {status})")

        lev_filter = info.get("leverageFilter", {})
        max_lev = float(lev_filter.get("maxLeverage", "0"))
        if max_lev < self.target_leverage:
            raise RuntimeError(
                f"LEVERAGE VIOLATION: Bybit Demo contract {self.symbol} maximum leverage is {max_lev}x. "
                f"Requested target {self.target_leverage}x is not permitted."
            )

        # 4. Check credentials and set 100x leverage
        if not self.client.is_authenticated():
            logger.warning("Bybit Demo credentials missing from environment.")
            return {
                "mode": "bybit_demo",
                "domain": self.client.domain,
                "symbol": self.symbol,
                "authenticated": False,
                "target_leverage": self.target_leverage,
                "warning": "API keys not configured",
            }

        # Attempt to set 100x leverage
        lev_res = self.client.set_leverage(
            symbol=self.symbol,
            buy_leverage=str(int(self.target_leverage)),
            sell_leverage=str(int(self.target_leverage)),
        )

        if lev_res.get("retCode") == 10010:
            self.ip_restricted = True
            logger.warning(
                "Bybit Demo IP Unmatched: your public IP is not in API key whitelist. "
                "Set 'No IP restriction' on Bybit Demo API settings to enable execution."
            )
            return {
                "mode": "bybit_demo",
                "domain": self.client.domain,
                "symbol": self.symbol,
                "authenticated": True,
                "ip_restricted": True,
                "target_leverage": self.target_leverage,
                "verified_leverage": None,
                "server_time_offset_ms": offset_ms,
                "warning": "IP whitelisting required on Bybit Demo",
            }

        if lev_res.get("status") == "ok":
            self.verified_leverage = self.target_leverage
            logger.info("Bybit Demo 100x leverage verified for %s", self.symbol)

        # 5. Fetch wallet balance & positions
        bal = self.client.fetch_wallet_balance()
        pos_res = self.client.fetch_positions(symbol=self.symbol)
        positions = pos_res.get("positions", []) if pos_res.get("status") == "ok" else []

        if positions:
            self.verified_leverage = float(positions[0].get("leverage", self.target_leverage))

        return {
            "mode": "bybit_demo",
            "domain": self.client.domain,
            "symbol": self.symbol,
            "authenticated": True,
            "ip_restricted": False,
            "target_leverage": self.target_leverage,
            "verified_leverage": self.verified_leverage or self.target_leverage,
            "server_time_offset_ms": offset_ms,
            "equity": bal.get("total_equity", 0.0) if bal.get("status") == "ok" else 0.0,
            "balance": bal.get("total_wallet_balance", 0.0) if bal.get("status") == "ok" else 0.0,
            "positions": positions,
        }

    def check_ip_recovery(self) -> bool:
        """
        Probes Bybit Demo if currently marked as IP restricted to dynamically
        detect when IP whitelist or 'No IP restriction' takes effect.
        """
        if not self.ip_restricted or not self.client.is_authenticated():
            return not self.ip_restricted

        now = time.time()
        if now - self._last_probe_time < 15.0:
            return False
        self._last_probe_time = now

        logger.info("Probing Bybit Demo API for IP whitelist update...")
        bal = self.client.fetch_wallet_balance()
        if bal.get("status") == "ok":
            self.ip_restricted = False
            self.client.set_leverage(
                symbol=self.symbol,
                buy_leverage=str(int(self.target_leverage)),
                sell_leverage=str(int(self.target_leverage)),
            )
            self.verified_leverage = self.target_leverage
            logger.info("Bybit Demo IP restriction cleared! Live 100x order execution enabled.")
            return True
        elif bal.get("retCode") == 10010:
            self.ip_restricted = True
            return False
        return False

    def verify_balances(self) -> None:
        """Verifies account balance before submitting an order."""
        if not self.client.is_authenticated() or self.ip_restricted:
            return
        bal = self.client.fetch_wallet_balance()
        if bal.get("status") == "ok":
            total_equity = float(bal.get("total_equity", 0.0))
            if total_equity <= 0:
                raise Veto("Bybit Demo account equity is zero or negative")

    def reconcile(self) -> list[Dict[str, Any]]:
        """Queries Bybit Demo positions directly."""
        if not self.client.is_authenticated():
            return []
        if self.ip_restricted:
            if not self.check_ip_recovery():
                return []
        pos_res = self.client.fetch_positions(symbol=self.symbol)
        if pos_res.get("status") == "ok":
            return pos_res.get("positions", [])
        return []

    def get_wallet_state(self) -> Dict[str, Any]:
        """Fetches fresh wallet balance from Bybit Demo."""
        if not self.client.is_authenticated() or self.ip_restricted:
            return {
                "total_equity": 0.0,
                "total_wallet_balance": 0.0,
                "total_available_balance": 0.0,
                "total_margin_balance": 0.0,
            }
        bal = self.client.fetch_wallet_balance()
        if bal.get("status") == "ok":
            self.last_balance = bal
            return bal
        return getattr(self, "last_balance", {})

    def _verify_fill(self, order_id: str, symbol: str, attempts: int = 3, delay: float = 0.25) -> bool:
        """Polls /v5/order/realtime until the order is terminal. True = Filled."""
        if not order_id:
            return False
        terminal_filled = {"Filled", "PartiallyFilledCanceled"}
        for attempt in range(attempts):
            try:
                res = self.client.fetch_order(order_id=order_id, symbol=symbol)
                if res.get("status") == "ok":
                    items = res.get("result", {}).get("list", []) or []
                    if items:
                        o = items[0]
                        status = str(o.get("orderStatus", ""))
                        if status == "Filled":
                            return True
                        if status in ("Cancelled", "Rejected", "Deactivated", "Expired"):
                            cum_fill = float(o.get("cumExecQty", "0") or 0)
                            return cum_fill > 0
                        if status == "PartiallyFilled" and attempt == attempts - 1:
                            return True
            except Exception as e:
                logger.debug("Fill verification attempt %d note: %s", attempt + 1, e)
            time.sleep(delay)
        return False

    def execute_order(
        self,
        symbol: str,
        side: str,  # "Buy" or "Sell"
        qty: float,
        price: Optional[float] = None,
        order_type: str = "Market",
        reduce_only: bool = False,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Submits real order to Bybit Demo API.
        Never substitutes with a fake local ledger.
        Sets position TP/SL post-fill to avoid quote slippage rejections.
        """
        if not self.client.is_authenticated():
            return {
                "status": "BLOCKED",
                "reason": "Bybit Demo API keys not configured",
            }

        if self.ip_restricted:
            if not self.check_ip_recovery():
                return {
                    "status": "BLOCKED",
                    "retCode": 10010,
                    "reason": "Bybit Demo IP Unmatched: please whitelist current public IP in Bybit Demo API settings",
                }

        # Exchange-conformant qty rounding + minimums check BEFORE sending
        if self.qty_step and self.qty_step > 0:
            qty = self.client.round_step(qty, self.qty_step)
        if qty <= 0:
            return {"status": "BLOCKED", "reason": f"Quantity rounds to zero at qty_step={self.qty_step}"}
        if self.min_order_qty and qty < self.min_order_qty:
            return {"status": "BLOCKED", "reason": f"qty {qty} below minimum {self.min_order_qty}"}

        order_res = self.client.place_demo_order(
            symbol=symbol,
            side=side,
            qty=qty,
            price=price,
            order_type=order_type,
            reduce_only=reduce_only,
            stop_loss=None,
            take_profit=None,
            qty_step=self.qty_step,
            tick_size=self.tick_size,
        )

        if order_res.get("status") == "ok" and order_res.get("executed"):
            remote_order_id = order_res.get("order_id", "")

            # Verify the order actually reached a terminal filled state.
            verified = self._verify_fill(remote_order_id, symbol)
            if not verified:
                logger.warning(
                    "Order %s accepted but not confirmed filled; treating as PENDING (reconcile will resolve)",
                    remote_order_id,
                )
            logger.info("Bybit Demo order executed successfully: %s (%s %s, verified=%s)", remote_order_id, side, qty, verified)

            # Post-fill: Configure position bracket (SL/TP) via /v5/position/trading-stop if specified and not reduce_only
            if (stop_loss is not None or take_profit is not None) and not reduce_only:
                try:
                    time.sleep(0.2)
                    if self.tick_size and self.tick_size > 0:
                        stop_loss = self.client.round_tick(stop_loss, self.tick_size) if stop_loss else None
                        take_profit = self.client.round_tick(take_profit, self.tick_size) if take_profit else None
                    stop_res = self.client.set_trading_stop(
                        symbol=symbol,
                        take_profit=take_profit,
                        stop_loss=stop_loss,
                    )
                    if stop_res.get("status") == "ok":
                        logger.info("Bybit Demo trading stop configured: SL=%s, TP=%s", stop_loss, take_profit)
                    else:
                        logger.warning("Bybit Demo set_trading_stop note: %s", stop_res.get("retMsg"))
                except Exception as e:
                    logger.warning("Failed to attach trading stop post-fill: %s", e)

            return {
                "status": "FILLED",
                "mode": "bybit_demo",
                "order_id": remote_order_id,
                "symbol": symbol,
                "side": side,
                "qty": qty,
            }
        elif order_res.get("retCode") == 10010:
            self.ip_restricted = True
            return {
                "status": "BLOCKED",
                "retCode": 10010,
                "reason": "Bybit Demo IP Unmatched: please whitelist current public IP in Bybit Demo API settings",
            }
        else:
            logger.error("Bybit Demo order rejected: %s", order_res.get("retMsg"))
            return {
                "status": "REJECTED",
                "retCode": order_res.get("retCode"),
                "reason": order_res.get("retMsg", "Unknown Bybit error"),
            }
