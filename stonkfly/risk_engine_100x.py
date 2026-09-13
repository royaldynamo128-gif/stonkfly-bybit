"""
stonkfly/risk_engine_100x.py
============================
Independent, high-precision risk management and autonomous position manager
specifically calibrated for 100x leverage on Bybit Demo XRPUSDT.

100x Leverage Reality:
  - 1% adverse price change equals a 100% loss of initial margin (liquidation).
  - Tight, deterministic, non-negotiable stop losses (0.3% - 0.5%) are essential.
  - Trailing profit locks protect gains once in favorable territory (+0.4%).
  - Liquidation distance buffer (<0.4%) forces immediate market exit.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("stonkfly.risk_100x")


class RiskEngine100x:
    """
    Autonomous position manager and execution guard for 100x leverage trading.
    Operates independently of neural inference to guarantee survival.
    """

    def __init__(
        self,
        symbol: str = "XRPUSDT",
        target_leverage: float = 100.0,
        max_exposure_qty: float = 50.0,
        base_order_qty: float = 10.0,
        stop_loss_pct: float = 0.004,        # 0.4% price move = 40% margin risk
        take_profit_pct: float = 0.008,      # 0.8% price move = 80% margin gain
        trailing_activation_pct: float = 0.004, # Activate trailing stop at +0.4% gain
        trailing_distance_pct: float = 0.002,   # Trail peak by 0.2%
        liq_distance_buffer: float = 0.004,     # Emergency exit if within 0.4% of liq price
        cooldown_seconds: float = 60.0,         # Minimum 60s between standard entries
        loss_streak_threshold: int = 3,         # 3 losses trigger extended cooldown
        loss_streak_cooldown_seconds: float = 900.0, # 15 minutes
    ):
        self.symbol = symbol
        self.target_leverage = target_leverage
        self.max_exposure_qty = max_exposure_qty
        self.base_order_qty = base_order_qty
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.trailing_activation_pct = trailing_activation_pct
        self.trailing_distance_pct = trailing_distance_pct
        self.liq_distance_buffer = liq_distance_buffer
        self.cooldown_seconds = cooldown_seconds
        self.loss_streak_threshold = loss_streak_threshold
        self.loss_streak_cooldown_seconds = loss_streak_cooldown_seconds

        # Position State
        self.side: str = "FLAT"  # "LONG", "SHORT", "FLAT"
        self.size: float = 0.0
        self.entry_price: float = 0.0
        self.highest_price: float = 0.0
        self.lowest_price: float = 0.0
        self.liq_price: float = 0.0
        self.entry_time: float = 0.0

        # Safety & History State
        self.last_trade_time: float = 0.0
        self.cooldown_until: float = 0.0
        self.consecutive_losses: int = 0
        self.total_trades: int = 0
        self.winning_trades: int = 0
        self.total_realized_pnl: float = 0.0
        self.peak_equity: float = 1000.0
        self.max_drawdown_pct: float = 0.0

    def update_position_from_bybit(
        self,
        positions: list[Dict[str, Any]],
        mark_price: float,
    ) -> None:
        """Reconciles internal state with verified Bybit Demo position response."""
        p_match = next((p for p in positions if p.get("symbol") == self.symbol and p.get("size", 0) > 0), None)
        if not p_match:
            if self.side != "FLAT":
                logger.info("Position reconciled: now FLAT on Bybit Demo.")
            self.side = "FLAT"
            self.size = 0.0
            self.entry_price = 0.0
            self.liq_price = 0.0
            return

        p_side = p_match.get("side", "").upper()
        self.side = "LONG" if p_side == "BUY" else "SHORT" if p_side == "SELL" else "FLAT"
        self.size = float(p_match.get("size", 0.0))
        self.entry_price = float(p_match.get("avg_price", 0.0))
        self.liq_price = float(p_match.get("liq_price", 0.0))
        
        # Update price extremes
        if self.highest_price == 0.0 or mark_price > self.highest_price:
            self.highest_price = mark_price
        if self.lowest_price == 0.0 or mark_price < self.lowest_price:
            self.lowest_price = mark_price

    def evaluate(
        self,
        brain_decision: str,  # "BUY", "SELL", "HOLD", "EXIT"
        current_price: float,
        mark_price: float,
        now: float,
    ) -> Dict[str, Any]:
        """
        Evaluates risk gates and determines the final execution action.
        Returns action dict with: action, side, qty, reason, stop_loss, take_profit
        """
        price = mark_price or current_price
        if price <= 0:
            return {"action": "HOLD", "reason": "Invalid price"}

        # 1. EMERGENCY LIQUIDATION DISTANCE GUARD
        if self.side != "FLAT" and self.liq_price > 0:
            liq_dist = abs(price - self.liq_price) / price
            if liq_dist < self.liq_distance_buffer:
                logger.warning(
                    "EMERGENCY LIQUIDATION GUARD: Distance to liquidation (%.4f) < buffer (%.4f). Closing immediately!",
                    liq_dist, self.liq_distance_buffer
                )
                close_side = "Sell" if self.side == "LONG" else "Buy"
                return {
                    "action": "EMERGENCY_EXIT",
                    "side": close_side,
                    "qty": self.size,
                    "reduce_only": True,
                    "reason": f"Emergency liquidation guard triggered (distance {liq_dist:.4%})",
                }

        # 2. POSITION RISK RULES: STOP-LOSS & TRAILING TAKE-PROFIT
        if self.side == "LONG":
            self.highest_price = max(self.highest_price, price)
            loss_dist = (self.entry_price - price) / self.entry_price
            # Hard Stop Loss
            if loss_dist >= self.stop_loss_pct:
                return {
                    "action": "STOP_LOSS",
                    "side": "Sell",
                    "qty": self.size,
                    "reduce_only": True,
                    "reason": f"Long Stop-Loss triggered (-{loss_dist:.2%})",
                }
            # Trailing Take-Profit
            peak_gain = (self.highest_price - self.entry_price) / self.entry_price
            if peak_gain >= self.trailing_activation_pct:
                trail_stop = self.highest_price * (1.0 - self.trailing_distance_pct)
                if price <= trail_stop:
                    return {
                        "action": "TRAILING_PROFIT",
                        "side": "Sell",
                        "qty": self.size,
                        "reduce_only": True,
                        "reason": f"Trailing take-profit triggered (+{peak_gain:.2%} peak)",
                    }
            # Hard Take-Profit
            gain_dist = (price - self.entry_price) / self.entry_price
            if gain_dist >= self.take_profit_pct:
                return {
                    "action": "TAKE_PROFIT",
                    "side": "Sell",
                    "qty": self.size,
                    "reduce_only": True,
                    "reason": f"Long Take-Profit target reached (+{gain_dist:.2%})",
                }

        elif self.side == "SHORT":
            self.lowest_price = min(self.lowest_price, price)
            loss_dist = (price - self.entry_price) / self.entry_price
            # Hard Stop Loss
            if loss_dist >= self.stop_loss_pct:
                return {
                    "action": "STOP_LOSS",
                    "side": "Buy",
                    "qty": self.size,
                    "reduce_only": True,
                    "reason": f"Short Stop-Loss triggered (-{loss_dist:.2%})",
                }
            # Trailing Take-Profit
            peak_gain = (self.entry_price - self.lowest_price) / self.entry_price
            if peak_gain >= self.trailing_activation_pct:
                trail_stop = self.lowest_price * (1.0 + self.trailing_distance_pct)
                if price >= trail_stop:
                    return {
                        "action": "TRAILING_PROFIT",
                        "side": "Buy",
                        "qty": self.size,
                        "reduce_only": True,
                        "reason": f"Short trailing take-profit triggered (+{peak_gain:.2%} peak)",
                    }
            # Hard Take-Profit
            gain_dist = (self.entry_price - price) / self.entry_price
            if gain_dist >= self.take_profit_pct:
                return {
                    "action": "TAKE_PROFIT",
                    "side": "Buy",
                    "qty": self.size,
                    "reduce_only": True,
                    "reason": f"Short Take-Profit target reached (+{gain_dist:.2%})",
                }

        # 3. COOLDOWN CHECK FOR NEW ENTRIES
        if now < self.cooldown_until:
            rem = int(self.cooldown_until - now)
            return {"action": "HOLD", "reason": f"In risk cooldown ({rem}s remaining)"}

        if now - self.last_trade_time < self.cooldown_seconds:
            return {"action": "HOLD", "reason": "Execution interval cooldown active"}

        # 4. NEURAL DECISION TRANSLATION
        if brain_decision == "BUY":
            if self.side == "FLAT":
                sl = price * (1.0 - self.stop_loss_pct)
                tp = price * (1.0 + self.take_profit_pct)
                return {
                    "action": "ENTER_LONG",
                    "side": "Buy",
                    "qty": self.base_order_qty,
                    "reduce_only": False,
                    "stop_loss": sl,
                    "take_profit": tp,
                    "reason": "Brain proposed BUY; entering Long",
                }
            elif self.side == "SHORT":
                # Reverse short to long
                return {
                    "action": "REVERSE_TO_LONG",
                    "side": "Buy",
                    "qty": self.size + self.base_order_qty,
                    "reduce_only": False,
                    "reason": "Brain proposed BUY; reversing Short to Long",
                }
            elif self.side == "LONG":
                # Add to long if exposure allows
                if self.size + self.base_order_qty <= self.max_exposure_qty:
                    return {
                        "action": "ADD_LONG",
                        "side": "Buy",
                        "qty": self.base_order_qty,
                        "reduce_only": False,
                        "reason": "Brain proposed BUY; adding to Long position",
                    }
                return {"action": "HOLD", "reason": "Max Long exposure reached"}

        elif brain_decision == "SELL":
            if self.side == "FLAT":
                sl = price * (1.0 + self.stop_loss_pct)
                tp = price * (1.0 - self.take_profit_pct)
                return {
                    "action": "ENTER_SHORT",
                    "side": "Sell",
                    "qty": self.base_order_qty,
                    "reduce_only": False,
                    "stop_loss": sl,
                    "take_profit": tp,
                    "reason": "Brain proposed SELL; entering Short",
                }
            elif self.side == "LONG":
                # Reverse long to short
                return {
                    "action": "REVERSE_TO_SHORT",
                    "side": "Sell",
                    "qty": self.size + self.base_order_qty,
                    "reduce_only": False,
                    "reason": "Brain proposed SELL; reversing Long to Short",
                }
            elif self.side == "SHORT":
                # Add to short if exposure allows
                if self.size + self.base_order_qty <= self.max_exposure_qty:
                    return {
                        "action": "ADD_SHORT",
                        "side": "Sell",
                        "qty": self.base_order_qty,
                        "reduce_only": False,
                        "reason": "Brain proposed SELL; adding to Short position",
                    }
                return {"action": "HOLD", "reason": "Max Short exposure reached"}

        elif brain_decision in ("EXIT", "REDUCE") and self.side != "FLAT":
            close_side = "Sell" if self.side == "LONG" else "Buy"
            return {
                "action": "EXIT_TO_FLAT",
                "side": close_side,
                "qty": self.size,
                "reduce_only": True,
                "reason": "Brain requested EXIT/REDUCE",
            }

        return {"action": "HOLD", "reason": "Brain proposed HOLD"}

    def record_trade_completion(
        self,
        realized_pnl: float,
        duration_seconds: float,
        now: float,
    ) -> None:
        """Updates win/loss streak and drawdown tracking."""
        self.total_trades += 1
        self.total_realized_pnl += realized_pnl
        self.last_trade_time = now

        if realized_pnl > 0:
            self.winning_trades += 1
            self.consecutive_losses = 0
            logger.info("Trade closed in PROFIT: +$%.4f (Duration: %.1fs)", realized_pnl, duration_seconds)
        else:
            self.consecutive_losses += 1
            logger.warning("Trade closed in LOSS: -$%.4f (Loss streak: %d)", abs(realized_pnl), self.consecutive_losses)
            if self.consecutive_losses >= self.loss_streak_threshold:
                self.cooldown_until = now + self.loss_streak_cooldown_seconds
                logger.error(
                    "LOSS STREAK PROTECTION TRIGGERED: %d consecutive losses. Enforcing %d min cooldown.",
                    self.consecutive_losses, int(self.loss_streak_cooldown_seconds / 60)
                )

    def get_metrics(self) -> Dict[str, Any]:
        win_rate = (self.winning_trades / self.total_trades * 100.0) if self.total_trades > 0 else 0.0
        return {
            "side": self.side,
            "size": self.size,
            "entry_price": self.entry_price,
            "liq_price": self.liq_price,
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "win_rate": f"{win_rate:.1f}%",
            "realized_pnl": f"{self.total_realized_pnl:+.4f}",
            "consecutive_losses": self.consecutive_losses,
            "in_cooldown": time.time() < self.cooldown_until,
        }
