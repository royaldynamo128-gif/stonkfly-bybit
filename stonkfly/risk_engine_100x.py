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

from .cost_engine import CostEngine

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
        take_profit_pct: float = 0.010,      # 1.0% price move = 100% margin gain (>9:1 profit-to-fee ratio)
        trailing_activation_pct: float = 0.005, # Activate trailing stop at +0.5% gain
        trailing_distance_pct: float = 0.002,   # Trail peak by 0.2%
        breakeven_activation_pct: float = 0.0025, # +0.25% gain triggers breakeven stop
        breakeven_lock_pct: float = 0.0012,       # Locks in +0.12% net profit (guarantees fee coverage)
        liq_distance_buffer: float = 0.001,     # Emergency exit if within 0.1% of liq price (catastrophic safeguard)
        cooldown_seconds: float = 180.0,        # Minimum 180s (3m) between standard entries to stop churn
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
        self.breakeven_activation_pct = breakeven_activation_pct
        self.breakeven_lock_pct = breakeven_lock_pct
        self.liq_distance_buffer = liq_distance_buffer
        self.cooldown_seconds = cooldown_seconds
        self.loss_streak_threshold = loss_streak_threshold
        self.loss_streak_cooldown_seconds = loss_streak_cooldown_seconds
        self.cost_engine = CostEngine()

        # Capital Allocation & Exchange Constraints
        self.allocation_fraction: float = 0.85  # Usable fraction of available balance (15% safety buffer)
        self.min_order_qty: float = 0.1         # Bybit XRPUSDT min order qty
        self.qty_step: float = 0.1              # Bybit XRPUSDT qty step precision
        self.min_notional: float = 5.0          # Bybit min order notional (5 USDT)
        self.cumulative_fees: float = 0.0       # Track exchange fees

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

    def reload_parameters(self, params: Dict[str, Any]) -> None:
        """Dynamically reloads approved parameters deployed by the continuous optimizer."""
        if not params:
            return
        if "stop_loss_pct" in params and params["stop_loss_pct"] > 0:
            self.stop_loss_pct = float(params["stop_loss_pct"])
        if "take_profit_pct" in params and params["take_profit_pct"] > 0:
            self.take_profit_pct = float(params["take_profit_pct"])
        if "trailing_activation_pct" in params and params["trailing_activation_pct"] > 0:
            self.trailing_activation_pct = float(params["trailing_activation_pct"])
        if "trailing_distance_pct" in params and params["trailing_distance_pct"] > 0:
            self.trailing_distance_pct = float(params["trailing_distance_pct"])
        if "breakeven_activation_pct" in params and params["breakeven_activation_pct"] > 0:
            self.breakeven_activation_pct = float(params["breakeven_activation_pct"])
        if "breakeven_lock_pct" in params and params["breakeven_lock_pct"] > 0:
            self.breakeven_lock_pct = float(params["breakeven_lock_pct"])
        if "min_reward_to_cost_ratio" in params and params["min_reward_to_cost_ratio"] > 0:
            self.cost_engine.min_reward_to_cost_ratio = float(params["min_reward_to_cost_ratio"])
        if "cooldown_seconds" in params and params["cooldown_seconds"] > 0:
            self.cooldown_seconds = float(params["cooldown_seconds"])
        logger.info(
            "RiskEngine100x reloaded parameters: TP=%.2f%%, SL=%.2f%%, TrailAct=%.2f%%, BEAct=%.2f%%, BELock=%.2f%%, Cooldown=%.0fs",
            self.take_profit_pct * 100,
            self.stop_loss_pct * 100,
            self.trailing_activation_pct * 100,
            self.breakeven_activation_pct * 100,
            self.breakeven_lock_pct * 100,
            self.cooldown_seconds,
        )

    def calculate_dynamic_sizing(
        self,
        available_balance: float,
        current_equity: float,
        mark_price: float,
        leverage: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        Calculates optimal order size based on live available Bybit Demo balance.
        Uses up to allocation_fraction (default 85%) of available balance at configured leverage.
        Leaves 15% safety buffer for price movements, spread, maintenance margin, and fees.
        """
        lev = leverage or self.target_leverage
        price = mark_price if mark_price > 0 else 1.35
        
        # Determine usable margin
        usable_margin = max(0.0, float(available_balance) * self.allocation_fraction)
        total_buying_power = usable_margin * lev
        
        # Max exposure in XRP
        raw_max_qty = total_buying_power / price
        max_exposure = max(0.0, (int(raw_max_qty / self.qty_step) * self.qty_step))
        
        # Base order size: ~50% of max exposure for initial entry (allows 1 scale-in or reversal)
        raw_base_qty = max_exposure * 0.5
        base_qty = max(0.0, (int(raw_base_qty / self.qty_step) * self.qty_step))
        
        # Enforce exchange constraints
        if base_qty < self.min_order_qty or (base_qty * price) < self.min_notional:
            # Check if max_exposure can meet min notional
            if max_exposure >= self.min_order_qty and (max_exposure * price) >= self.min_notional:
                base_qty = max_exposure
            else:
                base_qty = 0.0
                max_exposure = 0.0
                
        # Update engine sizing limits
        self.max_exposure_qty = round(max_exposure, 1)
        self.base_order_qty = round(base_qty, 1)
            
        deployed_margin = (self.size * price / lev) if self.size > 0 else 0.0
        denom_eq = max(0.01, float(current_equity)) if current_equity > 0 else max(0.01, float(available_balance))
        util_pct = (deployed_margin / denom_eq) * 100.0

        return {
            "usable_margin": round(usable_margin, 4),
            "buying_power": round(total_buying_power, 4),
            "base_order_qty": self.base_order_qty,
            "max_exposure_qty": self.max_exposure_qty,
            "capital_deployed_margin": round(deployed_margin, 4),
            "capital_utilization_pct": round(util_pct, 2),
        }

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
            self.highest_price = 0.0
            self.lowest_price = 0.0
            return

        old_side = self.side
        p_side = p_match.get("side", "").upper()
        new_side = "LONG" if p_side == "BUY" else "SHORT" if p_side == "SELL" else "FLAT"
        self.side = new_side
        self.size = float(p_match.get("size", 0.0))
        self.entry_price = float(p_match.get("avg_price", 0.0))
        self.liq_price = float(p_match.get("liq_price", 0.0))
        
        # Reset price extremes if position newly established or reversed
        if old_side != new_side or self.highest_price == 0.0:
            self.highest_price = self.entry_price or mark_price
            self.lowest_price = self.entry_price or mark_price
            self.entry_time = time.time()

        # Update price extremes
        if mark_price > self.highest_price:
            self.highest_price = mark_price
        if mark_price < self.lowest_price and mark_price > 0:
            self.lowest_price = mark_price

    def evaluate(
        self,
        brain_decision: str,  # "BUY", "SELL", "HOLD", "EXIT"
        current_price: float,
        mark_price: float,
        now: float,
        features: Optional[Dict[str, Any]] = None,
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

        # 2. POSITION RISK RULES: STOP-LOSS, BREAKEVEN STOP, TRAILING TAKE-PROFIT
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
            # Dynamic Breakeven Stop (locks in fee coverage once profit >= breakeven_activation_pct)
            if peak_gain >= self.breakeven_activation_pct:
                be_stop = self.entry_price * (1.0 + self.breakeven_lock_pct)
                if price <= be_stop:
                    return {
                        "action": "BREAKEVEN_STOP",
                        "side": "Sell",
                        "qty": self.size,
                        "reduce_only": True,
                        "reason": f"Long Breakeven stop triggered (+{self.breakeven_lock_pct:.2%} locked after +{peak_gain:.2%} peak)",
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
            # Dynamic Breakeven Stop (locks in fee coverage once profit >= breakeven_activation_pct)
            if peak_gain >= self.breakeven_activation_pct:
                be_stop = self.entry_price * (1.0 - self.breakeven_lock_pct)
                if price >= be_stop:
                    return {
                        "action": "BREAKEVEN_STOP",
                        "side": "Buy",
                        "qty": self.size,
                        "reduce_only": True,
                        "reason": f"Short Breakeven stop triggered (+{self.breakeven_lock_pct:.2%} locked after +{peak_gain:.2%} peak)",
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

        # 4. COST HURDLE EVALUATION FOR NEW ENTRIES
        cost_hurdle_veto = None
        if features and brain_decision in ("BUY", "SELL"):
            spread_bps = float(features.get("spread_bps", 1.0))
            vol_pct = float(features.get("volatility_pct", features.get("volatility", 0.1) / 100.0))
            imbalance = float(features.get("imbalance", 0.0))
            regime = str(features.get("context_regime", "NEUTRAL"))
            hurdle = self.cost_engine.evaluate_entry_hurdle(
                price=price,
                spread_bps=spread_bps,
                volatility_pct=vol_pct,
                imbalance=imbalance,
                regime=regime,
            )
            if not hurdle.passed:
                cost_hurdle_veto = f"Vetoed by CostEngine: {hurdle.reason}"

        # 5. NEURAL DECISION TRANSLATION
        if brain_decision == "BUY":
            if self.side == "FLAT":
                if cost_hurdle_veto:
                    return {"action": "HOLD", "reason": cost_hurdle_veto}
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
                # Exit short cleanly to flat before establishing long (avoids double taker fee churn)
                return {
                    "action": "EXIT_TO_FLAT",
                    "side": "Buy",
                    "qty": self.size,
                    "reduce_only": True,
                    "reason": "Brain proposed BUY while SHORT; exiting to flat before new entry",
                }
            elif self.side == "LONG":
                # Add to long if exposure allows
                if cost_hurdle_veto:
                    return {"action": "HOLD", "reason": cost_hurdle_veto}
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
                if cost_hurdle_veto:
                    return {"action": "HOLD", "reason": cost_hurdle_veto}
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
                # Exit long cleanly to flat before establishing short (avoids double taker fee churn)
                return {
                    "action": "EXIT_TO_FLAT",
                    "side": "Sell",
                    "qty": self.size,
                    "reduce_only": True,
                    "reason": "Brain proposed SELL while LONG; exiting to flat before new entry",
                }
            elif self.side == "SHORT":
                # Add to short if exposure allows
                if cost_hurdle_veto:
                    return {"action": "HOLD", "reason": cost_hurdle_veto}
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

    def record_trade_placement(self, now: float) -> None:
        """Records an order placement timestamp to enforce entry cooldown."""
        self.last_trade_time = now

    def record_trade_completion(
        self,
        realized_pnl: float,
        duration_seconds: float,
        now: float,
        fee: float = 0.0,
        is_net: bool = False,
    ) -> None:
        """Updates win/loss streak, fees, and net drawdown tracking."""
        net_pnl = realized_pnl if is_net else (realized_pnl - fee)
        gross_pnl = (realized_pnl + fee) if is_net else realized_pnl
        self.total_trades += 1
        self.total_realized_pnl += net_pnl
        self.cumulative_fees += fee
        self.last_trade_time = now

        if net_pnl > 0:
            self.winning_trades += 1
            self.consecutive_losses = 0
            logger.info("Trade closed in NET PROFIT: +$%.4f (Gross: $%.4f, Fee: $%.4f, Duration: %.1fs)", net_pnl, gross_pnl, fee, duration_seconds)
        else:
            self.consecutive_losses += 1
            logger.warning("Trade closed in NET LOSS: -$%.4f (Gross: $%.4f, Fee: $%.4f, Loss streak: %d)", abs(net_pnl), gross_pnl, fee, self.consecutive_losses)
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
            "net_realized_pnl": f"{self.total_realized_pnl:+.4f}",
            "realized_pnl": f"{self.total_realized_pnl:+.4f}",
            "cumulative_fees": f"{self.cumulative_fees:.4f}",
            "consecutive_losses": self.consecutive_losses,
            "base_order_qty": self.base_order_qty,
            "max_exposure_qty": self.max_exposure_qty,
            "cooldown_seconds": self.cooldown_seconds,
            "take_profit_pct": f"{self.take_profit_pct:.2%}",
            "stop_loss_pct": f"{self.stop_loss_pct:.2%}",
            "in_cooldown": time.time() < self.cooldown_until,
        }
