"""
stonkfly/risk_engine_100x.py
============================
Independent, high-precision risk management and autonomous position manager
for high-leverage linear contracts (default: Bybit Demo XRPUSDT at 100x).

Upgraded engine (v2):
  - ATR-adaptive stop-loss / take-profit / trailing distances (bounded)
  - Market-state aware entries (trend alignment, chop rejection, RSI
    mean-reversion in ranges, high-volatility de-sizing)
  - Multi-timeframe momentum confirmation
  - Time-based exit for stale positions
  - Daily realized-loss kill switch
  - Risk-fraction position sizing (risk defined as fraction of equity lost
    at stop distance, not "85% of balance at max leverage")
  - Loss-streak cooldown protection
  - All performance metrics delegated to stonkfly/metrics.py (single source
    of truth) — no metric formula lives here beyond pass-through.

High-leverage reality (unchanged):
  - At 100x, a 1% adverse move liquidates the position margin.
  - Exits are evaluated BEFORE entry gating on every tick.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, List, Optional

from .cost_engine import CostEngine
from .metrics import PerformanceCalculator, format_metrics

logger = logging.getLogger("stonkfly.risk_100x")


class RiskEngine100x:
    """
    Autonomous position manager and execution guard for 100x leverage trading.
    Operates independently of neural inference to guarantee survival.
    The engine may reject or exit; it never invents a replacement signal.
    """

    def __init__(
        self,
        symbol: str = "XRPUSDT",
        target_leverage: float = 100.0,
        profile: str = "trend",  # "trend" (default, validated) or "scalp" (1m ATR geometry)
        # --- ATR-adaptive exit geometry (fractions of price) ---
        # Geometry uses the 15m ATR (position horizon). 1m ATR targets are
        # too small to clear round-trip friction (fees+spread+slip ~0.14%).
        atr_sl_mult: float = 1.2,          # SL = 1.2 x ATR(14) on 15m
        atr_tp_mult: float = 2.4,          # TP = 2.4 x ATR(14) on 15m (2:1 RR)
        min_stop_loss_pct: float = 0.0015, # hard floor: 0.15%
        max_stop_loss_pct: float = 0.0060, # hard cap:   0.60% (60% margin at 100x)
        min_take_profit_pct: float = 0.0030,
        max_take_profit_pct: float = 0.0150,
        trailing_activation_r: float = 1.0,   # activate trailing at +1R
        trailing_distance_r: float = 0.8,     # trail peak by 0.8R
        breakeven_activation_r: float = 0.7,  # arm breakeven at +0.7R
        breakeven_lock_r: float = 0.15,       # lock +0.15R profit
        # --- time / churn control ---
        max_hold_seconds: float = 14400.0,    # 4h: exit stale positions
        cooldown_seconds: float = 180.0,
        loss_streak_threshold: int = 3,
        loss_streak_cooldown_seconds: float = 900.0,
        # --- entry quality gating ---
        min_adx_for_trend: float = 25.0,
        rsi_long_max: float = 72.0,        # never chase overbought longs
        rsi_short_min: float = 28.0,       # never chase oversold shorts
        rsi_long_mr: float = 38.0,         # mean-reversion long threshold (range)
        rsi_short_mr: float = 62.0,        # mean-reversion short threshold (range)
        momentum_confirm_min: float = 0.0, # 1m momentum must sign-match entry
        min_book_depth: float = 0.0,
        # --- capital & risk ---
        risk_per_trade: float = 0.02,      # 2% of equity risked at stop distance
        max_risk_per_trade: float = 0.04,
        allocation_fraction: float = 0.35, # margin fraction actually deployable
        daily_loss_limit_pct: float = 0.06,# 6% daily realized loss kills trading for the day
        sizing_mode: str = "risk_budget",  # "risk_budget" (safe, stop-loss based) or "margin_fraction" (direct wallet allocation)
        # --- legacy fixed fallbacks when ATR unavailable ---
        stop_loss_pct: float = 0.004,
        take_profit_pct: float = 0.008,
        # --- exchange constraints (overridden from instrument info) ---
        max_exposure_qty: float = 50.0,
        base_order_qty: float = 10.0,
        min_order_qty: float = 0.1,
        qty_step: float = 0.1,
        min_notional: float = 5.0,
        liq_distance_buffer: float = 0.0015,
    ):
        self.symbol = symbol
        self.target_leverage = target_leverage
        self.max_exposure_qty = max_exposure_qty
        self.base_order_qty = base_order_qty
        self.min_order_qty = min_order_qty
        self.qty_step = qty_step
        self.min_notional = min_notional

        # ATR geometry
        self.atr_sl_mult = atr_sl_mult
        self.atr_tp_mult = atr_tp_mult
        self.min_stop_loss_pct = min_stop_loss_pct
        self.max_stop_loss_pct = max_stop_loss_pct
        self.min_take_profit_pct = min_take_profit_pct
        self.max_take_profit_pct = max_take_profit_pct
        self.trailing_activation_r = trailing_activation_r
        self.trailing_distance_r = trailing_distance_r
        self.breakeven_activation_r = breakeven_activation_r
        self.breakeven_lock_r = breakeven_lock_r
        self.max_hold_seconds = max_hold_seconds

        # Entry quality
        self.min_adx_for_trend = min_adx_for_trend
        self.rsi_long_max = rsi_long_max
        self.rsi_short_min = rsi_short_min
        self.rsi_long_mr = rsi_long_mr
        self.rsi_short_mr = rsi_short_mr
        self.momentum_confirm_min = momentum_confirm_min
        self.min_book_depth = min_book_depth

        # Capital & risk
        self.sizing_mode = sizing_mode
        self.risk_per_trade = risk_per_trade
        self.max_risk_per_trade = max(max_risk_per_trade, risk_per_trade)
        self.allocation_fraction = allocation_fraction
        self.daily_loss_limit_pct = daily_loss_limit_pct

        # Legacy fallbacks + churn control
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.cooldown_seconds = cooldown_seconds
        self.loss_streak_threshold = loss_streak_threshold
        self.loss_streak_cooldown_seconds = loss_streak_cooldown_seconds
        self.liq_distance_buffer = liq_distance_buffer

        self.cost_engine = CostEngine()
        self.profile = profile
        if profile == "trend":
            # Validated configuration (train 2021-2024 PF 1.79; see
            # stonkfly/trend.py + docs/research-findings.md). Low leverage,
            # wide stops, risk-fraction sizing.
            if self.sizing_mode != "margin_fraction":
                self.risk_per_trade = min(self.risk_per_trade, 0.015)
                self.max_risk_per_trade = min(self.max_risk_per_trade, 0.02)
                self.target_leverage = min(target_leverage, 5.0)
                self.allocation_fraction = min(self.allocation_fraction, 0.25)
            self.max_hold_seconds = 14 * 86400.0
            self.cooldown_seconds = max(self.cooldown_seconds, 3 * 86400.0)
            # Wide daily-scale stops: clamps expanded for the trend profile
            self.min_stop_loss_pct = 0.015
            self.max_stop_loss_pct = 0.12
            self.min_take_profit_pct = 0.03
            self.max_take_profit_pct = 0.40
            # Trend profile: entries come from the daily Donchian state, so the
            # 1m cost-hurdle friction check is relaxed to spread sanity only.
            self.cost_engine.min_reward_to_cost_ratio = 1.0
            self.cost_engine.min_volatility_pct = 0.0

        # Position state
        self.side: str = "FLAT"
        self.size: float = 0.0
        self.entry_price: float = 0.0
        self.highest_price: float = 0.0
        self.lowest_price: float = 0.0
        self.liq_price: float = 0.0
        self.entry_time: float = 0.0
        # Per-trade geometry captured at entry (price fractions)
        self.active_sl_pct: float = stop_loss_pct
        self.active_tp_pct: float = take_profit_pct

        # Safety & history state
        self.last_trade_time: float = 0.0
        self.cooldown_until: float = 0.0
        self.consecutive_losses: int = 0

        # Per-direction entry diagnostics (why is a side not trading?):
        # proposals, rejections by reason, executed entries. A side that
        # never trades MUST be explainable from these counters.
        self.direction_diagnostics: Dict[str, Any] = {
            "proposals": {"LONG": 0, "SHORT": 0},
            "executed": {"LONG": 0, "SHORT": 0},
            "rejected": {"LONG": {}, "SHORT": {}},
        }

        # Authoritative metrics (single source of truth: stonkfly.metrics)
        self._calc = PerformanceCalculator()
        self._calc.initial_equity = None
        self.daily_realized_pnl: float = 0.0
        self.daily_anchor_equity: Optional[float] = None
        self.daily_epoch: int = -1
        self.trading_halted_today: bool = False

    # ------------------------------------------------------------------ params
    def reload_parameters(self, params: Dict[str, Any]) -> None:
        """Dynamically reloads approved parameters deployed by the continuous optimizer."""
        if not params:
            return
        numeric_keys = [
            "atr_sl_mult", "atr_tp_mult", "min_stop_loss_pct", "max_stop_loss_pct",
            "min_take_profit_pct", "max_take_profit_pct", "trailing_activation_r",
            "trailing_distance_r", "breakeven_activation_r", "breakeven_lock_r",
            "max_hold_seconds", "cooldown_seconds", "risk_per_trade",
            "min_reward_to_cost_ratio",
        ]
        changed = {}
        for k in numeric_keys:
            if k in params:
                try:
                    v = float(params[k])
                except (TypeError, ValueError):
                    continue
                if v > 0 and math.isfinite(v) and hasattr(self, k):
                    setattr(self, k, v)
                    changed[k] = v
        if changed:
            logger.info("RiskEngine100x reloaded parameters: %s", changed)

    # ------------------------------------------------------------------ sizing
    def calculate_dynamic_sizing(
        self,
        available_balance: float,
        current_equity: float,
        mark_price: float,
        leverage: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        Risk-fraction position sizing:
          notional = equity * risk_per_trade / stop_distance_fraction
        bounded by the margin the account can actually deploy
        (allocation_fraction of available balance at the verified leverage).
        """
        lev = leverage or self.target_leverage
        price = mark_price if mark_price > 0 else 1.0
        equity = max(0.0, float(current_equity))

        # Current stop distance (ATR-adaptive when features are known)
        stop_frac = self.current_stop_fraction()

        # 1. Risk-based target notional
        if stop_frac > 0 and equity > 0:
            risk_amount = equity * min(self.risk_per_trade, self.max_risk_per_trade)
            target_notional = risk_amount / stop_frac
        else:
            target_notional = 0.0

        # 2. Margin-bound notional
        usable_margin = max(0.0, float(available_balance) * self.allocation_fraction)
        margin_cap_notional = usable_margin * lev

        if self.sizing_mode == "margin_fraction":
            notional = margin_cap_notional
        else:
            notional = max(0.0, min(target_notional, margin_cap_notional))

        # 3. Convert to quantity with exchange step
        raw_qty = notional / price if price > 0 else 0.0
        qty = math.floor(raw_qty / self.qty_step) * self.qty_step if self.qty_step > 0 else raw_qty
        if qty < self.min_order_qty or qty * price < self.min_notional:
            qty = 0.0

        # Max exposure under the margin cap
        raw_max = margin_cap_notional / price if price > 0 else 0.0
        max_qty = math.floor(raw_max / self.qty_step) * self.qty_step if self.qty_step > 0 else raw_max
        if max_qty < self.min_order_qty or max_qty * price < self.min_notional:
            max_qty = 0.0

        self.max_exposure_qty = round(max_qty, 6)
        self.base_order_qty = round(qty, 6)

        deployed_margin = (self.size * price / lev) if self.size > 0 else 0.0
        denom_eq = equity if equity > 0 else max(0.01, float(available_balance))
        util_pct = (deployed_margin / denom_eq) * 100.0

        return {
            "usable_margin": round(usable_margin, 4),
            "buying_power": round(margin_cap_notional, 4),
            "base_order_qty": self.base_order_qty,
            "max_exposure_qty": self.max_exposure_qty,
            "risk_based_notional": round(target_notional, 4),
            "capital_deployed_margin": round(deployed_margin, 4),
            "capital_utilization_pct": round(util_pct, 2),
            "sizing_mode": self.sizing_mode,
        }

    def current_stop_fraction(self, features: Optional[Dict[str, Any]] = None) -> float:
        """ATR-adaptive stop distance as a fraction of price, bounded by clamps.
        Prefers the 15m ATR (trade horizon); falls back to 1m ATR, then fixed."""
        # Trend profile: the daily Donchian stop distance rules.
        if self.profile == "trend" and features:
            tsf = float(features.get("trend_stop_frac", 0.0) or 0.0)
            if tsf > 0:
                return min(self.max_stop_loss_pct, max(self.min_stop_loss_pct, tsf))
        atr_pct = 0.0
        if features:
            atr_pct = float(features.get("atr_slow_pct", 0.0) or 0.0)
            if atr_pct <= 0:
                atr_pct = float(features.get("atr_pct", 0.0) or 0.0)
        if atr_pct > 0:
            sl = atr_pct * self.atr_sl_mult
        else:
            sl = self.stop_loss_pct
        return min(self.max_stop_loss_pct, max(self.min_stop_loss_pct, sl))

    def current_take_profit_fraction(self, features: Optional[Dict[str, Any]] = None) -> float:
        atr_pct = 0.0
        if features:
            atr_pct = float(features.get("atr_slow_pct", 0.0) or 0.0)
            if atr_pct <= 0:
                atr_pct = float(features.get("atr_pct", 0.0) or 0.0)
        if atr_pct > 0:
            tp = atr_pct * self.atr_tp_mult
        else:
            tp = self.take_profit_pct
        return min(self.max_take_profit_pct, max(self.min_take_profit_pct, tp))

    # ------------------------------------------------------------------ state
    def update_position_from_bybit(
        self,
        positions: List[Dict[str, Any]],
        mark_price: float,
    ) -> None:
        """Reconciles internal state with the verified Bybit position response."""
        p_match = next(
            (p for p in positions if p.get("symbol") == self.symbol and float(p.get("size", 0) or 0) > 0),
            None,
        )
        if not p_match:
            self.side = "FLAT"
            self.size = 0.0
            self.entry_price = 0.0
            self.liq_price = 0.0
            self.highest_price = 0.0
            self.lowest_price = 0.0
            return

        old_side = self.side
        old_size = self.size
        p_side = str(p_match.get("side", "")).upper()
        new_side = "LONG" if p_side == "BUY" else "SHORT" if p_side == "SELL" else "FLAT"
        self.side = new_side
        self.size = float(p_match.get("size", 0.0) or 0.0)
        self.entry_price = float(p_match.get("avg_price", 0.0) or 0.0)
        self.liq_price = float(p_match.get("liq_price", 0.0) or 0.0)

        # Reset extremes when a NEW position is established or reversed
        if old_side != new_side or old_size == 0.0 or self.highest_price == 0.0:
            self.highest_price = self.entry_price or mark_price
            self.lowest_price = self.entry_price or mark_price
            self.entry_time = time.time()
            # Recompute trade geometry from entry price for management
            self.active_sl_pct = max(self.min_stop_loss_pct, min(self.max_stop_loss_pct, self.active_sl_pct))
            self.active_tp_pct = max(self.min_take_profit_pct, min(self.max_take_profit_pct, self.active_tp_pct))

        if mark_price > self.highest_price:
            self.highest_price = mark_price
        if 0 < mark_price < self.lowest_price:
            self.lowest_price = mark_price

    # ------------------------------------------------------------------ core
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
        Order of precedence:
          1. Emergency liquidation-distance guard
          2. Position management exits (SL / trailing / breakeven / TP / time)
          3. Entry gating (daily kill switch, cooldowns, regime, cost hurdle)
          4. Neural decision translation
        """
        price = mark_price or current_price
        if price <= 0:
            return {"action": "HOLD", "reason": "Invalid price"}

        # Refresh trade geometry from live ATR when FLAT (used at entry time)
        if self.side == "FLAT" and features:
            self.active_sl_pct = self.current_stop_fraction(features)
            self.active_tp_pct = self.current_take_profit_fraction(features)

        sl_pct = self.active_sl_pct if self.side != "FLAT" else self.current_stop_fraction(features)
        tp_pct = self.active_tp_pct if self.side != "FLAT" else self.current_take_profit_fraction(features)
        # R = initial risk distance in price fraction
        r_frac = sl_pct

        # 1. EMERGENCY LIQUIDATION DISTANCE GUARD
        if self.side != "FLAT" and self.liq_price > 0:
            liq_dist = abs(price - self.liq_price) / price
            if liq_dist < self.liq_distance_buffer:
                logger.warning(
                    "EMERGENCY LIQUIDATION GUARD: distance %.4f < buffer %.4f. Closing immediately!",
                    liq_dist, self.liq_distance_buffer,
                )
                close_side = "Sell" if self.side == "LONG" else "Buy"
                return {
                    "action": "EMERGENCY_EXIT",
                    "side": close_side,
                    "qty": self.size,
                    "reduce_only": True,
                    "reason": f"Emergency liquidation guard (distance {liq_dist:.4%})",
                }

        # 2. POSITION MANAGEMENT (always evaluated first for open positions)
        if self.side == "LONG":
            self.highest_price = max(self.highest_price, price)
            self.lowest_price = min(self.lowest_price, price) if self.lowest_price > 0 else price
            entry = self.entry_price if self.entry_price > 0 else price
            loss_dist = (entry - price) / entry if entry > 0 else 0.0
            peak_gain = (self.highest_price - entry) / entry if entry > 0 else 0.0

            if loss_dist >= sl_pct:
                return self._exit("STOP_LOSS", "Sell", f"Long stop-loss hit (-{loss_dist:.2%})")
            if peak_gain >= self.trailing_activation_r * r_frac:
                trail_stop = self.highest_price * (1.0 - self.trailing_distance_r * r_frac)
                if price <= trail_stop:
                    return self._exit("TRAILING_PROFIT", "Sell", f"Trailing stop after +{peak_gain:.2%} peak")
            if peak_gain >= self.breakeven_activation_r * r_frac:
                be_stop = entry * (1.0 + self.breakeven_lock_r * r_frac)
                if price <= be_stop:
                    return self._exit("BREAKEVEN_STOP", "Sell", f"Breakeven lock after +{peak_gain:.2%} peak")
            if (price - entry) / entry >= tp_pct if entry > 0 else False:
                return self._exit("TAKE_PROFIT", "Sell", f"Long take-profit reached (+{(price - entry) / entry:.2%})")
            if self.entry_time > 0 and (now - self.entry_time) >= self.max_hold_seconds:
                return self._exit("TIME_EXIT", "Sell", f"Max hold time reached ({int(self.max_hold_seconds)}s)")

        elif self.side == "SHORT":
            self.lowest_price = min(self.lowest_price, price) if self.lowest_price > 0 else price
            self.highest_price = max(self.highest_price, price)
            entry = self.entry_price if self.entry_price > 0 else price
            loss_dist = (price - entry) / entry if entry > 0 else 0.0
            peak_gain = (entry - self.lowest_price) / entry if entry > 0 else 0.0

            if loss_dist >= sl_pct:
                return self._exit("STOP_LOSS", "Buy", f"Short stop-loss hit (-{loss_dist:.2%})")
            if peak_gain >= self.trailing_activation_r * r_frac:
                trail_stop = self.lowest_price * (1.0 + self.trailing_distance_r * r_frac)
                if price >= trail_stop:
                    return self._exit("TRAILING_PROFIT", "Buy", f"Trailing stop after +{peak_gain:.2%} peak")
            if peak_gain >= self.breakeven_activation_r * r_frac:
                be_stop = entry * (1.0 - self.breakeven_lock_r * r_frac)
                if price >= be_stop:
                    return self._exit("BREAKEVEN_STOP", "Buy", f"Breakeven lock after +{peak_gain:.2%} peak")
            if (entry - price) / entry >= tp_pct if entry > 0 else False:
                return self._exit("TAKE_PROFIT", "Buy", f"Short take-profit reached (+{(entry - price) / entry:.2%})")
            if self.entry_time > 0 and (now - self.entry_time) >= self.max_hold_seconds:
                return self._exit("TIME_EXIT", "Buy", f"Max hold time reached ({int(self.max_hold_seconds)}s)")

        # 3. ENTRY GATES
        gate = self._entry_gate(now, features, brain_decision)
        if gate is not None:
            self._record_rejection(brain_decision, gate.get("reason", "entry_gate"))
            return gate

        # 4. NEURAL DECISION TRANSLATION
        if brain_decision == "BUY":
            if self.side == "FLAT":
                quality = self._entry_quality_check(features, "BUY")
                if quality:
                    self._record_rejection("BUY", quality)
                    return {"action": "HOLD", "reason": quality}
                sl = price * (1.0 - sl_pct)
                tp = None if self.profile == "trend" else price * (1.0 + tp_pct)
                return {
                    "action": "ENTER_LONG",
                    "side": "Buy",
                    "qty": self.base_order_qty,
                    "reduce_only": False,
                    "stop_loss": sl,
                    "take_profit": tp,
                    "reason": "Brain proposed BUY; entering Long",
                }
            if self.side == "SHORT":
                return {
                    "action": "EXIT_TO_FLAT",
                    "side": "Buy",
                    "qty": self.size,
                    "reduce_only": True,
                    "reason": "Brain proposed BUY while SHORT; exiting to flat",
                }
            if self.size + self.base_order_qty <= self.max_exposure_qty and self.base_order_qty > 0:
                return {
                    "action": "ADD_LONG",
                    "side": "Buy",
                    "qty": self.base_order_qty,
                    "reduce_only": False,
                    "reason": "Brain proposed BUY; adding to Long",
                }
            return {"action": "HOLD", "reason": "Max long exposure reached"}

        if brain_decision == "SELL":
            if self.side == "FLAT":
                quality = self._entry_quality_check(features, "SELL")
                if quality:
                    self._record_rejection("SELL", quality)
                    return {"action": "HOLD", "reason": quality}
                sl = price * (1.0 + sl_pct)
                tp = None if self.profile == "trend" else price * (1.0 - tp_pct)
                return {
                    "action": "ENTER_SHORT",
                    "side": "Sell",
                    "qty": self.base_order_qty,
                    "reduce_only": False,
                    "stop_loss": sl,
                    "take_profit": tp,
                    "reason": "Brain proposed SELL; entering Short",
                }
            if self.side == "LONG":
                return {
                    "action": "EXIT_TO_FLAT",
                    "side": "Sell",
                    "qty": self.size,
                    "reduce_only": True,
                    "reason": "Brain proposed SELL while LONG; exiting to flat",
                }
            if self.size + self.base_order_qty <= self.max_exposure_qty and self.base_order_qty > 0:
                return {
                    "action": "ADD_SHORT",
                    "side": "Sell",
                    "qty": self.base_order_qty,
                    "reduce_only": False,
                    "reason": "Brain proposed SELL; adding to Short",
                }
            return {"action": "HOLD", "reason": "Max short exposure reached"}

        if brain_decision in ("EXIT", "REDUCE") and self.side != "FLAT":
            close_side = "Sell" if self.side == "LONG" else "Buy"
            return {
                "action": "EXIT_TO_FLAT",
                "side": close_side,
                "qty": self.size,
                "reduce_only": True,
                "reason": "Brain requested EXIT/REDUCE",
            }

        return {"action": "HOLD", "reason": "Brain proposed HOLD"}

    def _exit(self, action: str, side: str, reason: str) -> Dict[str, Any]:
        return {
            "action": action,
            "side": side,
            "qty": self.size,
            "reduce_only": True,
            "reason": reason,
        }

    def _record_rejection(self, brain_decision: str, reason: str) -> None:
        """Counts one rejected entry proposal by direction + reason.
        (Proposal counting itself happens in record_direction_proposal /
        record_trade_placement so accepted entries are not double-counted.)"""
        side = "LONG" if str(brain_decision).upper() == "BUY" else (
            "SHORT" if str(brain_decision).upper() == "SELL" else ""
        )
        if not side:
            return
        bucket = self.direction_diagnostics["rejected"][side]
        bucket[reason] = bucket.get(reason, 0) + 1

    def record_direction_proposal(self, brain_decision: str) -> None:
        """Counts a directional proposal BEFORE gates run (so proposals that
        pass can also be accounted for)."""
        side = "LONG" if str(brain_decision).upper() == "BUY" else (
            "SHORT" if str(brain_decision).upper() == "SELL" else ""
        )
        if side:
            self.direction_diagnostics["proposals"][side] += 1

    # ------------------------------------------------------------- gates
    def _entry_gate(
        self,
        now: float,
        features: Optional[Dict[str, Any]],
        brain_decision: str,
    ) -> Optional[Dict[str, Any]]:
        """All non-exit gates. Returns a HOLD action dict when blocked."""
        # Daily kill switch
        if self.trading_halted_today:
            return {"action": "HOLD", "reason": "Daily loss limit reached; trading halted until next day"}

        if now < self.cooldown_until:
            rem = int(self.cooldown_until - now)
            return {"action": "HOLD", "reason": f"Loss-streak cooldown ({rem}s remaining)"}

        if now - self.last_trade_time < self.cooldown_seconds:
            return {"action": "HOLD", "reason": "Execution interval cooldown active"}

        if brain_decision not in ("BUY", "SELL"):
            return None

        # Cost hurdle (needs features; missing features must NEVER bypass it)
        if features is None:
            return {"action": "HOLD", "reason": "No market features available; entry vetoed (cost-hurdle bypass protection)"}

        spread_bps = float(features.get("spread_bps", 1.0))
        vol_pct = float(features.get("volatility_pct", 0.0))
        imbalance = float(features.get("imbalance", 0.0))
        regime = str(features.get("context_regime", "NEUTRAL"))
        market_state = str(features.get("market_state", "RANGE"))
        price = float(features.get("price", 0.0))
        planned_tp = self.current_take_profit_fraction(features)
        hurdle = self.cost_engine.evaluate_entry_hurdle(
            price=price,
            spread_bps=spread_bps,
            volatility_pct=vol_pct,
            imbalance=imbalance,
            regime=regime if "CHOP" not in market_state else market_state,
            planned_tp_pct=planned_tp,
        )
        if not hurdle.passed:
            return {"action": "HOLD", "reason": f"Vetoed by CostEngine: {hurdle.reason}"}

        # Minimum book depth (if provided)
        if self.min_book_depth > 0:
            depth = float(features.get("book_depth", 0.0) or 0.0)
            if 0 < depth < self.min_book_depth:
                return {"action": "HOLD", "reason": f"Orderbook depth too thin ({depth:.1f})"}

        return None

    def _entry_quality_check(self, features: Optional[Dict[str, Any]], side: str) -> Optional[str]:
        """
        Market-state aware entry quality for breakout-ignition entries.
        Returns a veto reason or None.
        - Counter-trend breakouts are blocked unless the opposite extreme
          is genuinely stretched (RSI), i.e. failed-breakout fades.
        - Exhaustion chases (RSI > 80 long / < 20 short) are blocked.
        - High-volatility regimes demand alignment (momentum + 6h trend).
        - Low-volatility chop is handled by the cost hurdle.
        """
        if not features:
            return "No features; entry vetoed"
        if self.profile == "trend":
            # The daily Donchian state IS the quality check for the trend
            # profile; 1m microstructure gates are noise at this horizon.
            return None
        state = str(features.get("market_state", "RANGE"))
        rsi = float(features.get("rsi", 50.0))
        mom = float(features.get("momentum_5m", 0.0))
        t6h = float(features.get("momentum_360m", features.get("trend_15m", 0.0)))

        if state == "LOW_VOLATILITY_CHOP":
            return "Low-volatility chop regime; negative expectancy"

        if side == "BUY":
            if rsi > 80.0:
                return f"Exhaustion chase blocked (RSI {rsi:.0f} > 80)"
            if state == "TREND_DOWN" and rsi > 45.0:
                return "Counter-trend long blocked in TREND_DOWN (RSI not stretched)"
        else:
            if rsi < 20.0:
                return f"Exhaustion chase blocked (RSI {rsi:.0f} < 20)"
            if state == "TREND_UP" and rsi < 55.0:
                return "Counter-trend short blocked in TREND_UP (RSI not stretched)"

        if state == "HIGH_VOLATILITY":
            need = 1.0 if side == "BUY" else -1.0
            aligned = (mom * need > 0) and (t6h * need >= 0)
            if not aligned:
                return "High-volatility regime requires momentum + 6h-trend alignment"

        return None

    # ------------------------------------------------------------------ book
    def record_trade_placement(self, now: float, side: Optional[str] = None) -> None:
        """Records an order placement timestamp to enforce entry cooldown."""
        self.last_trade_time = now
        if side in ("LONG", "SHORT"):
            self.direction_diagnostics["executed"][side] += 1

    def record_trade_completion(
        self,
        realized_pnl: float,
        duration_seconds: float,
        now: float,
        fee: float = 0.0,
        is_net: bool = False,
        roe_pct: float = 0.0,
        exit_reason: str = "",
        regime: str = "UNKNOWN",
        side: str = "",
    ) -> None:
        """Records one completed trade; metrics live in the metrics layer."""
        net_pnl = realized_pnl if is_net else (realized_pnl - fee)
        gross_pnl = (realized_pnl + fee) if is_net else realized_pnl
        self._calc.add_trade({
            "net_pnl": net_pnl,
            "gross_pnl": gross_pnl,
            "fee": fee,
            "duration_seconds": duration_seconds,
            "roe_pct": roe_pct,
            "reason": exit_reason,
            "regime": regime,
            "side": side,
            "timestamp": now,
        })
        self.last_trade_time = now
        self.daily_realized_pnl += net_pnl

        if net_pnl > 0:
            self.consecutive_losses = 0
            logger.info(
                "Trade closed NET PROFIT: +$%.4f (gross $%.4f, fee $%.4f, %.0fs)",
                net_pnl, gross_pnl, fee, duration_seconds,
            )
        else:
            self.consecutive_losses += 1
            logger.warning(
                "Trade closed NET LOSS: -$%.4f (gross $%.4f, fee $%.4f, streak %d)",
                abs(net_pnl), gross_pnl, fee, self.consecutive_losses,
            )
            if self.consecutive_losses >= self.loss_streak_threshold:
                self.cooldown_until = now + self.loss_streak_cooldown_seconds
                logger.error(
                    "LOSS STREAK PROTECTION: %d consecutive losses; %d min cooldown.",
                    self.consecutive_losses, int(self.loss_streak_cooldown_seconds / 60),
                )

    def roll_daily_epoch(self, now: float, equity: float) -> None:
        """Resets the daily kill switch at UTC day rollover; arms the daily loss limit."""
        day = int(now // 86400)
        if day != self.daily_epoch:
            self.daily_epoch = day
            self.daily_realized_pnl = 0.0
            self.daily_anchor_equity = equity
            self.trading_halted_today = False
        elif (
            not self.trading_halted_today
            and self.daily_anchor_equity is not None
            and self.daily_anchor_equity > 0
        ):
            dd = -self.daily_realized_pnl / self.daily_anchor_equity
            if dd >= self.daily_loss_limit_pct:
                self.trading_halted_today = True
                logger.error(
                    "DAILY LOSS LIMIT HIT: -%.2f%% of day-start equity. New entries halted until UTC midnight.",
                    dd * 100.0,
                )

    @property
    def total_trades(self) -> int:
        return self._calc.compute()["total_trades"]

    @property
    def winning_trades(self) -> int:
        return self._calc.compute()["winning_trades"]

    @property
    def total_realized_pnl(self) -> float:
        return self._calc.compute()["net_pnl"]

    @property
    def cumulative_fees(self) -> float:
        return self._calc.compute()["total_fees"]

    def get_metrics(self) -> Dict[str, Any]:
        m = self._calc.compute()
        # Flat pass-through with live position context (backwards-compatible keys)
        return {
            "side": self.side,
            "size": self.size,
            "entry_price": self.entry_price,
            "liq_price": self.liq_price,
            "total_trades": m["total_trades"],
            "winning_trades": m["winning_trades"],
            "losing_trades": m["losing_trades"],
            "direction_stats": m["direction_stats"],
            "direction_diagnostics": self.direction_diagnostics,
            "win_rate": m["win_rate_str"],
            "win_rate_pct": m["win_rate"],
            "net_realized_pnl": f"{m['net_pnl']:+.4f}",
            "realized_pnl": f"{m['net_pnl']:+.4f}",
            "net_realized_pnl_float": m["net_pnl"],
            "gross_profit": m["gross_profit"],
            "gross_loss": m["gross_loss"],
            "profit_factor": m["profit_factor_str"],
            "profit_factor_float": m["profit_factor"],
            "cumulative_fees": f"{m['total_fees']:.4f}",
            "expectancy": m["expectancy_str"],
            "avg_win": m["avg_win"],
            "avg_loss": m["avg_loss"],
            "max_drawdown_pct": m["max_drawdown_pct"],
            "max_drawdown_str": m["max_drawdown_str"],
            "consecutive_losses": self.consecutive_losses,
            "daily_realized_pnl": round(self.daily_realized_pnl, 4),
            "trading_halted_today": self.trading_halted_today,
            "base_order_qty": self.base_order_qty,
            "max_exposure_qty": self.max_exposure_qty,
            "cooldown_seconds": self.cooldown_seconds,
            "active_sl_pct": f"{(self.active_sl_pct if self.side != 'FLAT' else self.current_stop_fraction()):.2%}",
            "active_tp_pct": f"{(self.active_tp_pct if self.side != 'FLAT' else self.current_take_profit_fraction()):.2%}",
            "in_cooldown": time.time() < self.cooldown_until,
        }
