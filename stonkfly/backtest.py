"""
stonkfly/backtest.py
====================
Deterministic, realistic event-driven backtester for the Fly Brain trading
system's ENGINE layer (risk management + cost hurdle + Cortex gate).

Honesty statement
-----------------
The full MaleCNS fly-brain simulation needs ~3 seconds of CPU per decision,
so replaying years of 1m history through the biological network is not
feasible. This backtester drives the SAME RiskEngine100x / CostEngine /
MarketPreprocessor / Cortex code paths used live, with a transparent
momentum proposal signal standing in for the fly brain's proposals.
The comparison "engine before vs engine after" is therefore apples-to-apples
at the engine layer; the fly brain itself is validated in live demo trading.

Realism rules
-------------
  * Decisions are made on the CLOSE of candle t using only completed candles.
  * Entry fills happen at the OPEN of candle t+1 with adverse slippage.
  * Intrabar exits are conservative: stop-loss / trailing / breakeven are
    checked at the bar's ADVERSE extreme first; only if untriggered is the
    take-profit checked at the favorable extreme. Gaps through a stop fill
    at the worse open price.
  * Taker fees are charged on both legs (default 0.055% per side, Bybit VIP0).
  * Perpetual funding (default 0.01% per 8h held) is charged on position
    notional.
  * Identical inputs + config produce byte-identical results (no randomness).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .cortex import Cortex
from .market_preprocessor import MarketPreprocessor, propose_signal
from .metrics import PerformanceCalculator, compute_metrics, format_metrics
from .risk_engine_100x import RiskEngine100x

logger = logging.getLogger("stonkfly.backtest")

ONE_MINUTE_MS = 60_000


@dataclass
class BacktestConfig:
    initial_equity: float = 10_000.0
    leverage: float = 100.0
    taker_fee: float = 0.00055          # per side
    slippage_frac: float = 0.00015      # 1.5 bps adverse slippage on market fills
    spread_bps_assumed: float = 3.0     # synthetic spread (no historical book)
    funding_rate_8h: float = 0.0001     # 0.01% per 8h on notional
    momentum_threshold: float = 0.0008  # 5-bar momentum fraction for proposals
    cooldown_seconds: float = 180.0
    fee_stress_multiplier: float = 1.0
    allowed_directions: str = "both"    # "both" | "long_only" | "short_only"
    # --- OLD engine parameters (for the before/after baseline) ---
    legacy_mode: bool = False

    def __post_init__(self):
        if self.initial_equity <= 0:
            raise ValueError("initial_equity must be positive")


LEGACY_PARAMS = dict(
    # v1 engine geometry (fixed fractions, no ATR adaptation)
    atr_sl_mult=0.0,        # 0 disables ATR adaptation -> fixed fallback
    atr_tp_mult=0.0,
    min_stop_loss_pct=0.004,
    max_stop_loss_pct=0.004,
    min_take_profit_pct=0.010,
    max_take_profit_pct=0.010,
    stop_loss_pct=0.004,
    take_profit_pct=0.010,
    trailing_activation_r=1.25,   # 0.5% / 0.4%
    trailing_distance_r=0.5,      # 0.2% / 0.4%
    breakeven_activation_r=0.625, # 0.25% / 0.4%
    breakeven_lock_r=0.3,         # 0.12% / 0.4%
    max_hold_seconds=1e9,         # no time exit
    cooldown_seconds=180.0,
    risk_per_trade=0.85,          # v1 sizing: 85% of balance deployed at 100x
    allocation_fraction=0.85,
    daily_loss_limit_pct=1.0,     # v1 had no daily kill switch
)


def _synthetic_quote(close: float, spread_bps: float) -> Dict[str, float]:
    half = close * spread_bps / 10000.0 / 2.0
    return {"bid": close - half, "ask": close + half, "last": close}


class Backtester:
    """Event-driven engine-layer backtest over 1m candle records."""

    def __init__(
        self,
        candles: List[Dict[str, float]],
        config: BacktestConfig,
        cortex: Optional[Cortex] = None,
        symbol: str = "XRPUSDT",
        feature_frame=None,
    ):
        """
        `feature_frame`: optional precomputed stonkfly.features_fast frame
        aligned 1:1 with `candles` (machine-precision-identical to the
        incremental path — see tests). Supplying it makes long backtests
        ~10x faster by skipping per-bar indicator recomputation.
        """
        self.candles = candles
        self.cfg = config
        self.cortex = cortex
        self.symbol = symbol
        self.preprocessor = MarketPreprocessor(symbol=symbol)
        self.feature_frame = feature_frame
        self._frame_arrays = None
        if feature_frame is not None:
            from .features_fast import feature_row_to_dict  # noqa: F401
            self._frame_arrays = {c: feature_frame[c].to_numpy() for c in feature_frame.columns}
        self._reset()

    def _reset(self) -> None:
        params = dict(LEGACY_PARAMS) if self.cfg.legacy_mode else {}
        params["cooldown_seconds"] = self.cfg.cooldown_seconds
        self.engine = RiskEngine100x(symbol=self.symbol, **params)
        self.engine.target_leverage = self.cfg.leverage
        # Cost engine fee scale for stress tests
        self.engine.cost_engine.taker_fee_pct = self.cfg.taker_fee * self.cfg.fee_stress_multiplier
        self.engine.cost_engine.round_trip_fee_pct = self.engine.cost_engine.taker_fee_pct * 2.0
        self.equity = self.cfg.initial_equity
        self.equity_curve: List[float] = [self.cfg.initial_equity]
        self.trades: List[Dict[str, Any]] = []
        # Per-direction proposal/execution/rejection accounting (why is a
        # side missing? this makes it impossible to hide).
        self.diagnostics: Dict[str, Any] = {
            "proposals": {"LONG": 0, "SHORT": 0},
            "executed": {"LONG": 0, "SHORT": 0},
            "rejected": {"LONG": {}, "SHORT": {}},
            "exits": {"LONG": {}, "SHORT": {}},
            "profitable": {"LONG": 0, "SHORT": 0},
            "losing": {"LONG": 0, "SHORT": 0},
        }
        self.entry_index: int = -1
        self.entry_price: float = 0.0
        self.entry_qty: float = 0.0
        self.entry_time_ms: int = 0
        self.entry_fees: float = 0.0
        self.entry_frame: Optional[Dict[str, Any]] = None
        self.position_side: str = "FLAT"
        self._last_funding_charge_ms: int = 0
        self.funding_paid: float = 0.0

    # ---------------------------------------------------------------- helpers
    def _fee_rate(self) -> float:
        return self.cfg.taker_fee * self.cfg.fee_stress_multiplier

    def _apply_funding(self, now_ms: int, notional: float) -> None:
        if self.cfg.funding_rate_8h == 0 or notional <= 0:
            return
        if self._last_funding_charge_ms == 0:
            self._last_funding_charge_ms = now_ms
            return
        elapsed = now_ms - self._last_funding_charge_ms
        periods = elapsed // (8 * 3_600_000)
        if periods > 0:
            cost = notional * self.cfg.funding_rate_8h * periods
            self.equity -= cost
            self.funding_paid += cost
            self._last_funding_charge_ms += periods * 8 * 3_600_000

    def _record_exit(self, exit_price: float, exit_reason: str, bar_index: int, now_s: float) -> None:
        direction = 1.0 if self.position_side == "LONG" else -1.0
        gross = (exit_price - self.entry_price) * self.entry_qty * direction
        exit_fee = exit_price * self.entry_qty * self._fee_rate()
        fees = self.entry_fees + exit_fee
        net = gross - fees
        self.equity += net
        duration_s = max(60.0, (self.candles[bar_index]["start"] - self.entry_time_ms) / 1000.0)
        notional = self.entry_price * self.entry_qty
        margin = max(0.05, notional / self.cfg.leverage)
        self.engine.record_trade_completion(
            realized_pnl=gross,
            duration_seconds=duration_s,
            now=now_s,
            fee=fees,
            is_net=False,
            roe_pct=(net / margin * 100.0),
            exit_reason=exit_reason,
            side=self.position_side,
        )
        self.trades.append({
            "net_pnl": net,
            "gross_pnl": gross,
            "fee": fees,
            "duration_seconds": duration_s,
            "roe_pct": (net / margin * 100.0),
            "reason": exit_reason,
            "side": self.position_side,
            "entry_index": self.entry_index,
            "exit_index": bar_index,
            "entry_time": int(self.entry_time_ms),
            "exit_time": int(self.candles[bar_index]["start"]),
            "entry_price": self.entry_price,
            "exit_price": exit_price,
            "qty": self.entry_qty,
            "regime": (getattr(self, "entry_frame", None) or {}).get("market_state", "UNKNOWN"),
        })
        self._diag_exit(self.position_side, exit_reason, net)
        self.position_side = "FLAT"
        self.entry_qty = 0.0
        self.entry_price = 0.0
        self.entry_index = -1
        self.entry_fees = 0.0
        self.entry_time_ms = 0
        self.entry_frame = None
        self._last_funding_charge_ms = 0
        # CRITICAL: clear the engine's position state too, otherwise a stale
        # entry_price/side blocks all future entries (found by smoke test).
        self.engine.update_position_from_bybit([], mark_price=0.0)

    # ------------------------------------------------------------------ main
    def run(self, progress_every: int = 0) -> Dict[str, Any]:
        self._reset()
        cfg = self.cfg
        candles = self.candles
        n = len(candles)
        if n < 300:
            raise ValueError("Need at least 300 candles (feature warmup)")

        decision_time_s = candles[0]["start"] / 1000.0
        warmup = 260  # bars reserved for indicator warmup (no labels/entries)

        for t in range(warmup, n - 1):
            bar = candles[t]
            nxt = candles[t + 1]
            close = bar["close"]
            high = bar["high"]
            low = bar["low"]
            now_ms = bar["start"]
            now_s = now_ms / 1000.0
            decision_time_s = now_s

            # 1. Features at the CLOSE of bar t from completed candles only.
            # Fast path: precomputed vectorized frame (verified identical).
            if self._frame_arrays is not None:
                features = self._features_from_frame(t, close)
            else:
                window_start = max(0, t + 1 - 960)
                self.preprocessor.update_candles_for_backtest(candles[window_start:t + 1])
                quote = _synthetic_quote(close, cfg.spread_bps_assumed)
                context = {
                    "btc_price": 0.0, "btc_change_1m": 0.0, "eth_price": 0.0,
                    "eth_change_1m": 0.0, "regime": "NEUTRAL_CONSOLIDATION", "macro_bias": 0.0,
                }
                features = self.preprocessor.compute_features(quote, {"imbalance": 0.0, "total_depth": 0.0}, context)

            # 2. Funding on open position
            if self.position_side != "FLAT":
                self._apply_funding(now_ms, self.entry_price * self.entry_qty)

            # 3. Daily epoch / kill switch
            self.engine.roll_daily_epoch(now_s, self.equity)

            # 4. Position management (conservative intrabar order)
            if self.position_side != "FLAT":
                exit_price, exit_reason = self._manage_position(bar, t, now_s)
                if exit_reason:
                    self._record_exit(exit_price, exit_reason, t, now_s)
                self.equity_curve.append(self.equity)

            # 5. Entries decided at close of t, filled at open of t+1
            if self.position_side == "FLAT":
                proposal = self._propose(features)
                side_key = "LONG" if proposal == "BUY" else ("SHORT" if proposal == "SELL" else "")
                if side_key:
                    self.diagnostics["proposals"][side_key] += 1
                if side_key and self._direction_blocked(side_key):
                    self._reject(side_key, "DIRECTION_DISABLED")
                    proposal = "HOLD"
                if proposal in ("BUY", "SELL"):
                    # Cortex gate (veto-only)
                    if self.cortex is not None:
                        approved, _conf, _why = self.cortex.approve(features, proposal)
                        if not approved:
                            self._reject(side_key, "CORTEX_VETO")
                            proposal = "HOLD"
                if proposal in ("BUY", "SELL"):
                    sizing = self.engine.calculate_dynamic_sizing(
                        available_balance=self.equity,
                        current_equity=self.equity,
                        mark_price=close,
                        leverage=cfg.leverage,
                    )
                    action = self.engine.evaluate(
                        brain_decision=proposal,
                        current_price=close,
                        mark_price=close,
                        now=now_s,
                        features=features,
                    )
                    act = action.get("action")
                    if act not in ("ENTER_LONG", "ENTER_SHORT"):
                        # classify the engine veto for the diagnostics panel
                        reason = str(action.get("reason", "engine_veto"))
                        if "cooldown" in reason.lower():
                            self._reject(side_key, "COOLDOWN")
                        elif "costengine" in reason.lower() or "cost hurdle" in reason.lower():
                            self._reject(side_key, "COST_HURDLE")
                        elif "chop" in reason.lower():
                            self._reject(side_key, "CHOP_REGIME")
                        elif "exhaustion" in reason.lower():
                            self._reject(side_key, "EXHAUSTION")
                        elif "counter-trend" in reason.lower():
                            self._reject(side_key, "COUNTER_TREND")
                        elif "alignment" in reason.lower():
                            self._reject(side_key, "VOL_ALIGNMENT")
                        elif "halted" in reason.lower():
                            self._reject(side_key, "DAILY_HALT")
                        elif "features" in reason.lower():
                            self._reject(side_key, "NO_FEATURES")
                        else:
                            self._reject(side_key, "ENGINE_VETO")
                    if act in ("ENTER_LONG", "ENTER_SHORT"):
                        fill = self._fill_price(nxt["open"], proposal)
                        qty = action.get("qty", 0.0) or sizing["base_order_qty"]
                        if qty <= 0 or fill * qty < 5.0:
                            self._reject(side_key, "MIN_NOTIONAL")
                        else:
                            self.position_side = "LONG" if act == "ENTER_LONG" else "SHORT"
                            self.entry_price = fill
                            self.entry_qty = qty
                            self.entry_index = t + 1
                            self.entry_time_ms = nxt["start"]
                            self.entry_fees = fill * qty * self._fee_rate()
                            self.equity -= self.entry_fees
                            self.engine.record_trade_placement(now_s)
                            self._diag_executed()
                            self.entry_frame = {k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v) for k, v in (features or {}).items()}
                            self.engine.update_position_from_bybit(
                                [{
                                    "symbol": self.symbol,
                                    "side": "Buy" if self.position_side == "LONG" else "Sell",
                                    "size": qty,
                                    "avg_price": fill,
                                    "liq_price": fill * (1 - 0.009 if self.position_side == "LONG" else -0.009),
                                }],
                                mark_price=fill,
                            )
            else:
                # while in position, still track extremes through the engine
                self.engine.update_position_from_bybit(
                    [{
                        "symbol": self.symbol,
                        "side": "Buy" if self.position_side == "LONG" else "Sell",
                        "size": self.entry_qty,
                        "avg_price": self.entry_price,
                        "liq_price": self.entry_price * (1 - 0.009 if self.position_side == "LONG" else -0.009),
                    }],
                    mark_price=close,
                )

            if progress_every and (t - warmup) % progress_every == 0:
                logger.info(
                    "backtest %s: bar %d/%d equity=%.2f trades=%d",
                    self.symbol, t, n, self.equity, len(self.trades),
                )

        # Force-close any open position at the last close for clean metrics
        if self.position_side != "FLAT" and n >= 2:
            last_close = candles[-1]["close"]
            exit_price = last_close * (1 - self.cfg.slippage_frac if self.position_side == "LONG" else 1 + self.cfg.slippage_frac)
            self._record_exit(exit_price, "END_OF_DATA", n - 1, candles[-1]["start"] / 1000.0)

        metrics = compute_metrics(self.trades, self.equity_curve, self.cfg.initial_equity)
        metrics["funding_paid"] = round(self.funding_paid, 4)
        metrics["final_equity"] = round(self.equity, 4)
        metrics["initial_equity"] = self.cfg.initial_equity
        metrics["diagnostics"] = self.diagnostics
        return metrics

    # ------------------------------------------------------------- internals
    def _direction_blocked(self, side_key: str) -> bool:
        d = self.cfg.allowed_directions
        return (d == "long_only" and side_key == "SHORT") or (d == "short_only" and side_key == "LONG")

    def _reject(self, side_key: str, reason: str) -> None:
        if side_key in ("LONG", "SHORT"):
            r = self.diagnostics["rejected"][side_key]
            r[reason] = r.get(reason, 0) + 1

    def _diag_executed(self) -> None:
        if self.position_side in ("LONG", "SHORT"):
            self.diagnostics["executed"][self.position_side] += 1

    def _diag_exit(self, side: str, reason: str, net_pnl: float) -> None:
        if side not in ("LONG", "SHORT"):
            return
        r = self.diagnostics["exits"][side]
        r[reason] = r.get(reason, 0) + 1
        if net_pnl > 0:
            self.diagnostics["profitable"][side] += 1
        else:
            self.diagnostics["losing"][side] += 1

    def _features_from_frame(self, t: int, close: float) -> Dict[str, Any]:
        """Feature dict from the precomputed vectorized frame (fast path)."""
        a = self._frame_arrays
        half = close * self.cfg.spread_bps_assumed / 10000.0 / 2.0
        def g(col):
            v = a[col][t]
            return float(v) if v == v else 0.0  # NaN guard
        return {
            "price": close,
            "bid": close - half, "ask": close + half,
            "spread": 2 * half, "spread_bps": self.cfg.spread_bps_assumed,
            "imbalance": 0.0, "book_depth": 0.0,
            "volatility": g("volatility_pct") * 100.0,
            "volatility_pct": g("volatility_pct"),
            "atr": g("atr_pct") * close,
            "atr_pct": g("atr_pct"),
            "atr_slow": g("atr_slow_pct") * close,
            "atr_slow_pct": g("atr_slow_pct"),
            "atr_15m_pct": g("atr_slow_pct"),
            "rsi": g("rsi"),
            "ema_slope": g("ema_slope"),
            "adx": g("adx"),
            "momentum_5m": g("momentum_5m"),
            "momentum_30m": g("momentum_30m"),
            "momentum_60m": g("momentum_60m"),
            "momentum_240m": g("momentum_240m"),
            "momentum_360m": g("momentum_360m"),
            "trend_5m": g("momentum_240m"),
            "trend_15m": g("momentum_360m"),
            "volume_z": g("volume_z"),
            "body_ratio": g("body_ratio"),
            "range_position": g("range_position"),
            "context_bias": 0.0,
            "context_regime": "NEUTRAL_CONSOLIDATION",
            "market_state": str(a["market_state"][t]),
            "prior_hi20": g("prior_hi20"),
            "prior_lo20": g("prior_lo20"),
            "breakout_up": bool(a["breakout_up"][t]),
            "breakout_dn": bool(a["breakout_dn"][t]),
        }

    def _propose(self, features: Dict[str, Any]) -> str:
        """Regime-aware proposal standing in for the fly brain's BUY/SELL."""
        return propose_signal(features, self.cfg.momentum_threshold)

    def _fill_price(self, open_price: float, side: str) -> float:
        slip = self.cfg.slippage_frac
        return open_price * (1 + slip) if side == "BUY" else open_price * (1 - slip)

    def _manage_position(self, bar: Dict[str, float], t: int, now_s: float) -> Tuple[float, str]:
        """
        Conservative intrabar management using the LIVE engine's own rules:
        adverse extreme first (SL / trailing / breakeven), then favorable
        extreme (TP), then time exit at the close.
        """
        side = self.position_side
        adverse = bar["low"] if side == "LONG" else bar["high"]
        favorable = bar["high"] if side == "LONG" else bar["low"]
        close = bar["close"]

        def attempt(price: float) -> Optional[Tuple[float, str]]:
            action = self.engine.evaluate(
                brain_decision="HOLD",
                current_price=price,
                mark_price=price,
                now=now_s,
                features=None,  # exits never depend on features
            )
            act = action.get("action", "")
            if act in ("STOP_LOSS", "TRAILING_PROFIT", "BREAKEVEN_STOP", "TAKE_PROFIT", "EMERGENCY_EXIT", "TIME_EXIT"):
                return self._exit_fill(bar, act)
            return None

        # 1. Adverse extreme: SL / trailing pullback / breakeven pullback
        hit = attempt(adverse)
        if hit:
            return hit
        # 2. Favorable extreme: take-profit
        hit = attempt(favorable)
        if hit:
            return hit
        # 3. Close: time-based exit
        hit = attempt(close)
        if hit:
            return hit
        return 0.0, ""

    def _exit_fill(self, bar: Dict[str, float], reason: str) -> Tuple[float, str]:
        side = self.position_side
        slip = self.cfg.slippage_frac
        entry = self.entry_price
        if reason in ("STOP_LOSS", "EMERGENCY_EXIT"):
            if side == "LONG":
                level = entry * (1.0 - self.engine.active_sl_pct)
                price = min(level, bar["open"]) if bar["open"] <= level else level
                return price * (1 - slip), reason
            level = entry * (1.0 + self.engine.active_sl_pct)
            price = max(level, bar["open"]) if bar["open"] >= level else level
            return price * (1 + slip), reason
        if reason in ("TRAILING_PROFIT", "BREAKEVEN_STOP"):
            # fill at the current evaluation price with slippage
            if side == "LONG":
                level_ref = bar["low"]
                return level_ref * (1 - slip), reason
            level_ref = bar["high"]
            return level_ref * (1 + slip), reason
        if reason == "TAKE_PROFIT":
            if side == "LONG":
                level = entry * (1.0 + self.engine.active_tp_pct)
                price = max(level, bar["open"]) if bar["open"] >= level else level
                return price * (1 - slip), reason
            level = entry * (1.0 - self.engine.active_tp_pct)
            price = min(level, bar["open"]) if bar["open"] <= level else level
            return price * (1 + slip), reason
        # TIME_EXIT or unknown: exit at close
        close = bar["close"]
        if side == "LONG":
            return close * (1 - slip), reason
        return close * (1 + slip), reason
