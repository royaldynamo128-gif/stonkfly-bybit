"""
tests/test_dynamic_breakeven.py (v2)
=====================================
Unit tests for the R-based dynamic breakeven stop, trailing stop, cost-hurdle
gating, and trend-profile stop handling in the upgraded RiskEngine100x.
"""

import time

import numpy as np
import pytest

from stonkfly.risk_engine_100x import RiskEngine100x


def _features(**over):
    """Feature dict in the v2 schema (trend profile needs trend_stop_frac)."""
    base = {
        "price": 1.0, "bid": 1.0, "ask": 1.0001, "spread": 0.0001, "spread_bps": 1.0,
        "imbalance": 0.2, "book_depth": 5000.0,
        "volatility": 0.06, "volatility_pct": 0.0006,
        "atr": 0.001, "atr_pct": 0.001, "atr_slow": 0.003, "atr_slow_pct": 0.003,
        "rsi": 55.0, "ema_slope": 0.0004, "adx": 30.0,
        "momentum_5m": 0.08, "momentum_30m": 0.2, "momentum_60m": 0.3,
        "momentum_240m": 0.5, "momentum_360m": 0.6,
        "trend_5m": 0.5, "trend_15m": 0.6,
        "volume_z": 1.0, "body_ratio": 0.6, "range_position": 0.8,
        "context_bias": 0.0, "context_regime": "NEUTRAL_CONSOLIDATION",
        "market_state": "TREND_UP",
        "prior_hi20": 1.05, "prior_lo20": 0.95,
        "breakout_up": False, "breakout_dn": False,
        "trend_stop_frac": 0.0,
    }
    base.update(over)
    return base


def _long_position(engine, entry=1.0, size=100.0, liq=0.95):
    engine.update_position_from_bybit(
        [{"symbol": "XRPUSDT", "side": "Buy", "size": size, "avg_price": entry, "liq_price": liq}],
        mark_price=entry,
    )
    assert engine.side == "LONG"
    assert engine.entry_price == entry


def test_long_dynamic_breakeven_stop():
    engine = RiskEngine100x(symbol="XRPUSDT", profile="scalp", cooldown_seconds=0.0)
    # Force a known geometry: SL = 0.4% => R = 0.004
    engine.min_stop_loss_pct = 0.004
    engine.max_stop_loss_pct = 0.004
    _long_position(engine, entry=1.0)

    now = time.time()
    # BE activation at +0.7R = +0.28%; pump slightly past the boundary
    engine.evaluate("HOLD", current_price=1.0030, mark_price=1.0030, now=now)
    assert engine.highest_price >= 1.0028

    # Retrace to 1.0005 (below entry*(1+0.0006)=1.0006) -> BREAKEVEN_STOP
    action = engine.evaluate("HOLD", current_price=1.0005, mark_price=1.0005, now=now + 1)
    assert action["action"] == "BREAKEVEN_STOP"
    assert action["side"] == "Sell"
    assert action["reduce_only"] is True
    assert "Breakeven" in action["reason"]


def test_short_dynamic_breakeven_stop():
    engine = RiskEngine100x(symbol="XRPUSDT", profile="scalp", cooldown_seconds=0.0)
    engine.min_stop_loss_pct = 0.004
    engine.max_stop_loss_pct = 0.004
    engine.update_position_from_bybit(
        [{"symbol": "XRPUSDT", "side": "Sell", "size": 100.0, "avg_price": 1.0, "liq_price": 1.05}],
        mark_price=1.0,
    )
    assert engine.side == "SHORT"

    now = time.time()
    engine.evaluate("HOLD", current_price=0.9970, mark_price=0.9970, now=now)
    action = engine.evaluate("HOLD", current_price=0.9995, mark_price=0.9995, now=now + 1)
    assert action["action"] == "BREAKEVEN_STOP"
    assert action["side"] == "Buy"
    assert action["reduce_only"] is True


def test_trailing_stop_locks_profit():
    engine = RiskEngine100x(symbol="XRPUSDT", profile="scalp", cooldown_seconds=0.0)
    engine.min_stop_loss_pct = 0.004
    engine.max_stop_loss_pct = 0.004
    _long_position(engine, entry=1.0)

    now = time.time()
    # Peak +1.5R = +0.6%; trail distance 0.8R = 0.32% -> trail at ~1.0028
    engine.evaluate("HOLD", current_price=1.006, mark_price=1.006, now=now)
    action = engine.evaluate("HOLD", current_price=1.0020, mark_price=1.0020, now=now + 1)
    assert action["action"] == "TRAILING_PROFIT"
    assert action["side"] == "Sell"


def test_cost_hurdle_vetoes_entry_in_chop():
    engine = RiskEngine100x(symbol="XRPUSDT", profile="scalp", cooldown_seconds=0.0)
    feats = _features(market_state="LOW_VOLATILITY_CHOP", context_regime="LOW_VOLATILITY_CHOP")
    action = engine.evaluate("BUY", 1.0, 1.0, now=time.time(), features=feats)
    assert action["action"] == "HOLD"
    assert "CostEngine" in action["reason"] or "chop" in action["reason"].lower()


def test_cost_hurdle_allows_entry_with_sufficient_edge():
    engine = RiskEngine100x(symbol="XRPUSDT", profile="scalp", cooldown_seconds=0.0)
    engine.base_order_qty = 10.0
    # TP = 2.4 x 0.3% (slow ATR) = 0.72% >> friction ~0.14% -> clears ratio 3x
    feats = _features()
    action = engine.evaluate("BUY", 1.0, 1.0, now=time.time(), features=feats)
    assert action["action"] == "ENTER_LONG"
    assert action["qty"] == 10.0


def test_missing_features_never_bypass_cost_hurdle():
    """Regression: features=None used to silently skip the cost hurdle."""
    engine = RiskEngine100x(symbol="XRPUSDT", profile="scalp", cooldown_seconds=0.0)
    action = engine.evaluate("BUY", 1.0, 1.0, now=time.time(), features=None)
    assert action["action"] == "HOLD"
    assert "features" in action["reason"].lower()


def test_trend_profile_uses_daily_stop_distance():
    engine = RiskEngine100x(symbol="XRPUSDT", profile="trend", cooldown_seconds=0.0)
    engine.base_order_qty = 5.0
    feats = _features(trend_stop_frac=0.08)  # 8% daily-scale stop
    action = engine.evaluate("BUY", 100.0, 100.0, now=time.time(), features=feats)
    assert action["action"] == "ENTER_LONG"
    assert action["take_profit"] is None  # trend profile: SL only, bot-managed exits
    assert abs(action["stop_loss"] - 100.0 * 0.92) < 1e-6


def test_trend_profile_low_leverage_and_risk_caps():
    engine = RiskEngine100x(symbol="XRPUSDT", profile="trend", target_leverage=100.0)
    assert engine.target_leverage <= 5.0
    assert engine.risk_per_trade <= 0.015
    assert engine.max_hold_seconds >= 14 * 86400


def test_daily_loss_limit_halts_entries():
    engine = RiskEngine100x(symbol="XRPUSDT", profile="scalp", cooldown_seconds=0.0)
    engine.roll_daily_epoch(1_000_000.0, 1000.0)  # day anchor = 1000
    engine.record_trade_completion(realized_pnl=-30.0, duration_seconds=100, now=1_000_100.0, fee=0.0)
    engine.record_trade_completion(realized_pnl=-31.0, duration_seconds=100, now=1_000_200.0, fee=0.0)
    # The kill switch is evaluated on the daily epoch roll (each tick in live)
    engine.roll_daily_epoch(1_000_300.0, 939.0)
    assert engine.trading_halted_today is True
    action = engine.evaluate("BUY", 1.0, 1.0, now=1_000_300.0, features=_features())
    assert action["action"] == "HOLD"
    assert "Daily loss limit" in action["reason"]


def test_loss_streak_cooldown():
    engine = RiskEngine100x(symbol="XRPUSDT", profile="scalp", cooldown_seconds=0.0, loss_streak_threshold=3, loss_streak_cooldown_seconds=900.0)
    now = 2_000_000.0
    for i in range(3):
        engine.record_trade_completion(realized_pnl=-1.0, duration_seconds=60, now=now + i, fee=0.0)
    assert engine.consecutive_losses == 3
    assert engine.cooldown_until > now
    action = engine.evaluate("BUY", 1.0, 1.0, now=now + 10, features=_features())
    assert action["action"] == "HOLD"
    assert "cooldown" in action["reason"].lower()
