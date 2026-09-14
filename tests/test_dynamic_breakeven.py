"""
tests/test_dynamic_breakeven.py
================================
Unit tests for Dynamic Breakeven Stop and CostEngine hurdle gating in RiskEngine100x:
1. Long position advances +0.28%, then drops below breakeven lock (+0.12%) -> BREAKEVEN_STOP
2. Short position advances +0.28%, then rises above breakeven lock (-0.12%) -> BREAKEVEN_STOP
3. CostEngine vetoes new entry in LOW_VOLATILITY_CHOP regime -> HOLD
4. CostEngine approves entry when volatility and edge clear the hurdle -> ENTER_LONG
"""

import time
from stonkfly.risk_engine_100x import RiskEngine100x


def test_long_dynamic_breakeven_stop():
    engine = RiskEngine100x(
        breakeven_activation_pct=0.0025,  # +0.25% peak gain required
        breakeven_lock_pct=0.0012,        # Stop moved to entry + 0.12%
        cooldown_seconds=0.0,
    )

    # Set up active Long position
    pos_data = [{
        "symbol": "XRPUSDT",
        "side": "Buy",
        "size": 100.0,
        "avg_price": 1.0000,
        "liq_price": 0.9500,
    }]
    engine.update_position_from_bybit(pos_data, mark_price=1.0000)
    assert engine.side == "LONG"
    assert engine.entry_price == 1.0000

    now = time.time()
    # 1. Price advances to 1.0028 (+0.28% gain, triggering BE activation threshold)
    engine.evaluate("HOLD", current_price=1.0028, mark_price=1.0028, now=now)
    assert engine.highest_price >= 1.0028

    # 2. Price retraces to 1.0011 (below entry * 1.0012 = 1.0012)
    action = engine.evaluate("HOLD", current_price=1.0011, mark_price=1.0011, now=now + 1)
    assert action["action"] == "BREAKEVEN_STOP"
    assert action["side"] == "Sell"
    assert action["reduce_only"] is True
    assert "Breakeven stop triggered" in action["reason"]


def test_short_dynamic_breakeven_stop():
    engine = RiskEngine100x(
        breakeven_activation_pct=0.0025,  # +0.25% peak gain required
        breakeven_lock_pct=0.0012,        # Stop moved to entry - 0.12%
        cooldown_seconds=0.0,
    )

    # Set up active Short position
    pos_data = [{
        "symbol": "XRPUSDT",
        "side": "Sell",
        "size": 100.0,
        "avg_price": 1.0000,
        "liq_price": 1.0500,
    }]
    engine.update_position_from_bybit(pos_data, mark_price=1.0000)
    assert engine.side == "SHORT"
    assert engine.entry_price == 1.0000

    now = time.time()
    # 1. Price drops favorably to 0.9972 (+0.28% gain for short)
    engine.evaluate("HOLD", current_price=0.9972, mark_price=0.9972, now=now)
    assert engine.lowest_price <= 0.9972

    # 2. Price bounces to 0.9989 (above entry * (1 - 0.0012) = 0.9988)
    action = engine.evaluate("HOLD", current_price=0.9989, mark_price=0.9989, now=now + 1)
    assert action["action"] == "BREAKEVEN_STOP"
    assert action["side"] == "Buy"
    assert action["reduce_only"] is True
    assert "Breakeven stop triggered" in action["reason"]


def test_cost_hurdle_vetoes_entry_in_chop():
    engine = RiskEngine100x(cooldown_seconds=0.0)
    engine.side = "FLAT"
    engine.base_order_qty = 50.0

    features_chop = {
        "spread_bps": 0.8,
        "volatility_pct": 0.0009,  # low volatility
        "imbalance": 0.02,
        "context_regime": "LOW_VOLATILITY_CHOP",
    }

    # Brain signals BUY in chop -> CostEngine must veto entry
    now = time.time()
    action = engine.evaluate(
        brain_decision="BUY",
        current_price=1.3500,
        mark_price=1.3500,
        now=now,
        features=features_chop,
    )
    assert action["action"] == "HOLD"
    assert "Vetoed by CostEngine" in action["reason"]


def test_cost_hurdle_allows_entry_with_sufficient_edge():
    engine = RiskEngine100x(cooldown_seconds=0.0)
    engine.side = "FLAT"
    engine.base_order_qty = 50.0

    features_good = {
        "spread_bps": 0.6,
        "volatility_pct": 0.0035,  # ample volatility
        "imbalance": 0.35,
        "context_regime": "TRENDING_BULL",
    }

    now = time.time()
    action = engine.evaluate(
        brain_decision="BUY",
        current_price=1.3500,
        mark_price=1.3500,
        now=now,
        features=features_good,
    )
    assert action["action"] == "ENTER_LONG"
    assert action["side"] == "Buy"
    assert action["qty"] == 50.0
