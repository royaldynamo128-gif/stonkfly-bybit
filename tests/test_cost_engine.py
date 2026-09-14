"""
tests/test_cost_engine.py
==========================
Unit tests for Stonkfly TransactionCostEngine:
1. Exact fee calculation for 100x Bybit linear contracts.
2. Spread cost in basis points and half-spread crossing cost.
3. Volatility floor evaluation and hurdle ratio gate.
4. Chop regime rejection.
"""

import pytest
from stonkfly.cost_engine import CostEngine, CostHurdleResult


def test_cost_engine_friction_calculation():
    engine = CostEngine(taker_fee_pct=0.00055, default_slippage_bps=2.0)
    # Round-trip fee: 0.055% * 2 = 0.110% = 0.00110
    assert abs(engine.round_trip_fee_pct - 0.00110) < 1e-6

    # Spread: 1.0 bps -> half spread = 0.5 bps = 0.00005
    # Slippage: 2.0 bps = 0.00020
    # Total friction = 0.00110 + 0.00005 + 0.00020 = 0.00135 (0.135%)
    friction = engine.calculate_total_friction_pct(spread_bps=1.0)
    assert abs(friction - 0.00135) < 1e-6


def test_cost_engine_vetoes_wide_spread():
    engine = CostEngine()
    # Spread > 5.0 bps must be vetoed
    res = engine.evaluate_entry_hurdle(
        price=1.3500,
        spread_bps=6.5,
        volatility_pct=0.0030,
        imbalance=0.20,
        regime="NEUTRAL",
    )
    assert not res.passed
    assert "Spread too wide" in res.reason


def test_cost_engine_vetoes_low_volatility():
    engine = CostEngine(min_volatility_pct=0.0018)
    # Volatility 0.08% is below the 0.18% floor
    res = engine.evaluate_entry_hurdle(
        price=1.3500,
        spread_bps=0.8,
        volatility_pct=0.0008,
        imbalance=0.15,
        regime="NEUTRAL",
    )
    assert not res.passed
    assert "below cost hurdle" in res.reason


def test_cost_engine_vetoes_low_volatility_chop_regime():
    engine = CostEngine()
    # LOW_VOLATILITY_CHOP must be vetoed immediately
    res = engine.evaluate_entry_hurdle(
        price=1.3500,
        spread_bps=0.7,
        volatility_pct=0.0020,
        imbalance=0.05,
        regime="LOW_VOLATILITY_CHOP",
    )
    assert not res.passed
    assert "Low-volatility chop regime" in res.reason


def test_cost_engine_approves_favorable_microstructure():
    engine = CostEngine(min_reward_to_cost_ratio=2.5)
    # Good volatility (0.35%), tight spread (0.7 bps), strong imbalance (+0.40)
    res = engine.evaluate_entry_hurdle(
        price=1.3500,
        spread_bps=0.7,
        volatility_pct=0.0035,
        imbalance=0.40,
        regime="STRONG_BULL_FLOW",
    )
    assert res.passed
    assert res.reward_to_cost_ratio >= 2.5
    assert "cleared" in res.reason.lower()
