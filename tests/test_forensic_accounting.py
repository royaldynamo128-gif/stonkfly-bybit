"""
tests/test_forensic_accounting.py
==================================
Tests verifying ground-truth financial accounting and bug remediation:
1. Entry price guard prevents negative/zero entry price in fallback calculations.
2. RiskEngine100x supports is_net=True without double-deducting fees.
3. LearningLoop evaluate_completed_trade guards against entry_price <= 0 and calculates ROE safely.
4. LearningLoop analyze_patterns accurately resolves net PnL across legacy and modern records.
"""

import pytest
from stonkfly.risk_engine_100x import RiskEngine100x
from stonkfly.learning_loop import LearningLoop
from pathlib import Path
import tempfile
import shutil


def test_risk_engine_is_net_fee_handling():
    engine = RiskEngine100x(symbol="XRPUSDT")
    assert engine.total_realized_pnl == 0.0
    assert engine.cumulative_fees == 0.0

    # Trade 1: Bybit closedPnl = -1.0691 (already net), fee = 0.3590
    # With is_net=True, net_pnl must be -1.0691, NOT -1.4281!
    engine.record_trade_completion(realized_pnl=-1.0691, duration_seconds=30.0, now=100.0, fee=0.3590, is_net=True)
    assert round(engine.total_realized_pnl, 4) == -1.0691
    assert round(engine.cumulative_fees, 4) == 0.3590

    # Trade 2: Local gross_pnl = +0.5000, fee = 0.1000
    # With is_net=False, net_pnl must be +0.4000
    engine.record_trade_completion(realized_pnl=0.5000, duration_seconds=60.0, now=200.0, fee=0.1000, is_net=False)
    assert round(engine.total_realized_pnl, 4) == round(-1.0691 + 0.4000, 4)
    assert round(engine.cumulative_fees, 4) == round(0.3590 + 0.1000, 4)


def test_learning_loop_zero_entry_price_guard():
    temp_dir = Path(tempfile.mkdtemp())
    try:
        loop = LearningLoop(temp_dir)
        # Pass entry_price = 0.0, should not raise ZeroDivisionError and should not produce -3,000,000% ROE
        reward, stim, record = loop.evaluate_completed_trade(
            entry_price=0.0,
            exit_price=1.3800,
            side="SHORT",
            qty=200.0,
            duration_seconds=30.0,
            realized_pnl=-1.0,
            fee=0.30,
            is_net=True,
        )
        assert record["entry_price"] == 1.3800
        assert record["net_pnl"] == -1.0
        assert abs(record["roe_pct"]) < 200.0, f"Abnormal ROE: {record['roe_pct']}"
        assert -1.0 <= reward <= 1.0
    finally:
        shutil.rmtree(temp_dir)


def test_learning_loop_analyze_patterns_legacy_and_modern():
    temp_dir = Path(tempfile.mkdtemp())
    try:
        loop = LearningLoop(temp_dir)
        # Mock recent trades: some with legacy "realized_pnl" + "fee", some with "net_pnl"
        loop.recent_trades = [
            {"side": "SHORT", "qty": 100.0, "realized_pnl": 0.50, "fee": 0.10, "roe_pct": 10.0, "duration_seconds": 60.0},  # net = +0.40 (win)
            {"side": "LONG", "qty": 100.0, "realized_pnl": -0.20, "fee": 0.10, "roe_pct": -5.0, "duration_seconds": 60.0},  # net = -0.30 (loss)
            {"side": "SHORT", "qty": 100.0, "net_pnl": 0.30, "fee": 0.10, "roe_pct": 8.0, "duration_seconds": 60.0},        # net = +0.30 (win)
        ]
        patterns = loop.analyze_patterns()
        assert patterns["total_evaluated"] == 3
        # 2 wins (+0.40, +0.30) and 1 loss (-0.30)
        assert patterns["win_rate"] == "66.7%"
        assert round(patterns["net_pnl"], 4) == round(0.40 - 0.30 + 0.30, 4)
        assert patterns["profit_factor"] > 1.5
    finally:
        shutil.rmtree(temp_dir)
