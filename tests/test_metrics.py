"""
tests/test_metrics.py
=====================
Verifies the SINGLE authoritative metric layer (stonkfly.metrics):
win rate, profit factor, expectancy, fees, drawdown, edge cases.
"""

import math

import pytest

from stonkfly.metrics import (
    PerformanceCalculator,
    compute_metrics,
    format_metrics,
    max_drawdown,
)


def test_basic_metrics_from_mixed_trades():
    trades = [
        {"net_pnl": 10.0, "fee": 2.0, "duration_seconds": 300, "roe_pct": 5.0, "reason": "TAKE_PROFIT"},
        {"net_pnl": -5.0, "fee": 2.0, "duration_seconds": 200, "roe_pct": -2.5, "reason": "STOP_LOSS"},
        {"net_pnl": 8.0, "fee": 2.0, "duration_seconds": 400, "roe_pct": 4.0, "reason": "TRAILING_PROFIT"},
        {"net_pnl": -6.0, "fee": 2.0, "duration_seconds": 150, "roe_pct": -3.0, "reason": "STOP_LOSS"},
    ]
    m = compute_metrics(trades, initial_equity=1000.0)
    assert m["total_trades"] == 4
    assert m["winning_trades"] == 2
    assert m["losing_trades"] == 2
    assert m["win_rate"] == 50.0
    assert m["gross_profit"] == 18.0
    assert m["gross_loss"] == 11.0
    assert m["net_pnl"] == 7.0
    assert m["total_fees"] == 8.0
    assert abs(m["profit_factor"] - 18.0 / 11.0) < 1e-9
    assert abs(m["expectancy"] - 1.75) < 1e-9
    assert m["avg_win"] == 9.0
    assert m["avg_loss"] == 5.5


def test_legacy_trade_records_without_net_pnl():
    """Old records with realized_pnl + fee must be normalized identically."""
    trades = [
        {"realized_pnl": 12.0, "fee": 2.0, "duration_seconds": 100},
        {"realized_pnl": -4.0, "fee": 2.0, "duration_seconds": 100},
    ]
    m = compute_metrics(trades)
    assert m["total_trades"] == 2
    assert m["net_pnl"] == 4.0  # (12-2) + (-4-2)
    assert m["winning_trades"] == 1


def test_profit_factor_edge_cases():
    # All wins, no losses -> PF reported as None (rendered "inf")
    m = compute_metrics([{"net_pnl": 5.0, "fee": 0.1}, {"net_pnl": 3.0, "fee": 0.1}])
    assert m["profit_factor"] is None
    assert m["profit_factor_str"] == "inf"
    # All losses -> PF 0
    m2 = compute_metrics([{"net_pnl": -5.0, "fee": 0.1}])
    assert m2["profit_factor"] == 0.0
    # Empty -> zeros
    m3 = compute_metrics([])
    assert m3["total_trades"] == 0
    assert m3["win_rate"] == 0.0


def test_zero_pnl_counts_as_loss():
    m = compute_metrics([{"net_pnl": 0.0, "fee": 0.0}])
    assert m["losing_trades"] == 1
    assert m["winning_trades"] == 0


def test_max_drawdown_function():
    assert max_drawdown([100, 120, 90, 130]) == pytest.approx(25.0)
    assert max_drawdown([100, 50, 25]) == pytest.approx(75.0)
    assert max_drawdown([100, 200]) == 0.0
    assert max_drawdown([]) == 0.0


def test_drawdown_from_equity_curve_vs_realized():
    # Mark-to-market curve catches deeper drawdown than realized-only
    trades = [{"net_pnl": 10.0, "fee": 0.0}]
    m = compute_metrics(trades, equity_curve=[100, 130, 60, 110], initial_equity=100)
    assert m["max_drawdown_pct"] == pytest.approx(53.846, abs=0.01)
    # Realized-only fallback
    m2 = compute_metrics(trades, initial_equity=100)
    assert m2["max_drawdown_pct"] == 0.0


def test_stateful_calculator_accumulates():
    calc = PerformanceCalculator()
    calc.add_trade({"net_pnl": 1.0, "fee": 0.0})
    m1 = calc.compute()
    assert m1["total_trades"] == 1
    calc.add_trade({"net_pnl": -2.0, "fee": 0.0})
    m2 = calc.compute()
    assert m2["total_trades"] == 2
    assert m2["net_pnl"] == -1.0


def test_format_metrics_string():
    m = compute_metrics([{"net_pnl": 5.0, "fee": 1.0}], initial_equity=100.0)
    s = format_metrics(m)
    assert "trades=1" in s and "PF=inf" in s


def test_regime_and_reason_breakdowns():
    trades = [
        {"net_pnl": 5.0, "fee": 0.0, "regime": "TREND", "reason": "TAKE_PROFIT"},
        {"net_pnl": -3.0, "fee": 0.0, "regime": "CHOP", "reason": "STOP_LOSS"},
        {"net_pnl": -2.0, "fee": 0.0, "regime": "CHOP", "reason": "STOP_LOSS"},
    ]
    m = compute_metrics(trades)
    assert m["exit_reasons"]["STOP_LOSS"] == 2
    assert m["regime_stats"]["CHOP"]["trades"] == 2
    assert m["regime_stats"]["CHOP"]["net_pnl"] == -5.0
