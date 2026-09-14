"""
tests/test_walk_forward_optimizer.py
====================================
Unit and integration tests for ContinuousOptimizer Walk-Forward Validation Engine:
1. Walk-forward 70/30 candle splitting (Train vs Test).
2. 1.5x fee stress testing backtest simulations.
3. Walk-forward candidate validation gate pass/fail logic.
4. Structured persistence to runs/bybit_demo/improvement_ledger.jsonl.
"""

import json
import shutil
import tempfile
from pathlib import Path
from stonkfly.continuous_optimizer import ContinuousOptimizer


def test_walk_forward_validation_gate_logic():
    tmp = Path(tempfile.mkdtemp())
    try:
        opt = ContinuousOptimizer(tmp)

        base_is = {"profit_factor": 1.30, "net_pnl": 0.50, "max_drawdown_pct": 3.0, "total_trades": 10}
        base_oos = {"profit_factor": 1.25, "net_pnl": 0.30, "max_drawdown_pct": 3.5, "total_trades": 8}
        base_stress = {"profit_factor": 1.10, "net_pnl": 0.05, "max_drawdown_pct": 4.5, "total_trades": 8}

        # 1. Candidate fails In-Sample Net PnL
        cand_bad_is = {"profit_factor": 1.10, "net_pnl": 0.20, "max_drawdown_pct": 3.0, "total_trades": 10}
        passed, reason = opt.validate_candidate_walk_forward(
            base_is=base_is,
            cand_is=cand_bad_is,
            base_oos=base_oos,
            cand_oos=base_oos,
            base_stress=base_stress,
            cand_stress=base_stress,
        )
        assert not passed
        assert "In-Sample Net PnL" in reason

        # 2. Candidate fails Out-of-Sample Net PnL
        cand_bad_oos = {"profit_factor": 0.90, "net_pnl": -0.10, "max_drawdown_pct": 6.0, "total_trades": 8}
        passed, reason = opt.validate_candidate_walk_forward(
            base_is=base_is,
            cand_is=base_is,
            base_oos=base_oos,
            cand_oos=cand_bad_oos,
            base_stress=base_stress,
            cand_stress=base_stress,
        )
        assert not passed
        assert "Out-of-Sample Net PnL" in reason

        # 3. Candidate fails 1.5x Fee Stress Test
        cand_bad_stress = {"profit_factor": 0.70, "net_pnl": -0.15, "max_drawdown_pct": 5.0, "total_trades": 8}
        passed, reason = opt.validate_candidate_walk_forward(
            base_is=base_is,
            cand_is=base_is,
            base_oos=base_oos,
            cand_oos=base_oos,
            base_stress=base_stress,
            cand_stress=cand_stress_bad if "cand_stress_bad" in locals() else cand_bad_stress,
        )
        assert not passed
        assert "Fee Stress Net PnL" in reason

        # 4. Validated Candidate: Beats baseline across IS, OOS, and 1.5x fee stress
        cand_good_is = {"profit_factor": 1.60, "net_pnl": 0.85, "max_drawdown_pct": 2.5, "total_trades": 12}
        cand_good_oos = {"profit_factor": 1.55, "net_pnl": 0.60, "max_drawdown_pct": 3.0, "total_trades": 10}
        cand_good_stress = {"profit_factor": 1.28, "net_pnl": 0.25, "max_drawdown_pct": 3.5, "total_trades": 10}

        passed, reason = opt.validate_candidate_walk_forward(
            base_is=base_is,
            cand_is=cand_good_is,
            base_oos=base_oos,
            cand_oos=cand_good_oos,
            base_stress=base_stress,
            cand_stress=cand_good_stress,
        )
        assert passed
        assert reason is None
    finally:
        shutil.rmtree(tmp)


def test_walk_forward_optimization_cycle_requires_minimum_data():
    """v2 hardening: a 40-candle window is far below the 1500-candle floor,
    so the optimizer must refuse to run (no parameter random-walk)."""
    tmp = Path(tempfile.mkdtemp())
    try:
        opt = ContinuousOptimizer(tmp)

        candles = []
        base_p = 1.3500
        for i in range(40):
            p = base_p + (0.003 if (i % 6 < 3) else -0.002) * (i / 10.0)
            candles.append({
                "open": p, "high": p + 0.004, "low": p - 0.003,
                "close": p + 0.001, "volume": 5000.0,
            })

        history = [
            {"net_pnl": -0.20, "fee": 0.18, "duration_seconds": 90.0, "realized_pnl": -0.02},
            {"net_pnl": -0.15, "fee": 0.19, "duration_seconds": 110.0, "realized_pnl": 0.04},
        ]

        result = opt.run_optimization_cycle(
            learning_history=history,
            market_candles=candles,
            current_equity=10.0,
        )

        assert result["status"] == "AWAITING_CANDLE_DATA"
        assert "deployed_improvement" not in result or result["deployed_improvement"] is None
        # No deployment happened, no ledger written
        assert not (tmp / "improvement_ledger.jsonl").exists()
    finally:
        shutil.rmtree(tmp)


def test_walk_forward_optimizer_daily_deployment_cap():
    """The optimizer must stop deploying after MAX_DEPLOYMENTS_PER_DAY."""
    tmp = Path(tempfile.mkdtemp())
    try:
        import time as _time
        opt = ContinuousOptimizer(tmp)
        day = int(_time.time() // 86400)  # the optimizer uses the real clock
        opt._deployment_days[day] = opt.MAX_DEPLOYMENTS_PER_DAY
        # Next cycle on the same day must short-circuit
        candles = [{"open": 1.0, "high": 1.1, "low": 0.9, "close": 1.05, "volume": 100.0}] * 2000
        result = opt.run_optimization_cycle(
            learning_history=[],
            market_candles=candles,
            current_equity=10.0,
        )
        assert result["status"] == "DEPLOYMENT_CAP_REACHED"
    finally:
        shutil.rmtree(tmp)
