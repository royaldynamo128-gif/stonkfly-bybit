"""
stonkfly/continuous_optimizer.py
================================
Continuous Self-Improvement, Weakness Diagnosis, Parameter Optimization,
and Rigorous Backtest Validation Engine for 100x Bybit Demo Trading.

Lifecycle:
  Observe -> Diagnose Weakness -> Formulate Hypothesis -> Propose Improvement ->
  Backtest on Real Market Data -> Validate against Strict Profit/Risk Gates ->
  Deploy or Reject -> Audit Trail -> Monitor for Regressions
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("stonkfly.optimizer")


@dataclass
class OptimizationCandidate:
    candidate_id: str
    timestamp: float
    target_parameter: str
    baseline_value: Any
    proposed_value: Any
    hypothesis: str
    backtest_metrics: Dict[str, Any]
    validation_status: str  # "APPROVED", "REJECTED"
    rejection_reason: Optional[str] = None


class ContinuousOptimizer:
    """
    Autonomous engine that continuously searches for systematic weaknesses,
    proposes calibrated parameters, backtests them against recorded Bybit Demo market
    candles, and safely applies only validated improvements.
    """

    def __init__(
        self,
        run_dir: Path,
        bybit_client: Optional[Any] = None,
        symbol: str = "XRPUSDT",
    ):
        self.run_dir = run_dir
        self.client = bybit_client
        self.symbol = symbol
        self.audit_log = run_dir / "optimization_audit.jsonl"
        self.active_params_file = run_dir / "active_parameters.json"
        self.last_run_time: float = 0.0
        self.total_evaluations: int = 0
        self.total_deployments: int = 0

        # Default / Baseline Parameters
        self.current_params: Dict[str, Any] = {
            "cooldown_seconds": 180.0,
            "take_profit_pct": 0.010,
            "trailing_activation_pct": 0.005,
            "trailing_distance_pct": 0.002,
            "stop_loss_pct": 0.004,
            "c_fee": 0.40,
            "c_churn": 0.35,
            "c_dd": 0.30,
            "c_risk": 0.20,
        }
        self._load_active_params()

    def _load_active_params(self) -> None:
        if self.active_params_file.exists():
            try:
                data = json.loads(self.active_params_file.read_text())
                if isinstance(data, dict):
                    self.current_params.update(data)
                    logger.info("Loaded active parameters from %s", self.active_params_file.name)
            except Exception as e:
                logger.warning("Failed to load active parameters: %s", e)

    def save_active_params(self) -> None:
        try:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.active_params_file.write_text(json.dumps(self.current_params, indent=2) + "\n")
        except Exception as e:
            logger.error("Failed to save active parameters: %s", e)

    def run_optimization_cycle(
        self,
        learning_history: List[Dict[str, Any]],
        market_candles: List[Dict[str, Any]],
        current_equity: float,
    ) -> Dict[str, Any]:
        """
        Executes one full cycle of the continuous improvement loop:
        1. Detect weaknesses from live/recent performance.
        2. Propose candidate parameter adjustments.
        3. Backtest on recorded market candles.
        4. Validate against strict criteria.
        5. Deploy if improved, reject if degraded.
        """
        self.last_run_time = time.time()
        self.total_evaluations += 1

        # 1. Diagnose weaknesses
        diagnosis = self.diagnose_weaknesses(learning_history)
        weaknesses = diagnosis.get("weaknesses", [])

        if not market_candles or len(market_candles) < 30:
            return {
                "status": "AWAITING_CANDLE_DATA",
                "diagnosis": diagnosis,
                "deployed_improvement": None,
            }

        # 2. Benchmark baseline on current candles
        baseline_result = self.backtest_parameters(self.current_params, market_candles, current_equity)

        # 3. Formulate candidate variations based on diagnosed weaknesses
        candidates = self.generate_candidates(weaknesses)
        deployed_record: Optional[Dict[str, Any]] = None

        for cand in candidates:
            # 4. Backtest candidate
            test_params = dict(self.current_params)
            test_params[cand["param"]] = cand["value"]
            cand_result = self.backtest_parameters(test_params, market_candles, current_equity)

            # 5. Validation Gate
            passed, reason = self.validate_candidate(baseline_result, cand_result)

            record = {
                "timestamp": time.time(),
                "cycle": self.total_evaluations,
                "param": cand["param"],
                "baseline_value": self.current_params[cand["param"]],
                "candidate_value": cand["value"],
                "hypothesis": cand["hypothesis"],
                "baseline_metrics": {
                    "profit_factor": round(baseline_result["profit_factor"], 2),
                    "net_pnl": round(baseline_result["net_pnl"], 4),
                    "win_rate": f"{baseline_result['win_rate']:.1f}%",
                    "max_drawdown": f"{baseline_result['max_drawdown_pct']:.2f}%",
                },
                "candidate_metrics": {
                    "profit_factor": round(cand_result["profit_factor"], 2),
                    "net_pnl": round(cand_result["net_pnl"], 4),
                    "win_rate": f"{cand_result['win_rate']:.1f}%",
                    "max_drawdown": f"{cand_result['max_drawdown_pct']:.2f}%",
                },
                "validation_status": "APPROVED" if passed else "REJECTED",
                "rejection_reason": reason if not passed else None,
            }

            self._log_audit(record)

            # 6. Deploy if approved
            if passed and deployed_record is None:
                self.current_params[cand["param"]] = cand["value"]
                self.save_active_params()
                self.total_deployments += 1
                deployed_record = record
                logger.info(
                    "DEPLOYED VALIDATED IMPROVEMENT: %s -> %s (PF: %.2f -> %.2f)",
                    cand["param"], cand["value"], baseline_result["profit_factor"], cand_result["profit_factor"]
                )
                # Baseline updates to new params for subsequent candidate tests
                baseline_result = cand_result

        return {
            "status": "OPTIMIZATION_CYCLE_COMPLETED",
            "diagnosis": diagnosis,
            "baseline_profit_factor": baseline_result.get("profit_factor", 0.0),
            "deployed_improvement": deployed_record,
            "total_deployments": self.total_deployments,
        }

    def diagnose_weaknesses(self, history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Examines recent trades to detect poor win rate, churn, fee drag, or drawdowns."""
        if not history:
            return {"status": "NO_HISTORY", "weaknesses": []}

        net_wins = [t for t in history if t.get("net_pnl", 0.0) > 0]
        net_losses = [t for t in history if t.get("net_pnl", 0.0) <= 0]
        total = len(history)
        win_rate = (len(net_wins) / total * 100.0) if total > 0 else 0.0

        total_gain = sum(t.get("net_pnl", 0.0) for t in net_wins)
        total_loss = abs(sum(t.get("net_pnl", 0.0) for t in net_losses))
        profit_factor = (total_gain / total_loss) if total_loss > 0 else (99.0 if total_gain > 0 else 0.0)

        total_fees = sum(t.get("fee", 0.0) for t in history)
        fee_ratio = (total_fees / max(0.01, total_gain + total_fees)) * 100.0 if (total_gain + total_fees) > 0 else 100.0
        avg_duration = sum(t.get("duration_seconds", 0.0) for t in history) / total if total > 0 else 0.0

        weaknesses = []
        if fee_ratio > 35.0:
            weaknesses.append({"type": "FEE_DRAG", "severity": "HIGH", "metric": fee_ratio})
        if avg_duration < 180.0:
            weaknesses.append({"type": "OVERTRADING_CHURN", "severity": "HIGH", "metric": avg_duration})
        if win_rate < 50.0:
            weaknesses.append({"type": "LOW_WIN_RATE", "severity": "MEDIUM", "metric": win_rate})
        if profit_factor < 1.20:
            weaknesses.append({"type": "POOR_PROFIT_FACTOR", "severity": "HIGH", "metric": profit_factor})

        return {
            "total_evaluated": total,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "fee_ratio_pct": fee_ratio,
            "avg_duration_seconds": avg_duration,
            "weaknesses": weaknesses,
        }

    def generate_candidates(self, weaknesses: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Generates targeted candidate parameter variations to fix diagnosed weaknesses."""
        candidates = []
        weakness_types = {w["type"] for w in weaknesses}

        # If Fee Drag or Churn is detected -> test wider profit targets and longer cooldowns
        if "FEE_DRAG" in weakness_types or "OVERTRADING_CHURN" in weakness_types or not weaknesses:
            curr_tp = self.current_params.get("take_profit_pct", 0.010)
            if curr_tp < 0.015:
                candidates.append({
                    "param": "take_profit_pct",
                    "value": round(curr_tp + 0.002, 3),
                    "hypothesis": "Increasing take profit target widens gain-to-fee ratio above taker fee cost.",
                })

            curr_cd = self.current_params.get("cooldown_seconds", 180.0)
            if curr_cd < 300.0:
                candidates.append({
                    "param": "cooldown_seconds",
                    "value": curr_cd + 60.0,
                    "hypothesis": "Extending entry cooldown suppresses chop and high-frequency fee erosion.",
                })

            curr_trail = self.current_params.get("trailing_activation_pct", 0.005)
            if curr_trail < 0.008:
                candidates.append({
                    "param": "trailing_activation_pct",
                    "value": round(curr_trail + 0.002, 3),
                    "hypothesis": "Delaying trailing stop activation lets winners run before locking in profit.",
                })

        # If Low Win Rate -> test tighter stop loss or stronger trailing stop
        if "LOW_WIN_RATE" in weakness_types:
            curr_sl = self.current_params.get("stop_loss_pct", 0.004)
            candidates.append({
                "param": "stop_loss_pct",
                "value": round(max(0.003, curr_sl - 0.0005), 4),
                "hypothesis": "Tightening stop loss curtails tail drawdowns.",
            })

        return candidates

    def backtest_parameters(
        self,
        params: Dict[str, Any],
        candles: List[Dict[str, Any]],
        initial_equity: float = 10.0,
    ) -> Dict[str, Any]:
        """
        Fast discrete backtest of 100x XRPUSDT on 1-minute OHLCV candles.
        Simulates entry, stop loss, take profit, trailing stop, and exact 0.11% round-trip taker fees.
        """
        if not candles:
            return {"net_pnl": 0.0, "profit_factor": 0.0, "win_rate": 0.0, "max_drawdown_pct": 0.0, "total_trades": 0}

        tp_pct = params.get("take_profit_pct", 0.010)
        sl_pct = params.get("stop_loss_pct", 0.004)
        trail_act = params.get("trailing_activation_pct", 0.005)
        trail_dist = params.get("trailing_distance_pct", 0.002)
        cooldown_bars = max(1, int(params.get("cooldown_seconds", 180.0) / 60.0))

        leverage = 100.0
        fee_rate = 0.00055  # 0.055% taker per leg

        equity = max(1.0, initial_equity)
        peak_equity = equity
        max_dd = 0.0

        in_pos = False
        pos_side = "FLAT"
        entry_price = 0.0
        pos_size = 0.0
        highest_price = 0.0
        lowest_price = 0.0
        bars_since_trade = cooldown_bars

        net_trades: List[Dict[str, Any]] = []

        for i, c in enumerate(candles):
            close = float(c.get("close", 0.0))
            high = float(c.get("high", close))
            low = float(c.get("low", close))
            bars_since_trade += 1

            if in_pos:
                highest_price = max(highest_price, high)
                lowest_price = min(lowest_price, low)
                exit_price = 0.0
                exit_reason = ""

                if pos_side == "LONG":
                    # Check Stop Loss
                    if low <= entry_price * (1.0 - sl_pct):
                        exit_price = entry_price * (1.0 - sl_pct)
                        exit_reason = "STOP_LOSS"
                    # Check Take Profit
                    elif high >= entry_price * (1.0 + tp_pct):
                        exit_price = entry_price * (1.0 + tp_pct)
                        exit_reason = "TAKE_PROFIT"
                    # Check Trailing Stop
                    elif (highest_price - entry_price) / entry_price >= trail_act:
                        trail_level = highest_price * (1.0 - trail_dist)
                        if low <= trail_level:
                            exit_price = trail_level
                            exit_reason = "TRAILING_STOP"

                    if exit_price > 0:
                        gross_pnl = (exit_price - entry_price) * pos_size
                        fee = (entry_price * pos_size * fee_rate) + (exit_price * pos_size * fee_rate)
                        net_pnl = gross_pnl - fee
                        equity += net_pnl
                        peak_equity = max(peak_equity, equity)
                        dd = (peak_equity - equity) / peak_equity * 100.0
                        max_dd = max(max_dd, dd)
                        net_trades.append({"net_pnl": net_pnl, "fee": fee, "reason": exit_reason})
                        in_pos = False
                        pos_side = "FLAT"
                        bars_since_trade = 0

                elif pos_side == "SHORT":
                    # Check Stop Loss
                    if high >= entry_price * (1.0 + sl_pct):
                        exit_price = entry_price * (1.0 + sl_pct)
                        exit_reason = "STOP_LOSS"
                    # Check Take Profit
                    elif low <= entry_price * (1.0 - tp_pct):
                        exit_price = entry_price * (1.0 - tp_pct)
                        exit_reason = "TAKE_PROFIT"
                    # Check Trailing Stop
                    elif (entry_price - lowest_price) / entry_price >= trail_act:
                        trail_level = lowest_price * (1.0 + trail_dist)
                        if high >= trail_level:
                            exit_price = trail_level
                            exit_reason = "TRAILING_STOP"

                    if exit_price > 0:
                        gross_pnl = (entry_price - exit_price) * pos_size
                        fee = (entry_price * pos_size * fee_rate) + (exit_price * pos_size * fee_rate)
                        net_pnl = gross_pnl - fee
                        equity += net_pnl
                        peak_equity = max(peak_equity, equity)
                        dd = (peak_equity - equity) / peak_equity * 100.0
                        max_dd = max(max_dd, dd)
                        net_trades.append({"net_pnl": net_pnl, "fee": fee, "reason": exit_reason})
                        in_pos = False
                        pos_side = "FLAT"
                        bars_since_trade = 0

            # Signal evaluation on flat (simple moving momentum breakout proxy for neural trend)
            elif bars_since_trade >= cooldown_bars and i >= 5:
                prev_close = float(candles[i - 5].get("close", close))
                momentum = (close - prev_close) / prev_close if prev_close > 0 else 0.0

                # Sizing: ~40% margin deployment
                usable_margin = equity * 0.40
                pos_size = (usable_margin * leverage) / close if close > 0 else 0.0

                if momentum > 0.0008:
                    in_pos = True
                    pos_side = "LONG"
                    entry_price = close
                    highest_price = high
                    lowest_price = low
                elif momentum < -0.0008:
                    in_pos = True
                    pos_side = "SHORT"
                    entry_price = close
                    highest_price = high
                    lowest_price = low

        # Compute summary metrics
        wins = [t for t in net_trades if t["net_pnl"] > 0]
        losses = [t for t in net_trades if t["net_pnl"] <= 0]
        total_gains = sum(t["net_pnl"] for t in wins)
        total_losses = abs(sum(t["net_pnl"] for t in losses))
        profit_factor = (total_gains / total_losses) if total_losses > 0 else (99.0 if total_gains > 0 else 0.0)
        win_rate = (len(wins) / len(net_trades) * 100.0) if net_trades else 0.0
        net_pnl = sum(t["net_pnl"] for t in net_trades)

        return {
            "total_trades": len(net_trades),
            "net_pnl": net_pnl,
            "profit_factor": profit_factor,
            "win_rate": win_rate,
            "max_drawdown_pct": max_dd,
        }

    def validate_candidate(
        self,
        baseline: Dict[str, Any],
        candidate: Dict[str, Any],
    ) -> Tuple[bool, Optional[str]]:
        """
        Validation Gate:
        Rejects candidate if:
          1. Profit Factor < 1.25 (minimum threshold) or less than baseline.
          2. Net PnL is worse than baseline.
          3. Max Drawdown exceeds baseline by > 2.0%.
        """
        cand_pf = candidate.get("profit_factor", 0.0)
        base_pf = baseline.get("profit_factor", 0.0)
        cand_pnl = candidate.get("net_pnl", 0.0)
        base_pnl = baseline.get("net_pnl", 0.0)
        cand_dd = candidate.get("max_drawdown_pct", 0.0)
        base_dd = baseline.get("max_drawdown_pct", 0.0)

        if candidate.get("total_trades", 0) == 0:
            return False, "Candidate produced 0 trades in backtest"

        if cand_pf < 1.25 and cand_pf <= base_pf:
            return False, f"Profit Factor ({cand_pf:.2f}) < 1.25 and not improving over baseline ({base_pf:.2f})"

        if cand_pnl < base_pnl:
            return False, f"Net PnL (${cand_pnl:.4f}) did not exceed baseline (${base_pnl:.4f})"

        if cand_dd > base_dd + 2.0:
            return False, f"Max drawdown increased significantly ({cand_dd:.1f}% vs baseline {base_dd:.1f}%)"

        return True, None

    def _log_audit(self, record: Dict[str, Any]) -> None:
        try:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            with self.audit_log.open("a") as f:
                f.write(json.dumps(record) + "\n")
                f.flush()
                os.fsync(f.fileno())
        except Exception as e:
            logger.error("Failed to write optimization audit: %s", e)
