"""
stonkfly/continuous_optimizer.py
================================
Continuous Self-Improvement, Weakness Diagnosis, Parameter Optimization,
and Rigorous Walk-Forward Backtest Validation Engine for 100x Bybit Demo Trading.

Lifecycle:
  Observe -> Diagnose Weakness -> Formulate Hypothesis -> Propose Improvement ->
  Walk-Forward Validation (70% Train / 30% Test) -> 1.5x Fee Stress Testing ->
  Validate against Strict Net Profit & Risk Gates -> Deploy or Reject ->
  Dual-Ledger Audit Trail -> Hot-Reload into 100x Risk Engine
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
    cycle: int
    target_parameter: str
    baseline_value: Any
    proposed_value: Any
    hypothesis: str
    in_sample_metrics: Dict[str, Any]
    out_of_sample_metrics: Dict[str, Any]
    stress_metrics_1_5x: Dict[str, Any]
    validation_status: str  # "APPROVED", "REJECTED"
    rejection_reason: Optional[str] = None
    deployed: bool = False


class ContinuousOptimizer:
    """
    Autonomous quantitative engine that continuously searches for systematic weaknesses,
    proposes calibrated parameters, validates them using 70/30 walk-forward backtests and
    1.5x fee stress tests on recorded market candles, and safely applies only validated improvements.
    """

    # Hardening constants: the v1 optimizer deployed parameters validated on
    # as few as zero in-sample trades from a 60-candle window every 60s —
    # a parameter random-walk. These floors make deployment conservative.
    MIN_TRADES_FOR_DEPLOYMENT = 30
    MIN_CANDLES_FOR_CYCLE = 1500      # ~25 hours of 1m candles
    MAX_DEPLOYMENTS_PER_DAY = 3
    MIN_CYCLE_INTERVAL_SECONDS = 3600.0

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
        self.improvement_ledger = run_dir / "improvement_ledger.jsonl"
        self.active_params_file = run_dir / "active_parameters.json"
        self.last_run_time: float = 0.0
        self.total_evaluations: int = 0
        self.total_deployments: int = 0
        self._deployment_days: dict = {}
        self._load_active_params()

        # Baseline Quantitative Parameters for 100x Linear Contracts
        self.current_params: Dict[str, Any] = {
            "cooldown_seconds": 180.0,
            "take_profit_pct": 0.010,
            "trailing_activation_pct": 0.005,
            "trailing_distance_pct": 0.002,
            "breakeven_activation_pct": 0.0025,
            "breakeven_lock_pct": 0.0012,
            "min_reward_to_cost_ratio": 2.5,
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
        1. Diagnose weaknesses from live/recent performance.
        2. Split market candles into 70% In-Sample and 30% Out-of-Sample.
        3. Propose candidate parameter adjustments.
        4. Run walk-forward backtest and 1.5x fee stress test.
        5. Validate against strict net profitability and drawdown criteria.
        6. Record in improvement ledger and deploy if approved.

        HONEST SCOPE NOTE: the fast backtest below is a momentum-proxy engine,
        NOT the fly brain or the trend engine. It can only tune the generic
        risk parameters (TP/SL distances, cooldowns, cost hurdles); it cannot
        and must not be read as validating the strategy itself.
        """
        self.last_run_time = time.time()
        self.total_evaluations += 1

        # 1. Diagnose weaknesses
        diagnosis = self.diagnose_weaknesses(learning_history)
        weaknesses = diagnosis.get("weaknesses", [])

        if not market_candles or len(market_candles) < self.MIN_CANDLES_FOR_CYCLE:
            return {
                "status": "AWAITING_CANDLE_DATA",
                "diagnosis": diagnosis,
                "deployed_improvement": None,
                "note": f"Need >= {self.MIN_CANDLES_FOR_CYCLE} candles (have {len(market_candles or [])})",
            }

        # Daily deployment cap
        day = int(time.time() // 86400)
        if self._deployment_days.get(day, 0) >= self.MAX_DEPLOYMENTS_PER_DAY:
            return {
                "status": "DEPLOYMENT_CAP_REACHED",
                "diagnosis": diagnosis,
                "deployed_improvement": None,
            }

        def _enough_trades(m: Dict[str, Any]) -> bool:
            return m.get("total_trades", 0) >= self.MIN_TRADES_FOR_DEPLOYMENT


        # 2. Walk-Forward Partition: 70% In-Sample (Train), 30% Out-of-Sample (Test)
        split_idx = int(len(market_candles) * 0.70)
        train_candles = market_candles[:split_idx]
        test_candles = market_candles[split_idx:]

        # 3. Benchmark baseline across both windows
        base_is = self.backtest_parameters(self.current_params, train_candles, current_equity, fee_mult=1.0)
        base_oos = self.backtest_parameters(self.current_params, test_candles, current_equity, fee_mult=1.0)
        base_stress = self.backtest_parameters(self.current_params, test_candles, current_equity, fee_mult=1.5)

        # 3b. Minimum trade counts on the benchmark slices
        if not _enough_trades(base_is) and not _enough_trades(base_oos):
            return {
                "status": "INSUFFICIENT_TRADE_SAMPLE",
                "diagnosis": diagnosis,
                "deployed_improvement": None,
                "note": f"Baseline produced < {self.MIN_TRADES_FOR_DEPLOYMENT} trades; refusing to optimize on noise",
            }

        # 4. Formulate candidate variations based on diagnosed weaknesses
        candidates = self.generate_candidates(weaknesses)
        deployed_record: Optional[Dict[str, Any]] = None

        for cand in candidates:
            cand_param = cand["param"]
            cand_val = cand["value"]
            test_params = dict(self.current_params)
            test_params[cand_param] = cand_val

            # Backtest on In-Sample
            cand_is = self.backtest_parameters(test_params, train_candles, current_equity, fee_mult=1.0)
            # Backtest on Out-of-Sample
            cand_oos = self.backtest_parameters(test_params, test_candles, current_equity, fee_mult=1.0)
            # 1.5x Fee Stress Test on Out-of-Sample
            cand_stress = self.backtest_parameters(test_params, test_candles, current_equity, fee_mult=1.5)

            if not _enough_trades(cand_is) or not _enough_trades(cand_oos):
                continue  # candidate trades too few to mean anything

            # 5. Strict Walk-Forward Validation Gate
            passed, reason = self.validate_candidate_walk_forward(
                base_is=base_is,
                cand_is=cand_is,
                base_oos=base_oos,
                cand_oos=cand_oos,
                base_stress=base_stress,
                cand_stress=cand_stress,
            )

            cand_id = hashlib.sha256(
                f"{time.time()}:{cand_param}:{cand_val}:{self.total_evaluations}".encode()
            ).hexdigest()[:12]

            record = {
                "candidate_id": cand_id,
                "timestamp": time.time(),
                "timestamp_iso": time.strftime("%Y-%m-%d %H:%M:%S IST", time.localtime()),
                "cycle": self.total_evaluations,
                "target_parameter": cand_param,
                "baseline_value": self.current_params.get(cand_param),
                "proposed_value": cand_val,
                "hypothesis": cand["hypothesis"],
                "in_sample_metrics": {
                    "profit_factor": round(cand_is["profit_factor"], 2),
                    "net_pnl": round(cand_is["net_pnl"], 4),
                    "win_rate": f"{cand_is['win_rate']:.1f}%",
                    "max_drawdown": f"{cand_is['max_drawdown_pct']:.2f}%",
                    "total_trades": cand_is["total_trades"],
                },
                "out_of_sample_metrics": {
                    "profit_factor": round(cand_oos["profit_factor"], 2),
                    "net_pnl": round(cand_oos["net_pnl"], 4),
                    "win_rate": f"{cand_oos['win_rate']:.1f}%",
                    "max_drawdown": f"{cand_oos['max_drawdown_pct']:.2f}%",
                    "total_trades": cand_oos["total_trades"],
                },
                "stress_metrics_1_5x": {
                    "fee_multiplier": 1.5,
                    "profit_factor": round(cand_stress["profit_factor"], 2),
                    "net_pnl": round(cand_stress["net_pnl"], 4),
                    "win_rate": f"{cand_stress['win_rate']:.1f}%",
                },
                "validation_status": "APPROVED" if passed else "REJECTED",
                "rejection_reason": reason if not passed else None,
                "deployed": False,
            }

            # 6. Deploy if approved (limit 1 deployment per cycle)
            if passed and deployed_record is None:
                self.current_params[cand_param] = cand_val
                self.save_active_params()
                self.total_deployments += 1
                self._deployment_days[day] = self._deployment_days.get(day, 0) + 1
                record["deployed"] = True
                deployed_record = record
                logger.info(
                    "DEPLOYED WALK-FORWARD VALIDATED IMPROVEMENT: %s -> %s (OOS Net PnL: $%.4f, OOS PF: %.2f)",
                    cand_param, cand_val, cand_oos["net_pnl"], cand_oos["profit_factor"]
                )
                # Baseline updates to new params for subsequent candidate evaluations
                base_is = cand_is
                base_oos = cand_oos
                base_stress = cand_stress

            self._log_improvement(record)

        return {
            "status": "OPTIMIZATION_CYCLE_COMPLETED",
            "diagnosis": diagnosis,
            "baseline_oos_net_pnl": round(base_oos.get("net_pnl", 0.0), 4),
            "baseline_oos_profit_factor": round(base_oos.get("profit_factor", 0.0), 2),
            "deployed_improvement": deployed_record,
            "total_deployments": self.total_deployments,
        }

    def diagnose_weaknesses(self, history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Examines recent trades to detect fee drag, chop overtrading, low win rate, or poor PF."""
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

        # 1. Address Fee Drag & Churn: Increase targets, extend cooldowns, raise cost hurdle
        if "FEE_DRAG" in weakness_types or "OVERTRADING_CHURN" in weakness_types or not weaknesses:
            curr_tp = self.current_params.get("take_profit_pct", 0.010)
            if curr_tp < 0.016:
                candidates.append({
                    "param": "take_profit_pct",
                    "value": round(curr_tp + 0.002, 3),
                    "hypothesis": "Widening take profit target increases gross gain above 0.11% taker fee friction.",
                })

            curr_cd = self.current_params.get("cooldown_seconds", 180.0)
            if curr_cd < 360.0:
                candidates.append({
                    "param": "cooldown_seconds",
                    "value": curr_cd + 60.0,
                    "hypothesis": "Extending entry cooldown suppresses chop and high-frequency fee erosion.",
                })

            curr_ratio = self.current_params.get("min_reward_to_cost_ratio", 2.5)
            if curr_ratio < 3.5:
                candidates.append({
                    "param": "min_reward_to_cost_ratio",
                    "value": round(curr_ratio + 0.5, 1),
                    "hypothesis": "Raising cost hurdle demands higher expected edge before committing capital.",
                })

            curr_be_lock = self.current_params.get("breakeven_lock_pct", 0.0012)
            if curr_be_lock < 0.0018:
                candidates.append({
                    "param": "breakeven_lock_pct",
                    "value": round(curr_be_lock + 0.0003, 4),
                    "hypothesis": "Advancing breakeven lock price preserves greater net margin after fees.",
                })

        # 2. Address Low Win Rate: Tighten stop loss, activate dynamic breakeven earlier
        if "LOW_WIN_RATE" in weakness_types:
            curr_be_act = self.current_params.get("breakeven_activation_pct", 0.0025)
            if curr_be_act > 0.0018:
                candidates.append({
                    "param": "breakeven_activation_pct",
                    "value": round(curr_be_act - 0.0004, 4),
                    "hypothesis": "Earlier breakeven activation converts retracing winners into protected fee exits.",
                })

            curr_sl = self.current_params.get("stop_loss_pct", 0.004)
            if curr_sl > 0.003:
                candidates.append({
                    "param": "stop_loss_pct",
                    "value": round(curr_sl - 0.0005, 4),
                    "hypothesis": "Tightening stop loss curtails tail drawdowns.",
                })

        return candidates

    def backtest_parameters(
        self,
        params: Dict[str, Any],
        candles: List[Dict[str, Any]],
        initial_equity: float = 10.0,
        fee_mult: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Fast discrete backtest of 100x XRPUSDT on 1-minute OHLCV candles.
        Simulates:
          - Stop Loss
          - Dynamic Breakeven Stop (locks in fee coverage)
          - Trailing Take-Profit
          - Hard Take-Profit
          - Transaction Cost Engine hurdle filter
          - Exact taker fees scaled by fee_mult (default 1.0 = 0.11%, 1.5 = 0.165%)
        """
        if not candles:
            return {
                "net_pnl": 0.0,
                "profit_factor": 0.0,
                "win_rate": 0.0,
                "max_drawdown_pct": 0.0,
                "total_trades": 0,
                "gross_pnl": 0.0,
                "total_fees": 0.0,
            }

        tp_pct = params.get("take_profit_pct", 0.010)
        sl_pct = params.get("stop_loss_pct", 0.004)
        trail_act = params.get("trailing_activation_pct", 0.005)
        trail_dist = params.get("trailing_distance_pct", 0.002)
        be_act = params.get("breakeven_activation_pct", 0.0025)
        be_lock = params.get("breakeven_lock_pct", 0.0012)
        min_reward_ratio = params.get("min_reward_to_cost_ratio", 2.5)
        cooldown_bars = max(1, int(params.get("cooldown_seconds", 180.0) / 60.0))

        leverage = 100.0
        fee_rate = 0.00055 * fee_mult  # Bybit 0.055% taker per leg * fee_mult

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
                    # 1. Hard Stop Loss
                    if low <= entry_price * (1.0 - sl_pct):
                        exit_price = entry_price * (1.0 - sl_pct)
                        exit_reason = "STOP_LOSS"
                    # 2. Trailing Take-Profit
                    elif (highest_price - entry_price) / entry_price >= trail_act:
                        trail_level = highest_price * (1.0 - trail_dist)
                        if low <= trail_level:
                            exit_price = trail_level
                            exit_reason = "TRAILING_STOP"
                    # 3. Dynamic Breakeven Stop
                    elif (highest_price - entry_price) / entry_price >= be_act:
                        be_stop = entry_price * (1.0 + be_lock)
                        if low <= be_stop:
                            exit_price = be_stop
                            exit_reason = "BREAKEVEN_STOP"
                    # 4. Hard Take Profit
                    elif high >= entry_price * (1.0 + tp_pct):
                        exit_price = entry_price * (1.0 + tp_pct)
                        exit_reason = "TAKE_PROFIT"

                    if exit_price > 0:
                        gross_pnl = (exit_price - entry_price) * pos_size
                        fee = (entry_price * pos_size * fee_rate) + (exit_price * pos_size * fee_rate)
                        net_pnl = gross_pnl - fee
                        equity += net_pnl
                        peak_equity = max(peak_equity, equity)
                        dd = (peak_equity - equity) / peak_equity * 100.0
                        max_dd = max(max_dd, dd)
                        net_trades.append({
                            "net_pnl": net_pnl,
                            "gross_pnl": gross_pnl,
                            "fee": fee,
                            "reason": exit_reason,
                        })
                        in_pos = False
                        pos_side = "FLAT"
                        bars_since_trade = 0

                elif pos_side == "SHORT":
                    # 1. Hard Stop Loss
                    if high >= entry_price * (1.0 + sl_pct):
                        exit_price = entry_price * (1.0 + sl_pct)
                        exit_reason = "STOP_LOSS"
                    # 2. Trailing Take-Profit
                    elif (entry_price - lowest_price) / entry_price >= trail_act:
                        trail_level = lowest_price * (1.0 + trail_dist)
                        if high >= trail_level:
                            exit_price = trail_level
                            exit_reason = "TRAILING_STOP"
                    # 3. Dynamic Breakeven Stop
                    elif (entry_price - lowest_price) / entry_price >= be_act:
                        be_stop = entry_price * (1.0 - be_lock)
                        if high >= be_stop:
                            exit_price = be_stop
                            exit_reason = "BREAKEVEN_STOP"
                    # 4. Hard Take Profit
                    elif low <= entry_price * (1.0 - tp_pct):
                        exit_price = entry_price * (1.0 - tp_pct)
                        exit_reason = "TAKE_PROFIT"

                    if exit_price > 0:
                        gross_pnl = (entry_price - exit_price) * pos_size
                        fee = (entry_price * pos_size * fee_rate) + (exit_price * pos_size * fee_rate)
                        net_pnl = gross_pnl - fee
                        equity += net_pnl
                        peak_equity = max(peak_equity, equity)
                        dd = (peak_equity - equity) / peak_equity * 100.0
                        max_dd = max(max_dd, dd)
                        net_trades.append({
                            "net_pnl": net_pnl,
                            "gross_pnl": gross_pnl,
                            "fee": fee,
                            "reason": exit_reason,
                        })
                        in_pos = False
                        pos_side = "FLAT"
                        bars_since_trade = 0

            # Signal evaluation on flat
            elif bars_since_trade >= cooldown_bars and i >= 5:
                prev_close = float(candles[i - 5].get("close", close))
                momentum = (close - prev_close) / prev_close if prev_close > 0 else 0.0

                # Compute rolling volatility (std dev of 5-bar close returns)
                sub_closes = [float(candles[j].get("close", close)) for j in range(i - 5, i + 1)]
                returns = [
                    (sub_closes[k] - sub_closes[k - 1]) / sub_closes[k - 1]
                    for k in range(1, len(sub_closes))
                    if sub_closes[k - 1] > 0
                ]
                vol_pct = (sum(r * r for r in returns) / len(returns)) ** 0.5 if returns else 0.001

                # Cost hurdle check: volatility must overcome round-trip friction * hurdle ratio
                total_friction_pct = (fee_rate * 2.0) + 0.0003  # fees + 3 bps spread/slippage
                if vol_pct >= total_friction_pct * min_reward_ratio:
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

        # Summary performance metrics
        wins = [t for t in net_trades if t["net_pnl"] > 0]
        losses = [t for t in net_trades if t["net_pnl"] <= 0]
        total_gains = sum(t["net_pnl"] for t in wins)
        total_losses = abs(sum(t["net_pnl"] for t in losses))
        profit_factor = (total_gains / total_losses) if total_losses > 0 else (99.0 if total_gains > 0 else 0.0)
        win_rate = (len(wins) / len(net_trades) * 100.0) if net_trades else 0.0
        net_pnl = sum(t["net_pnl"] for t in net_trades)
        gross_pnl = sum(t.get("gross_pnl", 0.0) for t in net_trades)
        total_fees = sum(t.get("fee", 0.0) for t in net_trades)

        return {
            "total_trades": len(net_trades),
            "net_pnl": net_pnl,
            "gross_pnl": gross_pnl,
            "total_fees": total_fees,
            "profit_factor": profit_factor,
            "win_rate": win_rate,
            "max_drawdown_pct": max_dd,
        }

    def validate_candidate_walk_forward(
        self,
        base_is: Dict[str, Any],
        cand_is: Dict[str, Any],
        base_oos: Dict[str, Any],
        cand_oos: Dict[str, Any],
        base_stress: Dict[str, Any],
        cand_stress: Dict[str, Any],
    ) -> Tuple[bool, Optional[str]]:
        """
        Rigorous Walk-Forward Validation Gate:
        Rejects candidate if:
          1. Out-of-sample produced 0 trades.
          2. In-sample Net PnL is worse than baseline IS.
          3. Out-of-sample Net PnL is worse than baseline OOS.
          4. Out-of-sample Profit Factor is < 1.20 and <= baseline OOS PF.
          5. Out-of-sample Max Drawdown exceeds baseline OOS DD by > 2.0%.
          6. Under 1.5x fee stress test, candidate Net PnL is worse than baseline stress test.
        """
        if cand_oos.get("total_trades", 0) == 0:
            return False, "Candidate produced 0 trades in Out-of-Sample evaluation"

        cand_is_pnl = cand_is.get("net_pnl", 0.0)
        base_is_pnl = base_is.get("net_pnl", 0.0)
        if cand_is_pnl < base_is_pnl:
            return False, f"In-Sample Net PnL (${cand_is_pnl:.4f}) failed to beat baseline (${base_is_pnl:.4f})"

        cand_oos_pnl = cand_oos.get("net_pnl", 0.0)
        base_oos_pnl = base_oos.get("net_pnl", 0.0)
        if cand_oos_pnl < base_oos_pnl:
            return False, f"Out-of-Sample Net PnL (${cand_oos_pnl:.4f}) failed to beat baseline (${base_oos_pnl:.4f})"

        cand_oos_pf = cand_oos.get("profit_factor", 0.0)
        base_oos_pf = base_oos.get("profit_factor", 0.0)
        if cand_oos_pf < 1.20 and cand_oos_pf <= base_oos_pf:
            return False, f"Out-of-Sample PF ({cand_oos_pf:.2f}) < 1.20 and not improving baseline ({base_oos_pf:.2f})"

        cand_oos_dd = cand_oos.get("max_drawdown_pct", 0.0)
        base_oos_dd = base_oos.get("max_drawdown_pct", 0.0)
        if cand_oos_dd > base_oos_dd + 2.0:
            return False, f"Out-of-Sample Max DD increased ({cand_oos_dd:.1f}% vs baseline {base_oos_dd:.1f}%)"

        cand_stress_pnl = cand_stress.get("net_pnl", 0.0)
        base_stress_pnl = base_stress.get("net_pnl", 0.0)
        if cand_stress_pnl < base_stress_pnl:
            return False, f"1.5x Fee Stress Net PnL (${cand_stress_pnl:.4f}) degraded below baseline (${base_stress_pnl:.4f})"

        return True, None

    def validate_candidate(
        self,
        baseline: Dict[str, Any],
        candidate: Dict[str, Any],
    ) -> Tuple[bool, Optional[str]]:
        """
        Standard Candidate Validation Gate:
        Rejects candidate if:
          1. Candidate produced 0 trades.
          2. Profit Factor < 1.25 and not improving over baseline.
          3. Net PnL is worse than baseline.
          4. Max Drawdown exceeds baseline by > 2.0%.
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

    def _log_improvement(self, record: Dict[str, Any]) -> None:
        """Appends experiment record to dual ledgers: improvement_ledger.jsonl and optimization_audit.jsonl."""
        try:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            line = json.dumps(record) + "\n"

            # Primary: Improvement Ledger
            with self.improvement_ledger.open("a") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())

            # Secondary: Optimization Audit
            with self.audit_log.open("a") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
        except Exception as e:
            logger.error("Failed to write improvement ledger: %s", e)
