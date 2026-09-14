"""
stonkfly/learning_loop.py
=========================
Continuous reinforcement learning, post-trade evaluation, dopamine pulse translation,
synaptic plasticity checkpointing, and performance audit trail.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .metrics import compute_metrics

logger = logging.getLogger("stonkfly.learning")


class LearningLoop:
    """
    Evaluates completed trades using a mathematically consistent, normalized
    reward function based primarily on net percentage PnL, with penalties for
    fees, adverse drawdown, excessive margin risk, and high-frequency overtrading.
    Drives KC->MBON synaptic plasticity via PAM11/PPL101 dopamine stimulation.
    """

    def __init__(
        self,
        run_dir: Path,
        target_leverage: float = 100.0,
        c_fee: float = 0.40,
        c_dd: float = 0.30,
        c_risk: float = 0.20,
        c_churn: float = 0.35,
    ):
        self.run_dir = run_dir
        self.audit_file = run_dir / "learning_audit.jsonl"
        self.target_leverage = target_leverage
        self.c_fee = c_fee
        self.c_dd = c_dd
        self.c_risk = c_risk
        self.c_churn = c_churn

        # Rolling Performance State
        self.recent_trades: List[Dict[str, Any]] = []
        self.cumulative_net_pnl: float = 0.0
        self.cumulative_fees: float = 0.0
        self.peak_equity: float = 10.0
        self.max_drawdown_pct: float = 0.0
        self.reward_ema: float = 0.0
        self.ema_alpha: float = 0.15

        self._load_existing_audit()

    def _load_existing_audit(self) -> None:
        """Loads prior trade records from disk to maintain continuity across restarts."""
        if not self.audit_file.exists():
            return
        try:
            with self.audit_file.open("r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                        self.recent_trades.append(record)
                        net = record.get("net_pnl", record.get("realized_pnl", 0.0) - record.get("fee", 0.0))
                        fee = record.get("fee", 0.0)
                        self.cumulative_net_pnl += net
                        self.cumulative_fees += fee
                        r = record.get("reward", 0.0)
                        self.reward_ema = r if len(self.recent_trades) == 1 else (self.ema_alpha * r + (1.0 - self.ema_alpha) * self.reward_ema)
                        dd = float(record.get("drawdown_pct", 0.0))
                        if 0.0 <= dd < 90.0 and dd > self.max_drawdown_pct:
                            self.max_drawdown_pct = dd
                    except Exception:
                        continue
            self.recent_trades = self.recent_trades[-200:]
            logger.info("Loaded %d prior trades from learning audit.", len(self.recent_trades))
        except Exception as e:
            logger.warning("Could not load prior learning audit: %s", e)

    def evaluate_completed_trade(
        self,
        entry_price: float,
        exit_price: float,
        side: str,  # "LONG" or "SHORT"
        qty: float,
        duration_seconds: float,
        realized_pnl: float,
        fee: float,
        mfe: float = 0.0,  # Max Favorable Excursion ($)
        mae: float = 0.0,  # Max Adverse Excursion ($)
        regime: str = "NEUTRAL",
        neural_decision: Optional[Dict[str, Any]] = None,
        current_equity: float = 10.0,
        is_net: bool = False,
    ) -> Tuple[float, str, Dict[str, Any]]:
        """
        Computes the normalized mathematical reward in [-1.0, 1.0]:
        Reward = tanh( PnL_Reward - Fee_Penalty - Drawdown_Penalty - Risk_Penalty - Overtrading_Penalty )

        Returns: (reward, stimulus, record)
          - stimulus: 'reward' (PAM11), 'aversive' (PPL101), or 'none'
        """
        neural = neural_decision or {}
        # Guard against zero entry price in calculations
        if entry_price <= 0:
            entry_price = exit_price if exit_price > 0 else 1.0

        notional = entry_price * qty
        margin = (notional / self.target_leverage) if self.target_leverage > 0 else (notional / 100.0)
        margin = max(0.05, margin)

        # 1. True Net Financial Return
        net_pnl = realized_pnl if is_net else (realized_pnl - fee)
        gross_pnl = (realized_pnl + fee) if is_net else realized_pnl
        net_roe = net_pnl / margin
        trade_pnl_pct = net_roe * 100.0

        # 2. Asymmetric PnL Reward (Loss aversion: losses penalized 1.5x more heavily)
        if net_roe >= 0:
            pnl_reward = math.tanh(net_roe / 0.15)
        else:
            pnl_reward = math.tanh(1.5 * net_roe / 0.15)

        # 3. Fee Penalty (Penalizes trades where fees consume significant margin/gains)
        fee_margin_ratio = fee / margin
        fee_penalty = self.c_fee * math.tanh(fee_margin_ratio / 0.08)

        # 4. Drawdown Penalty (Penalizes adverse excursions / intraday drawdowns)
        mae_margin_ratio = (mae / entry_price * self.target_leverage) if entry_price > 0 else 0.0
        drawdown_penalty = self.c_dd * math.tanh(mae_margin_ratio / 0.20)

        # 5. Risk Penalty (Penalizes excessive capital concentration)
        # NOTE: equity is used as-is (no >= 1.0 clamping): clamping distorted
        # drawdown/reward for small demo accounts.
        equity = max(0.01, float(current_equity))
        capital_risk_ratio = min(1.0, margin / equity)
        risk_penalty = self.c_risk * math.tanh(capital_risk_ratio / 0.70)

        # 6. Overtrading Penalty (Decays as trade duration approaches healthy holding time >= 180s)
        overtrading_penalty = self.c_churn * math.exp(-max(0.0, duration_seconds) / 60.0)

        # 7. Normalized Composite Reward (Bounded strictly in [-1.0, 1.0])
        raw_reward = pnl_reward - fee_penalty - drawdown_penalty - risk_penalty - overtrading_penalty
        reward = float(max(-1.0, min(1.0, math.tanh(raw_reward))))

        # 8. Biological Dopamine Mapping
        if reward >= 0.10:
            stimulus = "reward"     # PAM11 dopamine activation
        elif reward <= -0.10:
            stimulus = "aversive"   # PPL101 dopamine activation
        else:
            stimulus = "none"

        # 9. Update Cumulative Performance & Metrics
        self.cumulative_net_pnl += net_pnl
        self.cumulative_fees += fee
        running_equity = max(0.01, equity + net_pnl)
        if running_equity > self.peak_equity:
            self.peak_equity = running_equity
        curr_dd = ((self.peak_equity - running_equity) / self.peak_equity * 100.0) if self.peak_equity > 0 else 0.0
        if curr_dd > self.max_drawdown_pct:
            self.max_drawdown_pct = curr_dd

        if not self.recent_trades:
            self.reward_ema = reward
        else:
            self.reward_ema = (self.ema_alpha * reward) + ((1.0 - self.ema_alpha) * self.reward_ema)

        record = {
            "timestamp": time.time(),
            "side": side,
            "qty": round(qty, 4),
            "entry_price": round(entry_price, 4),
            "exit_price": round(exit_price, 4),
            "duration_seconds": round(duration_seconds, 1),
            "gross_pnl": round(gross_pnl, 4),
            "net_pnl": round(net_pnl, 4),
            "fee": round(fee, 4),
            "cumulative_fees": round(self.cumulative_fees, 4),
            "roe_pct": round(trade_pnl_pct, 2),
            "cumulative_pnl": round(self.cumulative_net_pnl, 4),
            "drawdown_pct": round(curr_dd, 2),
            "mfe": round(mfe, 4),
            "mae": round(mae, 4),
            "regime": regime,
            "neural_side": neural.get("side", "HOLD"),
            "components": {
                "pnl_reward": round(pnl_reward, 4),
                "fee_penalty": round(fee_penalty, 4),
                "drawdown_penalty": round(drawdown_penalty, 4),
                "risk_penalty": round(risk_penalty, 4),
                "overtrading_penalty": round(overtrading_penalty, 4),
            },
            "reward": round(reward, 4),
            "reward_trend_ema": round(self.reward_ema, 4),
            "stimulus": stimulus,
        }

        self.recent_trades.append(record)
        self.recent_trades = self.recent_trades[-200:]
        self._append_audit(record)
        return reward, stimulus, record

    def _append_audit(self, record: Dict[str, Any]) -> None:
        try:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            with self.audit_file.open("a") as f:
                f.write(json.dumps(record) + "\n")
                f.flush()
                os.fsync(f.fileno())
        except Exception as e:
            logger.error("Failed to append learning audit record: %s", e)

    def analyze_patterns(self) -> Dict[str, Any]:
        """
        Analyzes rolling metrics and detects systematic weaknesses across recent
        trades. All core metrics are computed by stonkfly.metrics (single source
        of truth) — this method only adds diagnosis on top.
        """
        if not self.recent_trades:
            return {
                "total_evaluated": 0,
                "status": "INSUFFICIENT_DATA",
                "win_rate": "0.0%",
                "win_rate_pct": 0.0,
                "profit_factor": 0.0,
                "net_pnl": 0.0,
                "cumulative_fees": 0.0,
                "mean_reward": 0.0,
                "reward_ema": 0.0,
                "max_drawdown_pct": 0.0,
                "risk_adjusted_return": 0.0,
                "detected_weaknesses": [],
            }

        m = compute_metrics(self.recent_trades)

        # Regime breakdown of losses
        regime_losses: Dict[str, int] = {}
        for t in self.recent_trades:
            net = t.get("net_pnl", 0.0)
            if net is None:
                net = t.get("realized_pnl", 0.0) - t.get("fee", 0.0)
            if float(net) <= 0:
                r = t.get("regime", "UNKNOWN")
                regime_losses[r] = regime_losses.get(r, 0) + 1

        weakest_regime = max(regime_losses.items(), key=lambda x: x[1])[0] if regime_losses else "NONE"

        # Overtrading & Fee Drag diagnosis
        avg_duration = m["avg_duration_seconds"]
        total_fees = m["total_fees"]
        total_gain = m["gross_profit"]
        fee_drag_pct = (
            (total_fees / max(0.01, total_gain + total_fees)) * 100.0
            if (total_gain + total_fees) > 0
            else 100.0
        )

        weaknesses = []
        if m["win_rate"] < 50.0:
            weaknesses.append(f"Low net win rate ({m['win_rate_str']})")
        pf = m["profit_factor"]
        if (pf or 0) < 1.20:
            weaknesses.append(f"Sub-optimal profit factor ({m['profit_factor_str']})")
        if 0 < avg_duration < 180.0:
            weaknesses.append(f"High trade frequency / churn (avg duration {avg_duration:.1f}s)")
        if fee_drag_pct > 40.0:
            weaknesses.append(f"Severe fee drag ({fee_drag_pct:.1f}% of gains paid to fees)")

        return {
            "total_evaluated": m["total_trades"],
            "win_rate": m["win_rate_str"],
            "win_rate_pct": m["win_rate"],
            "profit_factor": pf if pf is not None else 99.0,
            "profit_factor_str": m["profit_factor_str"],
            "net_pnl": m["net_pnl"],
            "cumulative_fees": round(self.cumulative_fees, 4),
            "mean_reward": round(sum(t.get("reward", 0.0) for t in self.recent_trades) / len(self.recent_trades), 4),
            "reward_ema": round(self.reward_ema, 4),
            "max_drawdown_pct": round(self.max_drawdown_pct, 2),
            "risk_adjusted_return": m["sharpe_proxy"],
            "avg_duration_seconds": avg_duration,
            "expectancy": m["expectancy"],
            "weakest_regime": weakest_regime,
            "regime_losses": regime_losses,
            "detected_weaknesses": weaknesses,
        }
