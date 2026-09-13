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

logger = logging.getLogger("stonkfly.learning")


class LearningLoop:
    """
    Evaluates completed trades, computes biological reinforcement signals,
    drives KC->MBON synaptic weight updates, and maintains an audit trail.
    """

    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.audit_file = run_dir / "learning_audit.jsonl"
        self.recent_trades: List[Dict[str, Any]] = []

    def evaluate_completed_trade(
        self,
        entry_price: float,
        exit_price: float,
        side: str,  # "LONG" or "SHORT"
        qty: float,
        duration_seconds: float,
        realized_pnl: float,
        fee: float,
        mfe: float,  # Max Favorable Excursion ($)
        mae: float,  # Max Adverse Excursion ($)
        regime: str,
        neural_decision: Dict[str, Any],
    ) -> Tuple[float, str, Dict[str, Any]]:
        """
        Computes the reward scalar R in [-1.0, 1.0], determines dopamine pulse type,
        and records the evaluation.
        """
        notional = entry_price * qty
        margin = notional / 100.0  # 100x leverage margin
        roe = (realized_pnl / margin) if margin > 0 else 0.0

        # MFE / MAE ratio quality
        total_excursion = mfe + mae
        excursion_ratio = ((mfe - mae) / total_excursion) if total_excursion > 0 else 0.0

        # Composite Reward: 70% realized ROE + 30% trade excursion efficiency
        norm_roe = math.tanh(roe / 0.3)  # saturates around +/- 30% ROE
        reward = float(0.7 * norm_roe + 0.3 * excursion_ratio)
        reward = max(-1.0, min(1.0, reward))

        # Determine Biological Reinforcement Stimulus
        if reward > 0.05:
            stimulus = "reward"     # PAM11 dopamine activation
        elif reward < -0.05:
            stimulus = "aversive"   # PPL101 dopamine activation
        else:
            stimulus = "none"

        record = {
            "timestamp": time.time(),
            "side": side,
            "qty": qty,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "duration_seconds": round(duration_seconds, 1),
            "realized_pnl": round(realized_pnl, 4),
            "fee": round(fee, 4),
            "roe_pct": round(roe * 100.0, 2),
            "mfe": round(mfe, 4),
            "mae": round(mae, 4),
            "regime": regime,
            "neural_side": neural_decision.get("side", "HOLD"),
            "reward": round(reward, 4),
            "stimulus": stimulus,
        }

        self.recent_trades.append(record)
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
        Detects systematic weaknesses and market regime correlations across recent trades.
        """
        if not self.recent_trades:
            return {"total_evaluated": 0, "status": "INSUFFICIENT_DATA"}

        wins = [t for t in self.recent_trades if t["realized_pnl"] > 0]
        losses = [t for t in self.recent_trades if t["realized_pnl"] <= 0]
        win_rate = (len(wins) / len(self.recent_trades) * 100.0) if self.recent_trades else 0.0

        # Regime breakdown of losses
        regime_losses: Dict[str, int] = {}
        for l in losses:
            r = l.get("regime", "UNKNOWN")
            regime_losses[r] = regime_losses.get(r, 0) + 1

        weakest_regime = max(regime_losses.items(), key=lambda x: x[1])[0] if regime_losses else "NONE"

        return {
            "total_evaluated": len(self.recent_trades),
            "win_rate": f"{win_rate:.1f}%",
            "net_pnl": round(sum(t["realized_pnl"] for t in self.recent_trades), 4),
            "mean_reward": round(sum(t["reward"] for t in self.recent_trades) / len(self.recent_trades), 4),
            "weakest_regime": weakest_regime,
            "regime_losses": regime_losses,
        }
