"""
stonkfly/cost_engine.py
=======================
Dedicated transaction-cost modeling, friction hurdles, spread cost estimation,
and expected-edge evaluation for high-leverage linear contracts on Bybit Demo.

v2 — corrected scale calibration:
  The v1 engine compared ONE-BAR volatility against the ROUND-TRIP friction
  and demanded a 2.5x surplus. A 1m bar typically moves 0.03-0.15% while the
  round-trip friction (0.11% fees + spread + slippage) is ~0.14%, so v1
  vetoed virtually every entry — the bot barely traded, and when it did it
  was only in extreme candles (worst possible entries).

  v2 compares the PLANNED TAKE-PROFIT DISTANCE (the trade's gross target,
  ATR-adaptive by construction) against the friction. A trade is only
  allowed when its gross target exceeds total friction by the required
  reward-to-cost ratio, and the market is not in a dead/illiquid state.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("stonkfly.cost_engine")


@dataclass
class CostHurdleResult:
    passed: bool
    expected_edge_pct: float
    total_friction_pct: float
    reward_to_cost_ratio: float
    reason: str


class CostEngine:
    def __init__(
        self,
        taker_fee_pct: float = 0.00055,   # 0.055% Bybit VIP0 taker per side
        min_reward_to_cost_ratio: float = 3.0,
        default_slippage_bps: float = 2.0,
        max_spread_bps: float = 8.0,      # wider book than 5 bps; depth-1 can flicker
        min_volatility_pct: float = 0.00025,  # 0.025% per 1m bar: dead-market floor
    ):
        self.taker_fee_pct = taker_fee_pct
        self.round_trip_fee_pct = taker_fee_pct * 2.0  # 0.110%
        self.min_reward_to_cost_ratio = min_reward_to_cost_ratio
        self.default_slippage_bps = default_slippage_bps
        self.max_spread_bps = max_spread_bps
        self.min_volatility_pct = min_volatility_pct

    def calculate_total_friction_pct(self, spread_bps: float) -> float:
        """
        Total friction = round-trip taker fees + half-spread crossing cost
        + expected slippage, all as a fraction of underlying price.
        """
        spread_pct = (spread_bps / 10000.0) / 2.0
        slippage_pct = self.default_slippage_bps / 10000.0
        return self.round_trip_fee_pct + spread_pct + slippage_pct

    def evaluate_entry_hurdle(
        self,
        price: float,
        spread_bps: float,
        volatility_pct: float,
        imbalance: float,
        regime: str = "NEUTRAL",
        planned_tp_pct: Optional[float] = None,
    ) -> CostHurdleResult:
        """
        Evaluates whether the planned trade offers enough gross reward to
        overcome transaction costs with the required surplus.

        `planned_tp_pct` is the take-profit distance as a price fraction
        (e.g. 0.008 = 0.8%). When omitted, an ATR-independent fallback of
        0.8% is assumed (the engine's default TP scale).
        """
        if price <= 0:
            return CostHurdleResult(False, 0.0, 0.0, 0.0, "Invalid price <= 0")

        total_friction = self.calculate_total_friction_pct(spread_bps)
        tp_pct = planned_tp_pct if (planned_tp_pct and planned_tp_pct > 0) else 0.008

        # 1. Spread sanity: an abnormally wide book means execution at bad prices.
        if spread_bps > self.max_spread_bps:
            return CostHurdleResult(
                passed=False,
                expected_edge_pct=tp_pct,
                total_friction_pct=total_friction,
                reward_to_cost_ratio=0.0,
                reason=f"Spread too wide ({spread_bps:.1f} bps > {self.max_spread_bps:.1f} bps)",
            )

        # 2. Dead-market floor: with no movement at all, targets are unreachable.
        if volatility_pct < self.min_volatility_pct:
            return CostHurdleResult(
                passed=False,
                expected_edge_pct=volatility_pct,
                total_friction_pct=total_friction,
                reward_to_cost_ratio=0.0,
                reason=(
                    f"Dead market: 1m volatility {volatility_pct:.4%} "
                    f"below floor {self.min_volatility_pct:.4%}"
                ),
            )

        # 3. Regime constraint: engineered chop filter stays.
        regime_upper = regime.upper()
        if "CHOP" in regime_upper or "LOW_VOLATILITY" in regime_upper:
            return CostHurdleResult(
                passed=False,
                expected_edge_pct=volatility_pct,
                total_friction_pct=total_friction,
                reward_to_cost_ratio=0.0,
                reason=f"Low-volatility chop regime ({regime}); negative expectancy",
            )

        # 4. Reward-to-cost: gross target must exceed friction by the ratio.
        ratio = (tp_pct / total_friction) if total_friction > 0 else 0.0
        if ratio < self.min_reward_to_cost_ratio:
            return CostHurdleResult(
                passed=False,
                expected_edge_pct=tp_pct,
                total_friction_pct=total_friction,
                reward_to_cost_ratio=ratio,
                reason=(
                    f"Reward/Cost ratio {ratio:.2f}x below threshold "
                    f"{self.min_reward_to_cost_ratio:.2f}x (TP {tp_pct:.3%} vs friction {total_friction:.3%})"
                ),
            )

        return CostHurdleResult(
            passed=True,
            expected_edge_pct=tp_pct,
            total_friction_pct=total_friction,
            reward_to_cost_ratio=ratio,
            reason="Cost hurdle cleared",
        )
