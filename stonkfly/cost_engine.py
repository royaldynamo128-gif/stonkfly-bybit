"""
stonkfly/cost_engine.py
=======================
Dedicated transaction cost modeling, friction hurdles, spread cost estimation,
and expected-edge evaluation for 100x linear contracts on Bybit Demo.

Key Principles:
  1. At 100x leverage, taker fee is 0.055% entry + 0.055% exit = 0.110% round-trip.
     This equals 11.0% of initial margin.
  2. Any trade where the expected favorable price move is smaller than the total
     friction (Fees + Spread + Slippage) is mathematically guaranteed negative expectancy.
  3. Cost Engine enforces a minimum reward-to-cost ratio hurdle (default 2.5x)
     and checks market volatility before permitting trade entry.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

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
        taker_fee_pct: float = 0.00055,  # 0.055% Bybit standard VIP0 taker fee
        min_reward_to_cost_ratio: float = 2.5,
        default_slippage_bps: float = 2.0,  # 2 bps estimated market slippage
        min_volatility_pct: float = 0.0018,  # Minimum 0.18% 5m price volatility required
    ):
        self.taker_fee_pct = taker_fee_pct
        self.round_trip_fee_pct = taker_fee_pct * 2.0  # 0.110%
        self.min_reward_to_cost_ratio = min_reward_to_cost_ratio
        self.default_slippage_bps = default_slippage_bps
        self.min_volatility_pct = min_volatility_pct

    def calculate_total_friction_pct(self, spread_bps: float) -> float:
        """
        Total friction = round-trip taker fees + half-spread crossing cost + expected slippage.
        All expressed as a percentage of underlying price.
        """
        spread_pct = (spread_bps / 10000.0) / 2.0  # Half spread to cross
        slippage_pct = self.default_slippage_bps / 10000.0
        return self.round_trip_fee_pct + spread_pct + slippage_pct

    def evaluate_entry_hurdle(
        self,
        price: float,
        spread_bps: float,
        volatility_pct: float,
        imbalance: float,
        regime: str = "NEUTRAL",
    ) -> CostHurdleResult:
        """
        Evaluates whether current market microstructure provides enough expected return
        to overcome transaction costs with a positive mathematical expectancy.
        """
        if price <= 0:
            return CostHurdleResult(False, 0.0, 0.0, 0.0, "Invalid price <= 0")

        total_friction = self.calculate_total_friction_pct(spread_bps)
        min_required_move = total_friction * self.min_reward_to_cost_ratio

        # 1. Spread Check: If spread is abnormally wide (> 5 bps), reject entry
        if spread_bps > 5.0:
            return CostHurdleResult(
                passed=False,
                expected_edge_pct=0.0,
                total_friction_pct=total_friction,
                reward_to_cost_ratio=0.0,
                reason=f"Spread too wide ({spread_bps:.1f} bps > 5.0 bps)",
            )

        # 2. Volatility Floor: If market volatility is lower than the hurdle, price cannot cover costs
        if volatility_pct < self.min_volatility_pct:
            return CostHurdleResult(
                passed=False,
                expected_edge_pct=volatility_pct,
                total_friction_pct=total_friction,
                reward_to_cost_ratio=(volatility_pct / total_friction) if total_friction > 0 else 0.0,
                reason=f"Volatility ({volatility_pct:.3%}) below cost hurdle ({self.min_volatility_pct:.3%})",
            )

        # 3. Regime Constraint: In tight consolidation, expected move is constrained
        regime_upper = regime.upper()
        if "CHOP" in regime_upper or "LOW_VOLATILITY" in regime_upper:
            return CostHurdleResult(
                passed=False,
                expected_edge_pct=volatility_pct * 0.5,
                total_friction_pct=total_friction,
                reward_to_cost_ratio=0.0,
                reason=f"Low-volatility chop regime ({regime}); negative expectancy",
            )

        # 4. Expected Edge Calculation: Combine volatility and orderbook imbalance
        # Imbalance provides directional directional drift; volatility scales the move
        directional_conviction = min(1.0, abs(imbalance) * 1.5)
        expected_edge = volatility_pct * (0.8 + 0.4 * directional_conviction)

        ratio = (expected_edge / total_friction) if total_friction > 0 else 0.0
        if ratio < self.min_reward_to_cost_ratio:
            return CostHurdleResult(
                passed=False,
                expected_edge_pct=expected_edge,
                total_friction_pct=total_friction,
                reward_to_cost_ratio=ratio,
                reason=f"Reward/Cost ratio ({ratio:.2f}x) below threshold ({self.min_reward_to_cost_ratio:.2f}x)",
            )

        return CostHurdleResult(
            passed=True,
            expected_edge_pct=expected_edge,
            total_friction_pct=total_friction,
            reward_to_cost_ratio=ratio,
            reason="Cost hurdle cleared",
        )
