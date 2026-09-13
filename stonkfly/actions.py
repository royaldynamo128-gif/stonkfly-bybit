"""
stonkfly/actions.py
===================
ActionProvider for trading execution from fly-brain neural proposals.
Standalone execution interface with optional AgentKit compatibility.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    product: str
    side: Literal["BUY", "SELL"]


class Action:
    def __init__(self, name: str, description: str, args_schema: type, invoke: Callable):
        self.name = name
        self.description = description
        self.args_schema = args_schema
        self.invoke = invoke


class StonkflyActions:
    def __init__(self, guard, broker):
        self.guard = guard
        self.broker = broker
        self.quotes: Dict[str, Any] = {}

    def supports_network(self, network: Any) -> bool:
        return True

    def get_actions(self, wallet_provider: Any = None) -> List[Action]:
        return [
            Action(
                name="stonkfly_order",
                description="Submit a budget-checked, price-bounded Bybit Demo order from a neural proposal.",
                args_schema=Proposal,
                invoke=self.invoke,
            )
        ]

    def invoke(self, args: Dict[str, Any]) -> Dict[str, Any]:
        p = Proposal.model_validate(args)
        plan = self.guard.plan(p.product, p.side, self.quotes)
        plan["neural_observation"] = self.guard.l.get("observation")
        plan["checkpoint"] = self.guard.l.get("checkpoint")
        plan = self.guard.l.reserve(plan, time.time())
        return self.broker.execute(plan, self.guard.before_submit)
