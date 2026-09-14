"""
stonkfly/cortex.py
==================
The Cortex: a trainable entry-quality gate for the Fly Brain trading system.

Role and honesty statement
--------------------------
The MaleCNS connectome simulation (the "fly brain") produces BUY/SELL/HOLD
proposals through its fixed, engineered DNp20/DNpe017 decoder and learns via
dopamine-gated KC->MBON plasticity. That layer is biology-faithful but far too
slow to train on years of market history.

The Cortex is a SEPARATE, clearly-labelled machine-learning layer trained on
expanded historical Binance data. It estimates the probability that a proposed
entry (from any signal source — fly brain or momentum proxy) will be a net
winner after fees, given the market features at decision time. It can only
VETO entries (like the risk guard); it never creates, sizes or replaces a
trade. Training uses strict temporal splits (train / validation / final
holdout) with no leakage: every feature is computed only from completed
candles, and every label is derived from FUTURE bars only.

Model: scikit-learn GradientBoostingClassifier (small, fast, interpretable
feature importances). Persisted as joblib + JSON metadata beside the run dir.
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("stonkfly.cortex")

# Feature columns expected by the model (order matters at inference).
FEATURE_COLUMNS = [
    "volatility_pct", "atr_pct", "atr_slow_pct", "rsi", "ema_slope", "adx",
    "momentum_5m", "momentum_30m", "momentum_60m",
    "momentum_240m", "momentum_360m", "volume_z", "body_ratio", "range_position",
    "spread_bps", "imbalance", "context_bias",
]
SYMBOLIC_FEATURES = {"market_state", "context_regime"}
MARKET_STATES = ["TREND_UP", "TREND_DOWN", "RANGE", "HIGH_VOLATILITY", "LOW_VOLATILITY_CHOP"]
REGIMES = [
    "STRONG_BULL_FLOW", "STRONG_BEAR_PRESSURE", "MILD_BULL", "MILD_BEAR",
    "NEUTRAL_CONSOLIDATION",
]


def build_feature_vector(features: Dict[str, Any], side: str) -> np.ndarray:
    """Maps a live/backtest feature dict to the model's numeric input vector."""
    row: List[float] = []
    for col in FEATURE_COLUMNS:
        row.append(float(features.get(col, 0.0) or 0.0))
    # Side one-hot: proposed direction
    row.extend([1.0 if side == "BUY" else 0.0, 1.0 if side == "SELL" else 0.0])
    # Market-state one-hot
    state = str(features.get("market_state", "RANGE"))
    row.extend([1.0 if state == s else 0.0 for s in MARKET_STATES])
    # Context-regime one-hot
    regime = str(features.get("context_regime", "NEUTRAL_CONSOLIDATION"))
    row.extend([1.0 if regime == r else 0.0 for r in REGIMES])
    # Interaction terms that help trees split on direction-conditioned regimes
    sign = 1.0 if side == "BUY" else -1.0
    row.append(sign * float(features.get("momentum_5m", 0.0) or 0.0))
    row.append(sign * float(features.get("trend_15m", 0.0) or 0.0))
    row.append(sign * float(features.get("context_bias", 0.0) or 0.0))
    row.append(sign * float(features.get("imbalance", 0.0) or 0.0))
    return np.asarray(row, dtype=np.float64)


NUM_FEATURES = len(build_feature_vector(
    {c: 0.0 for c in FEATURE_COLUMNS} | {"market_state": "RANGE", "context_regime": "NEUTRAL_CONSOLIDATION"},
    "BUY",
))


class Cortex:
    """Inference wrapper for the trained entry-quality model."""

    def __init__(
        self,
        model: Any,
        feature_names: List[str],
        threshold: float,
        model_id: str,
        trained_at: str,
        validation_auc: float,
        validation_metrics: Dict[str, Any],
        holdout_metrics: Optional[Dict[str, Any]] = None,
        train_symbols: Optional[List[str]] = None,
        train_period: Optional[str] = None,
    ):
        self.model = model
        self.feature_names = feature_names
        self.threshold = threshold
        self.model_id = model_id
        self.trained_at = trained_at
        self.validation_auc = validation_auc
        self.validation_metrics = validation_metrics
        self.holdout_metrics = holdout_metrics or {}
        self.train_symbols = train_symbols or []
        self.train_period = train_period or ""

    # ------------------------------------------------------------- inference
    def approve(self, features: Dict[str, Any], side: str) -> Tuple[bool, float, str]:
        """
        Returns (approved, confidence, reason). side: "BUY" | "SELL".
        approved=False vetoes the entry.
        """
        if side not in ("BUY", "SELL"):
            return True, 0.5, "Cortex only gates BUY/SELL entries"
        try:
            x = build_feature_vector(features, side).reshape(1, -1)
            prob = float(self.model.predict_proba(x)[0, 1])
        except Exception as e:
            # Fail-open with a warning would risk unvetted entries; fail-closed.
            return False, 0.0, f"Cortex inference error: {e}"
        if prob >= self.threshold:
            return True, prob, f"Cortex confidence {prob:.3f} >= {self.threshold:.2f}"
        return False, prob, f"Cortex confidence {prob:.3f} < {self.threshold:.2f}"

    def describe(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "trained_at": self.trained_at,
            "algorithm": "GradientBoostingClassifier (sklearn)",
            "threshold": self.threshold,
            "validation_auc": self.validation_auc,
            "validation_metrics": self.validation_metrics,
            "holdout_metrics": self.holdout_metrics,
            "train_symbols": self.train_symbols,
            "train_period": self.train_period,
            "role": "veto-only entry quality gate; never creates or sizes trades",
        }

    # ------------------------------------------------------------ persistence
    MODEL_FILENAME = "cortex_model.joblib"
    META_FILENAME = "cortex_meta.json"

    def save(self, run_dir: Path) -> None:
        import joblib

        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, run_dir / self.MODEL_FILENAME)
        (run_dir / self.META_FILENAME).write_text(json.dumps(self.describe(), indent=2) + "\n")

    @classmethod
    def load_default(cls, run_dir: Path) -> Optional["Cortex"]:
        """Loads cortex_model.joblib + cortex_meta.json from run_dir if present."""
        run_dir = Path(run_dir)
        model_path = run_dir / cls.MODEL_FILENAME
        meta_path = run_dir / cls.META_FILENAME
        if not model_path.exists() or not meta_path.exists():
            return None
        import joblib

        meta = json.loads(meta_path.read_text())
        model = joblib.load(model_path)
        return cls(
            model=model,
            feature_names=list(meta.get("feature_names") or []),
            threshold=float(meta.get("threshold", 0.5)),
            model_id=str(meta.get("model_id", "unknown")),
            trained_at=str(meta.get("trained_at", "")),
            validation_auc=float(meta.get("validation_auc", 0.0) or 0.0),
            validation_metrics=dict(meta.get("validation_metrics") or {}),
            holdout_metrics=dict(meta.get("holdout_metrics") or {}),
            train_symbols=list(meta.get("train_symbols") or []),
            train_period=str(meta.get("train_period", "")),
        )
