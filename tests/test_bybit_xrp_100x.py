"""
tests/test_bybit_xrp_100x.py
============================
Comprehensive test suite for the autonomous XRPUSDT 100x trading system:
  1. Bybit Demo XRPUSDT instrument and 100x leverage compliance
  2. Multi-timeframe preprocessing and BTC/ETH contextual filtering
  3. Adaptive information gating (neural load protection)
  4. 100x leverage risk engine (stop-loss, trailing profit, liquidation guard)
  5. Continuous reinforcement learning loop and dopamine pulse mapping
  6. Composite 320x180 RGB canvas generation
"""

import time
import tempfile
import shutil
from pathlib import Path
import numpy as np
import pytest

from stonkfly.bybit_client import BybitDemoClient, DEMO_DOMAIN
from stonkfly.bybit_broker import BybitDemoBroker
from stonkfly.market_preprocessor import MarketPreprocessor
from stonkfly.risk_engine_100x import RiskEngine100x
from stonkfly.learning_loop import LearningLoop
from stonkfly.composite_display import generate_composite_frame
from stonkfly.config import Settings


def test_xrp_instrument_and_100x_leverage():
    """Verify that Bybit Demo XRPUSDT permits 100x leverage."""
    client = BybitDemoClient()
    info = client.fetch_instrument_info(symbol="XRPUSDT")
    assert info, "Failed to retrieve XRPUSDT instrument info"
    assert info.get("status") == "Trading"

    lev_filter = info.get("leverageFilter", {})
    max_lev = float(lev_filter.get("maxLeverage", "0"))
    assert max_lev >= 100.0, f"Expected at least 100x leverage, got {max_lev}x"

    # Verify risk limits
    risk_limits = client.fetch_risk_limit(symbol="XRPUSDT")
    tiers = risk_limits.get("result", {}).get("list", [])
    assert tiers, "Expected risk limit tiers from Bybit Demo"
    # Tier 41 is the base tier with 100x max leverage
    base_tier = tiers[0]
    assert float(base_tier.get("maxLeverage", 0)) == 100.0


def test_market_preprocessor_multi_timeframe_and_context():
    """Verify multi-timeframe candle rollups and BTC/ETH contextual regime detection."""
    pp = MarketPreprocessor(gate_threshold=0.25)

    # 1. Provide 30 1m candles
    klines = [
        {"start": 1000 * 60 * i, "open": 1.35, "high": 1.36, "low": 1.34, "close": 1.352 + i * 0.0002, "volume": 500}
        for i in range(30)
    ]
    pp.update_candles(klines)
    assert len(pp.candles_1m) == 30
    assert len(pp.candles_5m) > 0

    # 2. Context filter: Bullish BTC & ETH
    ctx_bull = pp.filter_context({"pct_change_1m": 0.35, "last": 78000}, {"pct_change_1m": 0.25, "last": 2510})
    assert ctx_bull["regime"] == "STRONG_BULL_FLOW"
    assert ctx_bull["macro_bias"] == 1.0

    # 3. Context filter: Bearish dump
    ctx_bear = pp.filter_context({"pct_change_1m": -0.40, "last": 77000}, {"pct_change_1m": -0.30, "last": 2490})
    assert ctx_bear["regime"] == "STRONG_BEAR_PRESSURE"
    assert ctx_bear["macro_bias"] == -1.0


def test_adaptive_information_gating():
    """Verify that unchanged market states bypass heavy neural inference."""
    pp = MarketPreprocessor(gate_threshold=0.25, max_gate_seconds=180.0)
    now = time.time()

    ctx = {"macro_bias": 0.0, "regime": "NEUTRAL"}
    feats = pp.compute_features({"bid": 1.3550, "ask": 1.3552, "last": 1.3551}, {"imbalance": 0.1}, ctx)

    # First check must infer
    should_infer_1, delta_1 = pp.evaluate_gate(feats, now)
    assert should_infer_1 is True

    # Commit inference
    pp.commit_inference(feats, {"side": "BUY"}, now)

    # Identical state 5 seconds later should be gated (skip neural)
    should_infer_2, delta_2 = pp.evaluate_gate(feats, now + 5.0)
    assert should_infer_2 is False
    assert delta_2 < 0.25

    # Large price shift (e.g. from 1.3551 to 1.3700, >1% move) must trigger inference
    feats_shock = pp.compute_features({"bid": 1.3700, "ask": 1.3704, "last": 1.3702}, {"imbalance": 0.8}, ctx)
    should_infer_3, delta_3 = pp.evaluate_gate(feats_shock, now + 10.0)
    assert should_infer_3 is True
    assert delta_3 >= 0.25


def test_risk_engine_100x_protections():
    """Verify 100x leverage risk controls: stop loss, trailing profit, and liquidation guard."""
    risk = RiskEngine100x(symbol="XRPUSDT")
    now = time.time()

    # 1. Entry
    act = risk.evaluate("BUY", 1.3500, 1.3500, now)
    assert act["action"] == "ENTER_LONG"
    assert act["side"] == "Buy"
    assert act["qty"] == 10.0

    # 2. Reconcile position
    risk.update_position_from_bybit(
        [{"symbol": "XRPUSDT", "side": "Buy", "size": 10.0, "avg_price": 1.3500, "liq_price": 1.3365}],
        mark_price=1.3500,
    )
    assert risk.side == "LONG"
    assert risk.size == 10.0

    # 3. Stop-Loss Trigger (0.4% adverse move to 1.3440)
    sl_act = risk.evaluate("HOLD", 1.3440, 1.3440, now + 10)
    assert sl_act["action"] == "STOP_LOSS"
    assert sl_act["side"] == "Sell"
    assert sl_act["reduce_only"] is True

    # 4. Trailing Take-Profit Trigger (pump to 1.3580, then pull back to 1.3540)
    risk.highest_price = 1.3580  # +0.59% gain (exceeds trailing activation 0.4%)
    tp_act = risk.evaluate("HOLD", 1.3540, 1.3540, now + 20)
    assert tp_act["action"] == "TRAILING_PROFIT"
    assert tp_act["side"] == "Sell"

    # 5. Emergency Liquidation Distance Guard
    liq_act = risk.evaluate("HOLD", 1.3390, 1.3390, now + 30)  # distance = (1.3390 - 1.3365)/1.3390 = 0.0018 < 0.004
    assert liq_act["action"] == "EMERGENCY_EXIT"
    assert liq_act["side"] == "Sell"


def test_learning_loop_and_dopamine():
    """Verify reinforcement reward computation and PAM11/PPL101 dopamine stimulus mapping."""
    tmp = Path(tempfile.mkdtemp())
    try:
        loop = LearningLoop(tmp)

        # Profitable trade -> PAM11 Reward
        r_win, stim_win, _ = loop.evaluate_completed_trade(
            entry_price=1.3500,
            exit_price=1.3600,
            side="LONG",
            qty=10.0,
            duration_seconds=90.0,
            realized_pnl=0.1000,
            fee=0.0010,
            mfe=0.12,
            mae=0.01,
            regime="STRONG_BULL_FLOW",
            neural_decision={"side": "BUY"},
        )
        assert r_win > 0.5
        assert stim_win == "reward"

        # Losing trade -> PPL101 Aversive
        r_loss, stim_loss, _ = loop.evaluate_completed_trade(
            entry_price=1.3500,
            exit_price=1.3440,
            side="LONG",
            qty=10.0,
            duration_seconds=45.0,
            realized_pnl=-0.0600,
            fee=0.0010,
            mfe=0.01,
            mae=0.06,
            regime="STRONG_BEAR_PRESSURE",
            neural_decision={"side": "BUY"},
        )
        assert r_loss < -0.5
        assert stim_loss == "aversive"

        # Audit file persistence
        assert loop.audit_file.exists()
        lines = loop.audit_file.read_text().strip().split("\n")
        assert len(lines) == 2
    finally:
        shutil.rmtree(tmp)


def test_composite_frame_shape_and_dtype():
    """Verify that the composite 320x180 RGB sensory canvas renders correctly."""
    candles = [
        {"start": i * 60000, "open": 1.3500, "high": 1.3550, "low": 1.3480, "close": 1.3520, "volume": 800}
        for i in range(25)
    ]
    ctx = {"regime": "MILD_BULL", "btc_change_1m": 0.12, "eth_change_1m": 0.08}
    frame = generate_composite_frame("XRPUSDT", candles, 1.3520, 1.3522, 0.35, 0.15, ctx)
    assert isinstance(frame, np.ndarray)
    assert frame.shape == (180, 320, 3)
    assert frame.dtype == np.uint8
