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


def _net_ok():
    try:
        import requests
        requests.get("https://api-demo.bybit.com/v5/market/time", timeout=5)
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _net_ok(), reason="Bybit demo API unreachable")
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
    base_ts = 1_700_000_000_000
    klines = [
        {"start": base_ts + 60_000 * i, "open": 1.35, "high": 1.36, "low": 1.34, "close": 1.352 + i * 0.0002, "volume": 500}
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


def _feats(**over):
    base = {
        "price": 1.35, "bid": 1.35, "ask": 1.3501, "spread_bps": 1.0, "spread": 0.0001,
        "imbalance": 0.2, "book_depth": 8000.0,
        "volatility_pct": 0.0006, "volatility": 0.06,
        "atr_pct": 0.001, "atr_slow_pct": 0.003, "atr_15m_pct": 0.003,
        "rsi": 55.0, "ema_slope": 0.0004, "adx": 28.0,
        "momentum_5m": 0.08, "momentum_30m": 0.2, "momentum_60m": 0.3,
        "momentum_240m": 0.4, "momentum_360m": 0.5, "trend_5m": 0.4, "trend_15m": 0.5,
        "volume_z": 1.0, "body_ratio": 0.6, "range_position": 0.8,
        "context_bias": 0.0, "context_regime": "NEUTRAL_CONSOLIDATION",
        "market_state": "TREND_UP", "atr": 0.00135, "atr_slow": 0.00405,
        "prior_hi20": 1.38, "prior_lo20": 1.32, "breakout_up": False, "breakout_dn": False,
    }
    base.update(over)
    return base


def test_risk_engine_100x_protections():
    """Verify risk controls: stop loss, trailing profit, and liquidation guard."""
    risk = RiskEngine100x(symbol="XRPUSDT", profile="scalp", cooldown_seconds=0.0)
    risk.base_order_qty = 10.0
    now = time.time()

    # 1. Entry (v2 requires features for the cost hurdle)
    act = risk.evaluate("BUY", 1.3500, 1.3500, now, features=_feats())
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

    # 3. Stop-Loss Trigger (fixed 0.4% geometry: adverse move to 1.3440)
    risk.min_stop_loss_pct = 0.004
    risk.max_stop_loss_pct = 0.004
    risk.active_sl_pct = 0.004
    sl_act = risk.evaluate("HOLD", 1.3440, 1.3440, now + 10)
    assert sl_act["action"] == "STOP_LOSS"
    assert sl_act["side"] == "Sell"
    assert sl_act["reduce_only"] is True

    # 4. Trailing Take-Profit (pump past +1R=0.4%, pull back below trail 0.8R)
    risk.highest_price = 1.3600  # +0.74% peak (trailing active at +0.4%)
    tp_act = risk.evaluate("HOLD", 1.3520, 1.3520, now + 20)
    assert tp_act["action"] == "TRAILING_PROFIT"
    assert tp_act["side"] == "Sell"

    # 5. Emergency Liquidation Distance Guard (within 0.1% buffer)
    liq_act = risk.evaluate("HOLD", 1.3375, 1.3375, now + 30)  # distance = (1.3375 - 1.3365)/1.3375 = 0.00074 < 0.001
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


def test_dynamic_capital_sizing():
    """v2 risk-fraction sizing: notional = equity * risk / stop_distance."""
    risk = RiskEngine100x(symbol="XRPUSDT", profile="scalp", target_leverage=100.0)
    risk.stop_loss_pct = 0.004  # fixed geometry for the assertion

    # 1. $10k equity, 2% risk at 0.4% stop -> notional $50k -> ~37k XRP at 1.35
    res1 = risk.calculate_dynamic_sizing(available_balance=10_000.0, current_equity=10_000.0, mark_price=1.35)
    assert 30_000.0 < res1["base_order_qty"] < 45_000.0
    assert res1["max_exposure_qty"] >= res1["base_order_qty"]

    # 2. Trend profile: low leverage cap -> far smaller notional
    risk_t = RiskEngine100x(symbol="XRPUSDT", profile="trend", target_leverage=100.0)
    res2 = risk_t.calculate_dynamic_sizing(available_balance=10_000.0, current_equity=10_000.0, mark_price=1.35)
    # margin cap = 10k * 0.25 * 5x = $12.5k notional -> ~9.2k XRP
    assert res2["base_order_qty"] < 12_000.0

    # 3. Capital too low to meet the $5 min notional
    res3 = risk.calculate_dynamic_sizing(available_balance=0.02, current_equity=0.02, mark_price=1.35)
    assert res3["base_order_qty"] == 0.0
    assert res3["max_exposure_qty"] == 0.0


def test_margin_fraction_sizing_80_percent():
    """Verify that sizing_mode='margin_fraction' with 80% allocation deploys ~80% of available wallet margin."""
    risk = RiskEngine100x(
        symbol="XRPUSDT",
        profile="scalp",
        target_leverage=100.0,
        allocation_fraction=0.80,
        sizing_mode="margin_fraction",
    )
    # With ~$6.60 wallet balance at 100x leverage on XRP @ $1.35
    res = risk.calculate_dynamic_sizing(available_balance=6.60, current_equity=6.60, mark_price=1.35, leverage=100.0)
    # 80% of $6.60 = $5.28 usable margin -> $528 buying power -> ~391.1 XRP
    assert res["usable_margin"] == 5.28
    assert res["buying_power"] == 528.0
    assert 385.0 < res["base_order_qty"] < 395.0
    assert res["base_order_qty"] == res["max_exposure_qty"]
    assert res["sizing_mode"] == "margin_fraction"


def test_dynamic_wallet_balance_scaling():
    """Verify that order quantity dynamically re-scales as wallet balance grows and shrinks."""
    risk = RiskEngine100x(
        symbol="XRPUSDT",
        profile="scalp",
        target_leverage=100.0,
        allocation_fraction=0.80,
        sizing_mode="margin_fraction",
    )
    # 1. Base case ($6.68)
    s1 = risk.calculate_dynamic_sizing(available_balance=6.68, current_equity=6.68, mark_price=1.395, leverage=100.0)
    assert round(s1["usable_margin"], 2) == 5.34
    assert 380.0 < s1["base_order_qty"] < 385.0

    # 2. Compounding account growth ($12.00)
    s2 = risk.calculate_dynamic_sizing(available_balance=12.00, current_equity=12.00, mark_price=1.395, leverage=100.0)
    assert round(s2["usable_margin"], 2) == 9.60
    assert 685.0 < s2["base_order_qty"] < 690.0

    # 3. Post-drawdown shrinkage ($4.50)
    s3 = risk.calculate_dynamic_sizing(available_balance=4.50, current_equity=4.50, mark_price=1.395, leverage=100.0)
    assert round(s3["usable_margin"], 2) == 3.60
    assert 255.0 < s3["base_order_qty"] < 260.0

    # 4. Market price movement at constant balance ($6.68 at price $1.60 vs $1.20)
    s_high_p = risk.calculate_dynamic_sizing(available_balance=6.68, current_equity=6.68, mark_price=1.60, leverage=100.0)
    s_low_p = risk.calculate_dynamic_sizing(available_balance=6.68, current_equity=6.68, mark_price=1.20, leverage=100.0)
    assert s_high_p["base_order_qty"] < s1["base_order_qty"] < s_low_p["base_order_qty"]


def test_cli_sizing_arguments():
    """Verify CLI parser options for profile, sizing-mode, allocation-pct, and risk-pct."""
    from stonkfly.cli import build_parser
    parser = build_parser()
    args = parser.parse_args(["run", "--sizing-mode", "margin_fraction", "--allocation-pct", "0.80", "--risk-pct", "0.05", "--profile", "scalp"])
    assert args.sizing_mode == "margin_fraction"
    assert args.allocation_pct == 0.80
    assert args.risk_pct == 0.05
    assert args.profile == "scalp"


def test_risk_engine_cooldown_and_completion():
    """Verify entry cooldown prevents rapid churning, while stops exit immediately."""
    risk = RiskEngine100x(symbol="XRPUSDT", profile="scalp", cooldown_seconds=60.0)
    risk.base_order_qty = 10.0
    now = 1000000.0

    # Entry order placed
    risk.record_trade_placement(now)
    assert risk.last_trade_time == now

    # 10s later, new entry is rejected by cooldown
    act_cooled = risk.evaluate("BUY", 1.3500, 1.3500, now + 10.0, features=_feats())
    assert act_cooled["action"] == "HOLD"
    assert "cooldown" in act_cooled["reason"].lower()

    # 65s later, cooldown has expired
    act_ready = risk.evaluate("BUY", 1.3500, 1.3500, now + 65.0, features=_feats())
    assert act_ready["action"] == "ENTER_LONG"

    # Trade completion updates metrics (via the unified metrics layer)
    risk.record_trade_completion(realized_pnl=0.25, duration_seconds=50.0, now=now + 115.0, fee=0.005)
    metrics = risk.get_metrics()
    assert metrics["total_trades"] == 1
    assert metrics["winning_trades"] == 1
    assert metrics["win_rate"] == "100.0%"
    assert metrics["realized_pnl"] == "+0.2450"
    assert metrics["cumulative_fees"] == "0.0050"


def test_bybit_set_trading_stop_formatting(monkeypatch):
    """Verify that set_trading_stop formats body parameters correctly for Bybit V5."""
    client = BybitDemoClient()
    captured_payload = {}

    def mock_request(method, endpoint, data=None, auth=True):
        nonlocal captured_payload
        captured_payload = {"method": method, "endpoint": endpoint, "data": data, "auth": auth}
        return {"status": "ok", "retCode": 0, "retMsg": "OK"}

    monkeypatch.setattr(client, "_request", mock_request)

    res = client.set_trading_stop(
        symbol="XRPUSDT",
        take_profit=1.3800,
        stop_loss=1.3400,
        trailing_stop=0.0050,
    )
    assert res["status"] == "ok"
    assert captured_payload["endpoint"] == "/v5/position/trading-stop"
    assert captured_payload["data"]["symbol"] == "XRPUSDT"
    assert captured_payload["data"]["takeProfit"] == "1.38"
    assert captured_payload["data"]["stopLoss"] == "1.34"
    assert captured_payload["data"]["trailingStop"] == "0.005"
    assert captured_payload["data"]["tpslMode"] == "Full"


def test_mathematical_reward_penalties():
    """Verify that the normalized reward function penalizes fee drag, churn, and adverse excursion."""
    tmp = Path(tempfile.mkdtemp())
    try:
        loop = LearningLoop(tmp, target_leverage=100.0)

        # 1. Micro-profit that loses money to fees (+0.02 gross profit, 0.15 fee -> net -0.13)
        # MUST result in negative reward and aversive stimulus (NOT reward!)
        r_micro, stim_micro, rec_micro = loop.evaluate_completed_trade(
            entry_price=1.3500,
            exit_price=1.3502,
            side="LONG",
            qty=100.0,
            duration_seconds=30.0,
            realized_pnl=0.0200,
            fee=0.1500,  # Fee exceeds gross profit
            mfe=0.03,
            mae=0.02,
            regime="NEUTRAL_CONSOLIDATION",
            current_equity=8.0,
        )
        assert r_micro < 0.0, "Fee-eroded trade must receive negative reward"
        assert stim_micro == "aversive", "Fee-eroded trade must trigger aversive stimulus"
        assert -1.0 <= r_micro <= 1.0

        # 2. Genuine winner with clean duration (>180s) and large net gain
        r_clean, stim_clean, rec_clean = loop.evaluate_completed_trade(
            entry_price=1.3500,
            exit_price=1.3650,
            side="LONG",
            qty=100.0,
            duration_seconds=300.0,
            realized_pnl=1.5000,
            fee=0.1500,
            mfe=1.60,
            mae=0.02,
            regime="STRONG_BULL_FLOW",
            current_equity=8.0,
        )
        assert r_clean > 0.25, "Clean profitable trade must receive solid positive reward"
        assert stim_clean == "reward", "Clean winning trade must trigger PAM11 reward"
        assert -1.0 <= r_clean <= 1.0

        # 3. Rolling pattern analysis tracks net win rate and fee drag
        patterns = loop.analyze_patterns()
        assert patterns["total_evaluated"] == 2
        assert patterns["win_rate"] == "50.0%"
        assert patterns["net_pnl"] > 0.0
        assert "reward_ema" in patterns
    finally:
        shutil.rmtree(tmp)


def test_continuous_optimizer_weakness_and_validation():
    """Verify ContinuousOptimizer weakness detection, backtesting, and validation gate."""
    from stonkfly.continuous_optimizer import ContinuousOptimizer

    tmp = Path(tempfile.mkdtemp())
    try:
        opt = ContinuousOptimizer(tmp)

        # Diagnose fee drag and churn from synthetic trade history
        bad_trades = [
            {"net_pnl": -0.15, "fee": 0.20, "duration_seconds": 45.0, "realized_pnl": 0.05},
            {"net_pnl": -0.10, "fee": 0.18, "duration_seconds": 60.0, "realized_pnl": 0.08},
            {"net_pnl": -0.25, "fee": 0.22, "duration_seconds": 30.0, "realized_pnl": -0.03},
        ]
        diag = opt.diagnose_weaknesses(bad_trades)
        w_types = [w["type"] for w in diag["weaknesses"]]
        assert "FEE_DRAG" in w_types or "OVERTRADING_CHURN" in w_types

        # Test validation gate
        base = {"profit_factor": 1.10, "net_pnl": 0.50, "max_drawdown_pct": 5.0, "total_trades": 10}
        
        # Degraded candidate (PF 0.80, PnL -0.20) -> REJECTED
        cand_bad = {"profit_factor": 0.80, "net_pnl": -0.20, "max_drawdown_pct": 8.0, "total_trades": 10}
        passed_bad, reason_bad = opt.validate_candidate(base, cand_bad)
        assert not passed_bad
        assert "not improving" in reason_bad or "did not exceed" in reason_bad

        # Improved candidate (PF 1.85, PnL 1.20) -> APPROVED
        cand_good = {"profit_factor": 1.85, "net_pnl": 1.20, "max_drawdown_pct": 4.0, "total_trades": 8}
        passed_good, reason_good = opt.validate_candidate(base, cand_good)
        assert passed_good
        assert reason_good is None
    finally:
        shutil.rmtree(tmp)


def test_pipeline_monitor_and_parameter_reloading():
    """Verify 12-stage PipelineMonitor execution and RiskEngine100x parameter hot-reloading."""
    from stonkfly.pipeline_monitor import PipelineMonitor
    from stonkfly.risk_engine_100x import RiskEngine100x
    from stonkfly.bybit_client import BybitDemoClient

    # 1. Parameter hot-reloading (v2: ATR multipliers + clamps + cooldown)
    risk = RiskEngine100x(symbol="XRPUSDT", profile="scalp", cooldown_seconds=180.0)
    risk.reload_parameters({"atr_tp_mult": 2.8, "cooldown_seconds": 240.0, "atr_sl_mult": 1.4})
    assert risk.atr_tp_mult == 2.8
    assert risk.cooldown_seconds == 240.0
    assert risk.atr_sl_mult == 1.4
    # Invalid/non-positive values are ignored
    risk.reload_parameters({"cooldown_seconds": -5, "atr_sl_mult": "bad"})
    assert risk.cooldown_seconds == 240.0

    # 2. BybitDemoClient closed PnL method
    client = BybitDemoClient()
    assert hasattr(client, "fetch_closed_pnl")

    # 3. 12-Stage Pipeline Tracer
    monitor = PipelineMonitor(run_dir=Path("runs/bybit_demo"))
    trace = monitor.run_full_trace()
    assert "overall_health" in trace
    assert trace["stages_total"] == 12
    assert len(trace["stages"]) == 12
    stage_names = [s["name"] for s in trace["stages"]]
    assert "Market Data" in stage_names
    assert "Signal" in stage_names
    assert "Decision" in stage_names
    assert "Risk" in stage_names
    assert "Order" in stage_names
    assert "Fill" in stage_names
    assert "Position" in stage_names
    assert "PnL" in stage_names
    assert "Reward/Dopamine" in stage_names
    assert "Training" in stage_names
    assert "Model Update" in stage_names
    assert "Monitoring" in stage_names

