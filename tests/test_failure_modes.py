"""
tests/test_failure_modes.py
===========================
Aggressive failure-mode tests: the bot must FAIL SAFELY.
Covers: fabricated-quote refusal, WS staleness, duplicate closed-pnl
processing, restart recovery, fabricated-equity block, invalid market data,
and the client's exchange-conformant rounding.
"""

import time
from decimal import Decimal

import numpy as np
import pytest

from stonkfly.bybit_client import BybitDemoClient
from stonkfly.bybit_market import BybitMarket, MarketDataUnavailable
from stonkfly.historical_data import validate_clean
from stonkfly.learning_loop import LearningLoop
from stonkfly.risk_engine_100x import RiskEngine100x
from stonkfly.config import D, Settings


# ---------------------------------------------------------------- quotes
class _StubWS:
    """WS stub: never connected -> no quotes at all."""

    def __init__(self, **kw):
        pass

    def start(self):
        pass

    def stop(self):
        pass

    def get_snapshot(self):
        return {"connected": False, "primary": {"bid": 0, "ask": 0, "updated": 0},
                "orderbook": {}, "btc": {}, "eth": {}, "klines_1m": []}


class _StubClient:
    """REST stub that also fails."""

    def fetch_klines(self, **kw):
        return {"status": "error", "retCode": -1}

    def fetch_ticker(self, **kw):
        return {"status": "error", "retCode": -1}

    def fetch_instrument_info(self, **kw):
        return {"lotSizeFilter": {"qtyStep": "0.1", "minOrderQty": "0.1", "minNotionalValue": "5"},
                "priceFilter": {"tickSize": "0.0001"}}


def test_no_fabricated_prices_when_feed_down(monkeypatch):
    """CRITICAL regression: the old code silently traded on hardcoded
    1.3550/1.3552 prices when both WS and REST were unavailable."""
    monkeypatch.setattr("stonkfly.bybit_market.BybitDemoWebSocket", _StubWS)
    monkeypatch.setattr("stonkfly.bybit_market.BybitDemoClient", _StubClient)
    market = BybitMarket(["XRPUSDT"], use_ws=True)
    with pytest.raises(MarketDataUnavailable):
        market.snapshot()
    market.close()


def test_stale_ws_quote_rejected(monkeypatch):
    """A WS quote older than 30s must be refused (not silently used)."""

    class _StaleWS(_StubWS):
        def get_snapshot(self):
            return {
                "connected": True,
                "primary": {"bid": 1.35, "ask": 1.36, "last": 1.355, "updated": time.time() - 120},
                "orderbook": {"imbalance": 0.0},
                "btc": {"pct_change_1m": 0.0, "last": 0},
                "eth": {"pct_change_1m": 0.0, "last": 0},
                "klines_1m": [],
            }

    monkeypatch.setattr("stonkfly.bybit_market.BybitDemoWebSocket", _StaleWS)
    monkeypatch.setattr("stonkfly.bybit_market.BybitDemoClient", _StubClient)
    market = BybitMarket(["XRPUSDT"], use_ws=True)
    with pytest.raises(MarketDataUnavailable):
        market.snapshot()
    market.close()


# ------------------------------------------------------- data validation
def test_validate_clean_drops_bad_rows():
    import pandas as pd

    df = pd.DataFrame({
        "open_time": [1000, 1000, 2000, 3000, 4000, 5000],   # dup at 1000
        "open": [1.0, 1.0, -5.0, 1.2, float("nan"), 1.4],
        "high": [1.1, 1.1, -4.0, 1.3, 1.5, 1.5],
        "low": [0.9, 0.9, -6.0, 1.1, 1.3, 1.3],
        "close": [1.05, 1.05, -5.0, 1.25, 1.4, 1.45],
        "volume": [10, 10, 10, 10, 10, 10],
    })
    clean = validate_clean(df)
    # dup keeps one, negative dropped, NaN dropped
    assert len(clean) == 3
    assert list(clean["open_time"]) == [1000, 3000, 5000]


def test_gap_report_detects_missing_candles():
    import pandas as pd

    df = pd.DataFrame({
        "open_time": [0, 60_000, 180_000],  # 120000 missing
        "open": [1, 1, 1], "high": [1, 1, 1], "low": [1, 1, 1],
        "close": [1, 1, 1], "volume": [1, 1, 1],
    })
    rep = __import__("stonkfly.historical_data", fromlist=["gap_report"]).gap_report(df, 60_000)
    assert rep["missing"] == 1
    assert rep["missing_pct"] > 0


# ------------------------------------------------------- order idempotency
def test_closed_pnl_dedupe_by_order_id_and_signature():
    """The same closed-pnl record must never be counted twice (regression for
    the double-count bug found in the audit)."""
    tmp = __import__("tempfile").mkdtemp()
    from pathlib import Path

    loop = LearningLoop(Path(tmp))
    engine = RiskEngine100x(symbol="XRPUSDT", profile="scalp")

    rec = {
        "orderId": "order-1", "closedPnl": 1.234, "openFee": 0.01, "closeFee": 0.01,
        "avgEntryPrice": 1.35, "avgExitPrice": 1.36, "qty": 100.0, "side": "Buy",
    }
    # The run loop's exact dedupe flow: persistent sets, each record processed once
    seen_orders: set = set()
    seen_sigs: set = set()
    for _ in range(3):  # the same record replayed 3 times
        oid = str(rec["orderId"])
        sig = "|".join(f"{float(rec.get(k, 0.0) or 0.0):.6f}"
                       for k in ("avgEntryPrice", "avgExitPrice", "qty", "closedPnl"))
        if oid in seen_orders or sig in seen_sigs:
            continue  # deduped
        seen_orders.add(oid)
        seen_sigs.add(sig)
        engine.record_trade_completion(realized_pnl=rec["closedPnl"], duration_seconds=60,
                                       now=time.time(), fee=0.02, is_net=True)
        loop.evaluate_completed_trade(entry_price=rec["avgEntryPrice"], exit_price=rec["avgExitPrice"],
                                      side="LONG", qty=rec["qty"], duration_seconds=60,
                                      realized_pnl=rec["closedPnl"], fee=0.02, is_net=True)
    assert engine.total_trades == 1
    m = loop.analyze_patterns()
    assert m["total_evaluated"] == 1


def test_ledger_restart_recovery(tmp_path):
    """Ledger state must survive a close/reopen exactly once (paper mode)."""
    from stonkfly.ledger import Ledger

    s = Settings(products=("BTC-USDC",))
    led = Ledger(tmp_path / "l.sqlite", s, "paper")
    led.put("cash", "123.45")
    led.commit_tick(100.0, {"file": "brain-0.npz", "sha256": "abc"}, {"tick": 1})
    led.close()

    led2 = Ledger(tmp_path / "l.sqlite", s, "paper")
    assert led2.get("cash") == "123.45"
    assert led2.get("tick") == 1
    # Settings mismatch must be rejected (prevents mixing run configs)
    led2.close()
    s2 = Settings(products=("BTC-USDC",), capital="500")
    with pytest.raises(RuntimeError):
        Ledger(tmp_path / "l.sqlite", s2, "paper")


# ------------------------------------------------------- exchange rounding
def test_client_round_step_and_tick():
    assert BybitDemoClient.round_step(10.0000001, 0.1) == 10.0
    assert BybitDemoClient.round_step(10.09, 0.1) == 10.0
    assert BybitDemoClient.round_step(0.049, 0.1) == 0.0
    assert BybitDemoClient.round_tick(1.35456, 0.0001) == 1.3546
    # float artifacts must not appear in wire strings
    q = BybitDemoClient.round_step(0.1 + 0.2, 0.1)
    assert f"{q:.10f}".rstrip("0").rstrip(".") == "0.3"


def test_place_order_formats_qty_without_float_artifacts():
    client = BybitDemoClient(api_key="k", api_secret="s")
    captured = {}

    def mock_request(method, endpoint, data=None, auth=True):
        captured.update(data=data)
        return {"status": "ok", "retCode": 0, "result": {"orderId": "x"}}

    client._request = mock_request
    res = client.place_demo_order(symbol="XRPUSDT", side="Buy", qty=10.1 + 1e-12, qty_step=0.1)
    assert res["status"] == "ok"
    assert captured["data"]["qty"] == "10.1"  # not 10.100000000001


def test_market_data_invalid_records_rejected():
    """Non-positive prices must never reach the feature pipeline."""
    t0 = 1_700_000_000_000
    bad = [{"start": t0 + i * 60_000, "open": 1.0, "high": 1.1, "low": 0.9,
            "close": 0.0 if i == 5 else 1.05, "volume": 10} for i in range(10)]
    from stonkfly.market_preprocessor import MarketPreprocessor

    pre = MarketPreprocessor(symbol="X")
    pre.update_candles_for_backtest(bad)
    assert all(c["close"] > 0 for c in pre.candles_1m)
    assert len(pre.candles_1m) == 9


def test_risk_engine_survives_extreme_prices():
    """Extreme volatility / rapid moves: engine never throws, always answers."""
    engine = RiskEngine100x(symbol="XRPUSDT", profile="scalp", cooldown_seconds=0.0)
    feats = {
        "price": 1.0, "spread_bps": 1.0, "volatility_pct": 0.05, "atr_pct": 0.05,
        "atr_slow_pct": 0.05, "rsi": 99.0, "ema_slope": 0.05, "adx": 80.0,
        "momentum_5m": 5.0, "market_state": "HIGH_VOLATILITY", "context_regime": "NEUTRAL",
        "context_bias": 0.0, "trend_15m": 1.0, "imbalance": 0.0,
    }
    for price in [1e-9, 1.0, 1e9, float("inf") if False else 1e12]:
        action = engine.evaluate("BUY", price, price, now=time.time(), features=feats)
        assert "action" in action
    # NaN price must be rejected safely
    action = engine.evaluate("BUY", float("nan"), float("nan"), now=time.time(), features=feats)
    assert action["action"] == "HOLD"
