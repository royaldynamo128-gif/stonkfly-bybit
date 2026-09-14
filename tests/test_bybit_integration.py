"""
tests/test_bybit_integration.py
================================
Automated tests for Bybit Demo client, safety guards, visual frame rendering,
neural decision decoding, synaptic plasticity checkpointing, and risk controls.
"""

import os
import shutil
import tempfile
from decimal import Decimal
from pathlib import Path
import numpy as np
import pytest

from pathlib import Path as _P
GRAPH_READY = (_P("data/graph.npz").exists())

from stonkfly.bybit_client import BybitDemoClient, DEMO_DOMAIN
from stonkfly.bybit_broker import BybitDemoBroker
from stonkfly.bybit_market import BybitMarket
from stonkfly.config import Settings, D
from stonkfly.ledger import Ledger
from stonkfly.neural.controller import Decoder, FlyController
from stonkfly.risk import Guard, Veto
from stonkfly.display import market_frame


def test_bybit_domain_safety_guard():
    """Verify that BybitDemoClient and BybitDemoBroker strictly reject live domains."""
    with pytest.raises(RuntimeError, match="SAFETY VIOLATION"):
        BybitDemoClient(domain="api.bybit.com")

    with pytest.raises(RuntimeError, match="SAFETY VIOLATION"):
        BybitDemoClient(domain="api-testnet.bybit.com")

    client = BybitDemoClient(domain=DEMO_DOMAIN)
    assert client.domain == DEMO_DOMAIN


def test_bybit_signature_generation():
    """Verify Bybit V5 HMAC-SHA256 signature format."""
    client = BybitDemoClient(api_key="mock_key", api_secret="mock_secret")
    sig = client._generate_signature("1700000000000", "5000", "accountType=UNIFIED")
    assert isinstance(sig, str)
    assert len(sig) == 64


def test_bybit_market_and_frame_generation():
    """Verify live Bybit market ticker, klines, and 320x180 RGB frame rendering."""
    market = BybitMarket(["BTCUSDT"])
    quotes = market.snapshot()
    assert "BTCUSDT" in quotes
    q = quotes["BTCUSDT"]
    assert q.product == "BTCUSDT"
    assert q.bid > 0
    assert q.ask >= q.bid
    assert len(market.history["BTCUSDT"]) >= 20

    # Test visual frame generation
    frame = market.get_frame("BTCUSDT", quotes)
    assert frame.shape == (180, 320, 3)
    assert frame.dtype == np.uint8


def test_decoder_logic():
    """Verify that DNp20 differential and DNpe017 gating correctly produce BUY/SELL/HOLD."""
    # Mock ids and annotation
    import pandas as pd
    ids = np.array([10162, 10059, 10527], dtype=np.int64)
    ann = pd.DataFrame({
        "type": ["DNp20", "DNp20", "DNpe017"],
        "somaSide": ["L", "R", "L"]
    })
    decoder = Decoder(ids, ann, threshold=2.0)

    # 1. HOLD when gate spikes == 0
    counts = np.array([0, 10, 0], dtype=np.int32)
    dec = decoder.decode(counts, 0.5)
    assert dec["side"] == "HOLD"

    # 2. BUY when gate spikes > 0 and Right - Left >= +2 Hz
    counts = np.array([0, 2, 1], dtype=np.int32)  # R=4Hz, L=0Hz, Diff=+4Hz
    dec = decoder.decode(counts, 0.5)
    assert dec["side"] == "BUY"

    # 3. SELL when gate spikes > 0 and Right - Left <= -2 Hz
    counts = np.array([2, 0, 1], dtype=np.int32)  # R=0Hz, L=4Hz, Diff=-4Hz
    dec = decoder.decode(counts, 0.5)
    assert dec["side"] == "SELL"


def test_emergency_stop_file():
    """Verify Guard immediately vetos orders when STOP file exists."""
    tmpdir = Path(tempfile.mkdtemp())
    try:
        s = Settings(products=("BTCUSDT",))
        led = Ledger(tmpdir / "ledger.sqlite", s, "bybit_demo")
        stop_file = tmpdir / "STOP"
        guard = Guard(s, led, stop_file)

        market = BybitMarket(["BTCUSDT"])
        quotes = market.snapshot()

        # Without STOP file, check passes
        guard.check(quotes, quotes["BTCUSDT"].timestamp)

        # Create STOP file
        stop_file.write_text("EMERGENCY_STOP\n")
        with pytest.raises(Veto, match="STOP file present"):
            guard.check(quotes, quotes["BTCUSDT"].timestamp)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.mark.skipif(not GRAPH_READY, reason="connectome not prepared (run: python -m stonkfly prepare)")
def test_plasticity_checkpoint_recovery():
    """Verify that FlyController memory checkpoint saves and restores faithfully."""
    tmpdir = Path(tempfile.mkdtemp())
    try:
        s = Settings(products=("BTCUSDT",))
        fc1 = FlyController(s)
        frame = np.zeros((180, 320, 3), dtype=np.uint8)

        # Trigger reward stimulus
        res1 = fc1.observe(frame, "reward")
        assert res1["reward_spikes"] > 0

        # Save checkpoint
        cp_path = tmpdir / "brain-test.npz"
        fc1.save(cp_path)
        assert cp_path.exists()

        # Restore into fresh controller
        fc2 = FlyController(s)
        fc2.restore(cp_path)

        # Check synaptic weights match
        assert np.array_equal(fc1.brain.weight, fc2.brain.weight)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
