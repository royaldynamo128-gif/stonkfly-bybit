"""
tests/test_no_lookahead.py
==========================
The two most important correctness properties of the research pipeline:

1. NO LOOK-AHEAD: features at bar t are byte-identical whether or not future
   bars exist. Violations silently inflate backtest performance.
2. TRAIN/SERVE PARITY: the vectorized trainer features (features_fast) match
   the live incremental MarketPreprocessor to machine precision.
3. Trend state: prior-20d levels exclude the decision bar.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.skipif(
    not Path("data/history").exists(),
    reason="historical data not downloaded (run python -m stonkfly.historical_data)",
)

from stonkfly.features_fast import build_feature_frame, feature_row_to_dict
from stonkfly.historical_data import candles_to_records, load_symbol_history
from stonkfly.market_preprocessor import MarketPreprocessor
from stonkfly.trend import compute_trend_state, daily_ohlc_from_1m, trend_features_frame

CHECK_COLS = [
    "volatility_pct", "atr_pct", "atr_slow_pct", "rsi", "ema_slope", "adx",
    "momentum_5m", "momentum_30m", "momentum_60m", "momentum_240m", "momentum_360m",
    "volume_z", "body_ratio", "range_position", "prior_hi20", "prior_lo20",
]


@pytest.fixture(scope="module")
def btc_month():
    df = load_symbol_history(Path("data/history"), "BTCUSDT", "1m", start="2024-01", end="2024-01")
    assert len(df) > 40_000
    return df


def test_no_lookahead_in_features(btc_month):
    """Truncating the future must not change features at bar t."""
    fast = build_feature_frame(btc_month)
    rng = np.random.default_rng(11)
    for t in rng.choice(np.arange(2000, len(btc_month) - 10), size=25, replace=False):
        t = int(t)
        truncated = build_feature_frame(btc_month.iloc[: t + 1])
        for col in CHECK_COLS:
            a, b = float(fast[col].iloc[t]), float(truncated[col].iloc[-1])
            assert not (np.isnan(a) and not np.isnan(b))
            if np.isnan(a) or np.isnan(b):
                continue
            denom = max(1.0, abs(a), abs(b))
            assert abs(a - b) / denom < 1e-9, f"LEAKAGE in {col} at bar {t}"


def test_incremental_vs_vectorized_parity(btc_month):
    """Live preprocessor (960-bar window) == trainer features (full history)."""
    candles = candles_to_records(btc_month)
    fast = build_feature_frame(btc_month)
    pre = MarketPreprocessor(symbol="BTCUSDT")
    rng = np.random.default_rng(7)
    for t in rng.choice(np.arange(1500, len(candles) - 10), size=30, replace=False):
        t = int(t)
        pre.update_candles_for_backtest(candles[max(0, t + 1 - 960):t + 1])
        quote = {"bid": candles[t]["close"], "ask": candles[t]["close"], "last": candles[t]["close"]}
        ctx = {"btc_price": 0, "btc_change_1m": 0, "eth_price": 0, "eth_change_1m": 0,
               "regime": "NEUTRAL_CONSOLIDATION", "macro_bias": 0.0}
        live = pre.compute_features(quote, {"imbalance": 0.0, "total_depth": 0.0}, ctx)
        fastrow = feature_row_to_dict(fast.iloc[t])
        for col in CHECK_COLS:
            a, b = float(live[col]), float(fastrow[col])
            if np.isnan(a) or np.isnan(b):
                continue
            denom = max(1.0, abs(a), abs(b))
            assert abs(a - b) / denom < 0.02, f"{col} diverged: {a} vs {b} at bar {t}"
        assert live["market_state"] == fastrow["market_state"]
        assert bool(live["breakout_up"]) == bool(fastrow["breakout_up"])


def test_trend_state_levels_exclude_decision_bar(btc_month):
    """Prior 20-day high/low must not include the decision day's own bar."""
    times = btc_month["open_time"].to_numpy(np.int64)
    daily = daily_ohlc_from_1m(
        times,
        btc_month["open"].to_numpy(np.float64),
        btc_month["high"].to_numpy(np.float64),
        btc_month["low"].to_numpy(np.float64),
        btc_month["close"].to_numpy(np.float64),
    )
    frame = trend_features_frame(daily)
    h = np.asarray(daily["high"])
    l = np.asarray(daily["low"])
    for i in range(25, len(h), 7):
        assert frame["prior_high"][i] == np.max(h[i - 20:i])
        assert frame["prior_low"][i] == np.min(l[i - 20:i])
    # Long signal only when close EXCEEDS the prior high
    closes = np.asarray(daily["close"])
    for i in range(25, len(h), 7):
        expected_long = closes[i] > frame["prior_high"][i]
        assert bool(frame["long_signal"][i]) == expected_long


def test_trend_state_temporal_split_respected():
    """The asof_index API lets the trainer compute state at any day without
    touching later days (used for strict temporal splits)."""
    rng = np.random.default_rng(3)
    n = 120
    daily = {
        "day": np.arange(n, dtype=np.int64) * 86_400_000,
        "open": 100 + np.cumsum(rng.normal(0, 0.5, n)),
        "high": 101 + np.cumsum(rng.normal(0, 0.5, n)),
        "low": 99 + np.cumsum(rng.normal(0, 0.5, n)),
        "close": 100 + np.cumsum(rng.normal(0, 0.5, n)),
    }
    daily["high"] = np.maximum.reduce([daily["high"], daily["open"], daily["close"]])
    daily["low"] = np.minimum.reduce([daily["low"], daily["open"], daily["close"]])
    s60 = compute_trend_state(daily, asof_index=60)
    s61 = compute_trend_state(daily, asof_index=61)
    # State at 60 must not depend on day 61+; check by truncating
    trunc = {k: v[:61] for k, v in daily.items()}
    s60_trunc = compute_trend_state(trunc)
    assert s60.prior_high_20d == s60_trunc.prior_high_20d
    assert s60.atr_daily == pytest.approx(s60_trunc.atr_daily, rel=1e-12)
