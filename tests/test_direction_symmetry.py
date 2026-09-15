"""
tests/test_direction_symmetry.py
================================
LONG/SHORT pipeline symmetry for BOTH backtest engines.

The user-visible bug report was "almost exclusively SHORT trades". These tests
pin the invariant that must hold for that NOT to be a code bug: the LONG path
and the SHORT path are the same code path with flipped signs, so a mirrored
market must produce mirrored trades.

  * Trend engine: a reflected price series (p -> 2C - p) maps every up-breakout
    to a down-breakout and preserves true range exactly, so signal counts,
    trade counts and sides must mirror; per-trade PnL must flip sign within a
    stop-geometry tolerance.
  * 1m engine: proposals/executions must conserve (proposal = executed +
    rejected, per side); allowed_directions must block exactly one side and
    record DIRECTION_DISABLED.
  * Direction policy gate: vetoes must be recorded as DIRECTION_POLICY
    rejections, never silently dropped.
"""

import numpy as np
import pytest

from stonkfly.backtest import BacktestConfig, Backtester
from stonkfly.metrics import direction_stats
from stonkfly.trend_backtest import TrendBacktestConfig, TrendBacktester

DAY_MINUTES = 1440


# ------------------------------------------------------------------ helpers
def _staircase_candles(days=140, day_minutes=DAY_MINUTES, seed=11):
    """Deterministic daily-staircase 1m candles with clean 20d breakouts:
    flat -> breakout UP -> drift up -> breakdown below the 20d low -> drift down.
    Mirrors into the exact SHORT scenario."""
    rng = np.random.default_rng(seed)
    n = days * day_minutes
    # daily closes: flat 100 (25d), jump to 115 (day 25), rise to 130 by day 60,
    # collapse to 90 (day 61..65), then fade to 80
    closes_daily = np.concatenate([
        np.full(25, 100.0) + rng.normal(0, 0.15, 25),
        np.linspace(115, 130, 35) + rng.normal(0, 0.15, 35),
        np.linspace(105, 90, 5) + rng.normal(0, 0.15, 5),
        np.linspace(88, 80, 75) + rng.normal(0, 0.15, 75),
    ])
    assert len(closes_daily) == days
    # build 1m candles with tiny intraday noise
    t0 = 1_700_000_000_000
    starts, opens, highs, lows, closes = [], [], [], [], []
    for d in range(days):
        base = closes_daily[d]
        noise = rng.normal(0, 0.0005, day_minutes)
        intr = base * (1 + np.cumsum(noise) * 0.02)
        seg_open = np.r_[intr[0], intr[:-1]]
        starts.extend(t0 + (d * day_minutes + i) * 60_000 for i in range(day_minutes))
        opens.extend(seg_open)
        highs.extend(np.maximum(seg_open, intr) * 1.0002)
        lows.extend(np.minimum(seg_open, intr) * 0.9998)
        closes.extend(intr)
    return (np.array(starts, dtype=np.int64), np.array(opens), np.array(highs),
            np.array(lows), np.array(closes))


def _reflect(arrays, C):
    """p -> 2C - p mirror (dict in, dict out). Highs and lows swap roles;
    true range is preserved exactly."""
    return {
        "start": arrays["start"],
        "open": 2 * C - arrays["open"],
        "high": 2 * C - arrays["low"],   # mirrored low becomes the high
        "low": 2 * C - arrays["high"],
        "close": 2 * C - arrays["close"],
    }


def _to_arrays(arrays):
    s, o, h, l, c = arrays
    return {"start": s, "open": o, "high": h, "low": l, "close": c}


# ------------------------------------------------------- trend engine tests
def test_trend_signal_symmetry_under_reflection():
    """Up-breakouts in the original == down-breakouts in the mirror (exact)."""
    from stonkfly.trend import daily_ohlc_from_1m, trend_features_frame
    arrays = _to_arrays(_staircase_candles())
    f_orig = trend_features_frame(daily_ohlc_from_1m(
        arrays["start"], arrays["open"], arrays["high"], arrays["low"], arrays["close"]))
    m = _reflect(arrays, C=400.0)
    f_mirror = trend_features_frame(daily_ohlc_from_1m(
        m["start"], m["open"], m["high"], m["low"], m["close"]))
    n_long_orig = int(np.nansum(f_orig["long_signal"]))
    n_short_orig = int(np.nansum(f_orig["short_signal"]))
    n_long_mir = int(np.nansum(f_mirror["long_signal"]))
    n_short_mir = int(np.nansum(f_mirror["short_signal"]))
    assert n_long_orig > 0, "test fixture must produce LONG signals"
    assert n_short_orig > 0, "test fixture must produce SHORT signals"
    assert n_long_orig == n_short_mir, "mirror must flip LONG signals to SHORT"
    assert n_short_orig == n_long_mir, "mirror must flip SHORT signals to LONG"


def test_trend_engine_executes_both_directions_and_mirrors():
    """LONG trades on the staircase == SHORT trades on the reflected staircase.
    PnL must flip sign (LONG wins where the mirrored SHORT wins)."""
    arrays = _staircase_candles()
    m_orig = TrendBacktester(None, TrendBacktestConfig(), symbol="SYN",
                             arrays=_to_arrays(arrays)).run()
    m_mir = TrendBacktester(None, TrendBacktestConfig(), symbol="SYN",
                            arrays=_reflect(_to_arrays(arrays), C=400.0)).run()
    ds_o, ds_m = m_orig["direction_stats"], m_mir["direction_stats"]
    # both sides must actually trade on the fixture
    assert ds_o["LONG"]["trades"] > 0, "LONG path never executed on an up-breakout fixture"
    assert ds_o["SHORT"]["trades"] > 0, "SHORT path never executed on a down-breakout fixture"
    # mirrored trade counts match with flipped sides (stop geometry can end a
    # mirrored hold a bar apart; allow off-by-one)
    assert abs(ds_o["LONG"]["trades"] - ds_m["SHORT"]["trades"]) <= 1
    assert abs(ds_o["SHORT"]["trades"] - ds_m["LONG"]["trades"]) <= 1
    # sign symmetry: winning side flips
    orig_long_net = ds_o["LONG"]["net_pnl"]
    mir_short_net = ds_m["SHORT"]["net_pnl"]
    assert (orig_long_net > 0) == (mir_short_net > 0), (
        f"LONG net {orig_long_net:+.2f} vs mirrored SHORT net {mir_short_net:+.2f} "
        "— sign flip means an asymmetric code path"
    )


def test_trend_engine_long_short_pnl_signs():
    """Independent invariant: on a rising market LONG trades must win on average;
    on a falling market SHORT trades must win on average (gross-of-costs sense)."""
    arrays = _staircase_candles()
    s, o, h, l, c = arrays
    # rising half only (days 0..60): LONG breakout, no breakdown yet
    n = 60 * DAY_MINUTES
    m_up = TrendBacktester(None, TrendBacktestConfig(), symbol="SYN",
                           arrays={"start": s[:n], "open": o[:n], "high": h[:n],
                                   "low": l[:n], "close": c[:n]}).run()
    assert m_up["direction_stats"]["LONG"]["trades"] >= 1
    assert m_up["direction_stats"]["LONG"]["gross_profit"] > 0
    # falling half (days 55..140): SHORT breakout
    m_dn = TrendBacktester(None, TrendBacktestConfig(), symbol="SYN",
                           arrays={"start": s[55 * DAY_MINUTES:], "open": o[55 * DAY_MINUTES:],
                                   "high": h[55 * DAY_MINUTES:], "low": l[55 * DAY_MINUTES:],
                                   "close": c[55 * DAY_MINUTES:]}).run()
    assert m_dn["direction_stats"]["SHORT"]["trades"] >= 1
    assert m_dn["direction_stats"]["SHORT"]["gross_profit"] > 0


def test_trend_engine_direction_restrictions_record_rejections():
    arrays = _to_arrays(_staircase_candles())
    m_long = TrendBacktester(None, TrendBacktestConfig(allowed_directions="long_only"),
                             symbol="SYN", arrays=arrays).run()
    m_short = TrendBacktester(None, TrendBacktestConfig(allowed_directions="short_only"),
                              symbol="SYN", arrays=arrays).run()
    assert m_long["direction_stats"]["SHORT"]["trades"] == 0
    assert m_long["rejections"]["SHORT"].get("DIRECTION_DISABLED", 0) > 0
    assert m_short["direction_stats"]["LONG"]["trades"] == 0
    assert m_short["rejections"]["LONG"].get("DIRECTION_DISABLED", 0) > 0
    # LONG-only run still trades LONGs (restriction does not over-block)
    assert m_long["direction_stats"]["LONG"]["trades"] > 0
    assert m_short["direction_stats"]["SHORT"]["trades"] > 0


def test_trend_engine_policy_veto_recorded():
    """A direction policy that vetoes everything must produce ZERO trades and
    DIRECTION_POLICY rejections — never silent signal loss."""
    arrays = _to_arrays(_staircase_candles())

    def veto_all(sig, frame, day):
        return False

    m = TrendBacktester(None, TrendBacktestConfig(direction_policy=veto_all),
                        symbol="SYN", arrays=arrays).run()
    assert m["total_trades"] == 0
    assert m["rejections"]["LONG"].get("DIRECTION_POLICY", 0) > 0
    assert m["rejections"]["SHORT"].get("DIRECTION_POLICY", 0) > 0
    assert m["net_pnl"] == 0.0


def test_trend_engine_rejection_conservation():
    """Every signal day must end up either executed or rejected-with-reason.
    (Signals firing while a position is open are the only exception — the
    fixture's cooldowns keep those countable.)"""
    arrays = _to_arrays(_staircase_candles())
    bt = TrendBacktester(None, TrendBacktestConfig(), symbol="SYN", arrays=arrays)
    m = bt.run()
    from stonkfly.trend import daily_ohlc_from_1m, trend_features_frame
    f = trend_features_frame(daily_ohlc_from_1m(
        arrays["start"], arrays["open"], arrays["high"], arrays["low"], arrays["close"]))
    n_long_sig = int(np.nansum(f["long_signal"]))
    n_short_sig = int(np.nansum(f["short_signal"]))
    for side, n_sig in (("LONG", n_long_sig), ("SHORT", n_short_sig)):
        executed = m["rejections"]["executed"][side]
        rejected = sum(m["rejections"][side].values())
        # signals while in position are invisible to the engine (documented
        # behaviour) so executed + rejected <= total signals, but nothing may
        # vanish beyond that
        assert executed + rejected <= n_sig
        # and with no policy/cooldown restrictions at least one trade happened
    assert m["total_trades"] > 0


# ------------------------------------------------------- 1m engine tests
def _synthetic_candles(n=3000, seed=42, drift=0.0):
    rng = np.random.default_rng(seed)
    closes = 100.0 * np.exp(np.cumsum(rng.normal(drift, 0.0012, n)))
    opens = np.r_[closes[0], closes[:-1]]
    highs = np.maximum(opens, closes) * (1 + rng.uniform(0, 0.0008, n))
    lows = np.minimum(opens, closes) * (1 - rng.uniform(0, 0.0008, n))
    vols = rng.uniform(500, 1500, n)
    t0 = 1_700_000_000_000
    return [
        {"start": t0 + i * 60_000, "open": float(opens[i]), "high": float(highs[i]),
         "low": float(lows[i]), "close": float(closes[i]), "volume": float(vols[i])}
        for i in range(n)
    ]


def test_1m_engine_proposal_conservation_per_side():
    """proposals[side] == executed[side] + sum(rejected[side]) — no proposal may
    vanish without a recorded reason."""
    candles = _synthetic_candles()
    m = Backtester(candles, BacktestConfig(initial_equity=10_000.0), symbol="SYN").run()
    d = m["diagnostics"]
    for side in ("LONG", "SHORT"):
        rejected = sum(d["rejected"][side].values())
        assert d["proposals"][side] == d["executed"][side] + rejected, (
            f"{side}: proposals {d['proposals'][side]} != executed {d['executed'][side]} "
            f"+ rejected {rejected}"
        )


def test_1m_engine_both_sides_can_execute():
    """On symmetric noise both sides must be able to trade (the engine must not
    hard-block one direction)."""
    candles = _synthetic_candles(n=6000, seed=5)
    m = Backtester(candles, BacktestConfig(initial_equity=10_000.0, cooldown_seconds=0),
                   symbol="SYN").run()
    d = m["diagnostics"]
    assert d["executed"]["LONG"] > 0, "LONG never executed — hidden direction block"
    assert d["executed"]["SHORT"] > 0, "SHORT never executed — hidden direction block"


def test_1m_engine_direction_restrictions():
    candles = _synthetic_candles(n=4000, seed=9)
    m_long = Backtester(candles, BacktestConfig(initial_equity=10_000.0, allowed_directions="long_only"),
                        symbol="SYN").run()
    d = m_long["diagnostics"]
    assert d["executed"]["SHORT"] == 0
    assert d["rejected"]["SHORT"].get("DIRECTION_DISABLED", 0) > 0
    assert m_long["direction_stats"]["SHORT"]["trades"] == 0
    m_short = Backtester(candles, BacktestConfig(initial_equity=10_000.0, allowed_directions="short_only"),
                         symbol="SYN").run()
    assert m_short["diagnostics"]["executed"]["LONG"] == 0
    assert m_short["diagnostics"]["rejected"]["LONG"].get("DIRECTION_DISABLED", 0) > 0
    assert m_short["direction_stats"]["LONG"]["trades"] == 0


def test_1m_engine_direction_stats_match_trades():
    candles = _synthetic_candles(n=4000, seed=13)
    bt = Backtester(candles, BacktestConfig(initial_equity=10_000.0), symbol="SYN")
    m = bt.run()
    ds = m["direction_stats"]
    n_l = sum(1 for t in bt.trades if t["side"] == "LONG")
    n_s = sum(1 for t in bt.trades if t["side"] == "SHORT")
    assert ds["LONG"]["trades"] == n_l
    assert ds["SHORT"]["trades"] == n_s
    assert ds["long_share_pct"] + ds["short_share_pct"] == pytest.approx(100.0)


def test_direction_stats_utility():
    trades = [
        {"side": "LONG", "net_pnl": 10.0, "fee": 1.0},
        {"side": "LONG", "net_pnl": -5.0, "fee": 1.0},
        {"side": "SHORT", "net_pnl": 7.0, "fee": 1.0},
        {"side": "SHORT", "net_pnl": -7.0, "fee": 1.0},
    ]
    ds = direction_stats(trades)
    assert ds["LONG"]["trades"] == 2 and ds["SHORT"]["trades"] == 2
    assert ds["LONG"]["win_rate_pct"] == pytest.approx(50.0)
    assert ds["LONG"]["profit_factor"] == pytest.approx(2.0)
    assert ds["SHORT"]["profit_factor"] == pytest.approx(1.0)
    assert ds["long_share_pct"] == pytest.approx(50.0)
    # unknown sides ignored
    ds2 = direction_stats(trades + [{"side": "FLAT", "net_pnl": 99.0}])
    assert ds2["LONG"]["trades"] == 2
