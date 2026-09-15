"""
tests/test_signal_conflict.py
=============================
LONG/SHORT signal-conflict handling: an opposite 20d breakout that fires while
a position is open must (1) exit the position via SIGNAL_FLIP at that day's
close and (2) allow the opposite side to enter at the next day's open.

Empirical note (real data, 4 symbols x 2021-2024, 168 trades): SIGNAL_FLIP
never occurs organically with Donchian-20d / 3xATR stop / 14d hold geometry —
the hard stop always sits between the entry and the opposite breakout level,
so a reversal crossing the prior 20d low triggers the stop first. The flip
path is therefore validated on a constructed conflict scenario below (the
mechanism must still be correct; reality just rarely routes through it).
"""

import numpy as np
import pytest

from stonkfly.trend_backtest import TrendBacktestConfig, TrendBacktester

DAY_MIN = 1440
T0 = 19_676 * 86_400_000   # UTC-midnight aligned so synthetic 1440-bar blocks == engine days


def _day_bars(day, open_, high, low, close):
    """1m bars for one day: simple open -> close path touching high/low."""
    n = DAY_MIN
    # waypoint path: open -> high -> low -> close (guarantees OHLC extremes)
    wp = [open_, high, low, close]
    per = n // (len(wp) - 1)
    vals = []
    for i in range(len(wp) - 1):
        seg = np.linspace(wp[i], wp[i + 1], per, endpoint=False)
        vals.extend(seg)
    vals.extend([close] * (n - len(vals)))
    vals = np.clip(vals, min(low, open_, close) - 1e-9, max(high, open_, close) + 1e-9)
    opens = np.r_[vals[0], vals[:-1]]
    highs = np.maximum(opens, vals)
    lows = np.minimum(opens, vals)
    t0 = T0 + day * DAY_MIN * 60_000
    return t0, opens, highs, lows, vals


def _build_candles():
    """Constructed conflict scenario:
    days 0-29   oscillating band 97-100 (ATR ~3 -> stop_frac ~9%, stop ~92)
    day 30      close 101  -> LONG breakout signal
    days 31-38  drift 99.5-101.5 (position open, stop 92 untouched)
    day 39      close 96.5, low 96.4 -> SHORT breakout (prior 20d low = 97)
                while LONG position still open  ==> SIGNAL_FLIP conflict
    days 40-48  drift up to 98 (no new signals)
    """
    days = []
    for d in range(30):
        if d % 2 == 0:
            days.append((98.0, 100.0, 97.0, 99.5))
        else:
            days.append((99.5, 100.0, 97.0, 98.0))
    days.append((99.5, 101.3, 99.3, 101.0))          # day 30: LONG signal
    for d in range(31, 39):
        days.append((100.8, 101.4, 99.6, 100.6))     # hold zone
    days.append((100.5, 100.7, 96.4, 96.5))          # day 39: SHORT signal (conflict)
    for d in range(40, 49):
        days.append((96.6, 98.2, 96.5, 97.9))        # aftermath drift
    starts, opens, highs, lows, closes = [], [], [], [], []
    for d, (o, h, l, c) in enumerate(days):
        t0, o_, h_, l_, c_ = _day_bars(d, o, h, l, c)
        starts.extend(t0 + i * 60_000 for i in range(DAY_MIN))
        opens.extend(o_); highs.extend(h_); lows.extend(l_); closes.extend(c_)
    return {
        "start": np.array(starts, dtype=np.int64),
        "open": np.array(opens), "high": np.array(highs),
        "low": np.array(lows), "close": np.array(closes),
    }


def test_opposite_breakout_conflict_triggers_flip_exit_and_reversal_entry():
    arrays = _build_candles()
    # reentry_cooldown_days=-1 disables the same-day-decision cooldown clause
    # (documented in TrendBacktestConfig): with cooldown >= 0 the reversal entry
    # decided on the flip day itself is blocked, and in this scenario no second
    # SHORT signal fires, so no reversal trade would exist.
    bt = TrendBacktester(None, TrendBacktestConfig(reentry_cooldown_days=-1),
                         symbol="SYN", arrays=arrays)
    m = bt.run()
    trades = bt.trades
    assert len(trades) >= 2, f"expected >=2 trades, got {len(trades)}"
    first, second = trades[0], trades[1]
    # first trade: LONG entered after the day-30 breakout
    assert first["side"] == "LONG"
    assert first["reason"] == "SIGNAL_FLIP", (
        f"opposite breakout while holding must flip-exit, got {first['reason']}")
    # exit at day 39's close (the SHORT signal day)
    assert first["exit_index"] < (40 * DAY_MIN)
    # second trade: SHORT entered at day 40's open, right after the flip
    assert second["side"] == "SHORT"
    assert second["entry_index"] >= (40 * DAY_MIN) - 5
    # the engine must not have been locked up by the conflict
    assert m["total_trades"] >= 2
    # accounting stays sane
    assert m["final_equity"] > 0


def test_flip_day_reversal_blocked_by_same_day_cooldown_clause():
    """Documents the exact cooldown semantics: with cooldown=0 the reversal
    entry DECIDED on the flip day is still blocked ((d - exit_day) <= 0).
    The rejection must be RECORDED (not silently dropped)."""
    arrays = _build_candles()
    m = TrendBacktester(None, TrendBacktestConfig(reentry_cooldown_days=0),
                        symbol="SYN", arrays=arrays).run()
    assert m["total_trades"] == 1
    assert m["rejections"]["SHORT"].get("REENTRY_COOLDOWN", 0) == 1


def test_no_conflict_lockup_when_direction_restricted():
    """The same conflict scenario with short_only: the LONG entry is blocked
    (DIRECTION_DISABLED) and the later SHORT entry still executes."""
    arrays = _build_candles()
    m = TrendBacktester(None, TrendBacktestConfig(allowed_directions="short_only",
                                                  reentry_cooldown_days=-1),
                        symbol="SYN", arrays=arrays).run()
    assert m["direction_stats"]["LONG"]["trades"] == 0
    assert m["direction_stats"]["SHORT"]["trades"] >= 1
    assert m["rejections"]["LONG"].get("DIRECTION_DISABLED", 0) >= 1
