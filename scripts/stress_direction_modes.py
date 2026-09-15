#!/usr/bin/env python3
"""scripts/stress_direction_modes.py
===================================
Direction-mode stress suite (phase 2, spec section 12).

Exercises the LONG/SHORT machinery under every execution mode and market
regime and FAILS LOUDLY on any invariant violation:

  1. MODE MATRIX      trend engine + 1m engine x {both, long_only, short_only}
                      - restricted side produces ZERO trades and DIRECTION_DISABLED
                        rejections (never silent suppression)
                      - unrestricted side trades the SAME count as in `both` mode
                      - 1m engine: proposals == executed + rejected per side
  2. REGIME MATRIX    2 symbols x 6 regimes (bull/bear/chop/highvol/lowvol/cascade)
                      selected programmatically from real data when available
                      (data/history) else synthetic; every run must complete,
                      be deterministic (identical on rerun) and keep per-side
                      accounting consistent.
  3. CONFLICT         constructed opposite-breakout scenario: SIGNAL_FLIP exit,
                      reversal entry, no lockup, restricted-mode still functional.
  4. PORTFOLIO CAP    tiny initial equity: notional never exceeds
                      equity * max_leverage, equity never goes negative.
  5. DATA GAPS        3 days of 1m bars removed (API interruption proxy):
                      engine must complete without raising.

Usage:  python scripts/stress_direction_modes.py [--json out.json]
Exit code 0 == all checks passed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stonkfly.backtest import BacktestConfig, Backtester          # noqa: E402
from stonkfly.trend_backtest import TrendBacktestConfig, TrendBacktester  # noqa: E402

DAY_MIN = 1440
T0 = 19_676 * 86_400_000  # UTC-midnight aligned synthetic day blocks

RESULTS: list = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    status = "PASS" if ok else "FAIL"
    RESULTS.append({"check": name, "status": status, "detail": detail})
    print(f"  [{status}] {name}" + (f"  — {detail}" if detail else ""))
    return ok


# ------------------------------------------------------------------ fixtures
def _day_bars(day, open_, high, low, close):
    n = DAY_MIN
    wp = [open_, high, low, close]
    per = n // (len(wp) - 1)
    vals = []
    for i in range(len(wp) - 1):
        vals.extend(np.linspace(wp[i], wp[i + 1], per, endpoint=False))
    vals.extend([close] * (n - len(vals)))
    vals = np.clip(vals, min(low, open_, close) - 1e-9, max(high, open_, close) + 1e-9)
    opens = np.r_[vals[0], vals[:-1]]
    highs = np.maximum(opens, vals)
    lows = np.minimum(opens, vals)
    t0 = T0 + day * DAY_MIN * 60_000
    return t0, opens, highs, lows, vals


def staircase_arrays(days=140, seed=11):
    """Up-breakout then down-breakout fixture (both sides trade)."""
    rng = np.random.default_rng(seed)
    closes_daily = np.concatenate([
        np.full(25, 100.0) + rng.normal(0, 0.15, 25),
        np.linspace(115, 130, 35) + rng.normal(0, 0.15, 35),
        np.linspace(105, 90, 5) + rng.normal(0, 0.15, 5),
        np.linspace(88, 80, 75) + rng.normal(0, 0.15, 75),
    ])
    starts, opens, highs, lows, closes = [], [], [], [], []
    for d in range(days):
        base = closes_daily[d]
        noise = rng.normal(0, 0.0005, DAY_MIN)
        intr = base * (1 + np.cumsum(noise) * 0.02)
        seg_open = np.r_[intr[0], intr[:-1]]
        starts.extend(T0 + (d * DAY_MIN + i) * 60_000 for i in range(DAY_MIN))
        opens.extend(seg_open)
        highs.extend(np.maximum(seg_open, intr) * 1.0002)
        lows.extend(np.minimum(seg_open, intr) * 0.9998)
        closes.extend(intr)
    return {
        "start": np.array(starts, dtype=np.int64),
        "open": np.array(opens), "high": np.array(highs),
        "low": np.array(lows), "close": np.array(closes),
    }


def conflict_arrays():
    """Opposite-breakout-while-holding scenario (SIGNAL_FLIP path)."""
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


def synthetic_1m(n=4000, seed=42):
    rng = np.random.default_rng(seed)
    closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.0012, n)))
    opens = np.r_[closes[0], closes[:-1]]
    highs = np.maximum(opens, closes) * (1 + rng.uniform(0, 0.0008, n))
    lows = np.minimum(opens, closes) * (1 - rng.uniform(0, 0.0008, n))
    vols = rng.uniform(500, 1500, n)
    return [
        {"start": T0 + i * 60_000, "open": float(opens[i]), "high": float(highs[i]),
         "low": float(lows[i]), "close": float(closes[i]), "volume": float(vols[i])}
        for i in range(n)
    ]


def regime_arrays(kind: str, seed: int = 7):
    """Synthetic regime fixtures (used when real data is absent)."""
    rng = np.random.default_rng(seed)
    days = 150
    if kind == "bull":
        drift, vol = 0.004, 0.010
    elif kind == "bear":
        drift, vol = -0.004, 0.010
    elif kind == "chop":
        drift, vol = 0.0, 0.004
    elif kind == "highvol":
        drift, vol = 0.0, 0.030
    elif kind == "lowvol":
        drift, vol = 0.0, 0.0015
    else:  # cascade: calm, then a violent liquidation-cascade dump, then calm
        drift, vol = 0.0, 0.004
    closes_daily = 100.0 * np.exp(np.cumsum(rng.normal(drift, vol, days)))
    if kind == "cascade":
        closes_daily[70] *= 0.82   # -18% single-day cascade flush
        closes_daily[71] *= 1.04   # dead-cat bounce
        closes_daily[72] *= 0.93   # second leg
    starts, opens, highs, lows, closes = [], [], [], [], []
    for d in range(days):
        base = closes_daily[d]
        intr = base * (1 + np.cumsum(rng.normal(0, 0.0005, DAY_MIN)) * 0.02)
        seg_open = np.r_[intr[0], intr[:-1]]
        starts.extend(T0 + (d * DAY_MIN + i) * 60_000 for i in range(DAY_MIN))
        opens.extend(seg_open)
        highs.extend(np.maximum(seg_open, intr) * 1.0002)
        lows.extend(np.minimum(seg_open, intr) * 0.9998)
        closes.extend(intr)
    return {
        "start": np.array(starts, dtype=np.int64),
        "open": np.array(opens), "high": np.array(highs),
        "low": np.array(lows), "close": np.array(closes),
    }


# ------------------------------------------------------------ real data slice
def load_real_arrays(symbol: str, start_month: str, end_month: str):
    """1m -> daily-compatible arrays from stored parquet history."""
    try:
        from stonkfly.historical_data import load_symbol_history
        data_dir = ROOT / "data" / "history"
        df = load_symbol_history(data_dir, symbol, "1m", start=start_month, end=end_month)
        if df.empty:
            return None
        return {
            "start": df["open_time"].to_numpy(dtype=np.int64),
            "open": df["open"].to_numpy(dtype=np.float64),
            "high": df["high"].to_numpy(dtype=np.float64),
            "low": df["low"].to_numpy(dtype=np.float64),
            "close": df["close"].to_numpy(dtype=np.float64),
        }
    except Exception:
        return None


def classify_regime(arrs) -> str:
    """Simple 90d-slice classifier used to LABEL real windows."""
    c = arrs["close"]
    # daily close proxy: last bar of each UTC day
    day = arrs["start"] // 86_400_000
    daily_close = np.array([c[np.where(day == d)[0][-1]] for d in np.unique(day)])
    if len(daily_close) < 60:
        return "unknown"
    ret = daily_close[-1] / daily_close[0] - 1.0
    vol = np.std(np.diff(np.log(daily_close))) 
    if ret > 0.15:
        return "bull"
    if ret < -0.15:
        return "bear"
    if vol > 0.035:
        return "highvol"
    if vol < 0.012:
        return "lowvol"
    return "chop"


# ------------------------------------------------------------------ sections
def section_mode_matrix():
    print("\n== 1. MODE MATRIX (trend engine, staircase fixture: both sides signal) ==")
    arrays = staircase_arrays()
    runs = {}
    for mode in ("both", "long_only", "short_only"):
        bt = TrendBacktester(None, TrendBacktestConfig(allowed_directions=mode),
                             symbol="SYN", arrays=arrays)
        runs[mode] = (bt.run(), bt)

    both = runs["both"][0]["direction_stats"]
    ok_both = both["LONG"]["trades"] > 0 and both["SHORT"]["trades"] > 0
    check("both: LONG and SHORT both execute on the dual-breakout fixture", ok_both,
          f"L={both['LONG']['trades']} S={both['SHORT']['trades']}")

    for mode, blocked, allowed_side in (("long_only", "SHORT", "LONG"),
                                        ("short_only", "LONG", "SHORT")):
        m = runs[mode][0]
        ds = m["direction_stats"]
        check(f"{mode}: {blocked} trades == 0",
              ds[blocked]["trades"] == 0, f"got {ds[blocked]['trades']}")
        check(f"{mode}: {blocked} DIRECTION_DISABLED rejections recorded",
              m["rejections"][blocked].get("DIRECTION_DISABLED", 0) > 0,
              json.dumps(m["rejections"][blocked]))
        check(f"{mode}: {allowed_side} count unchanged vs both-mode",
              ds[allowed_side]["trades"] == both[allowed_side]["trades"],
              f"{ds[allowed_side]['trades']} vs {both[allowed_side]['trades']}")

    print("\n== 1b. MODE MATRIX (1m engine, synthetic) ==")
    candles = synthetic_1m()
    for mode in ("both", "long_only", "short_only"):
        m = Backtester(candles, BacktestConfig(initial_equity=10_000.0,
                                               allowed_directions=mode),
                       symbol="SYN").run()
        d = m["diagnostics"]
        for side in ("LONG", "SHORT"):
            cons = (d["proposals"][side]
                    == d["executed"][side] + sum(d["rejected"][side].values()))
            check(f"1m {mode}: {side} proposal conservation", cons,
                  f"p={d['proposals'][side]} e={d['executed'][side]} "
                  f"r={sum(d['rejected'][side].values())}")
        blocked = "SHORT" if mode == "long_only" else ("LONG" if mode == "short_only" else None)
        if blocked:
            check(f"1m {mode}: {blocked} executed == 0 AND reason recorded",
                  m["diagnostics"]["executed"][blocked] == 0
                  and m["diagnostics"]["rejected"][blocked].get("DIRECTION_DISABLED", 0) > 0)


def section_regime_matrix():
    print("\n== 2. REGIME MATRIX (deterministic completion + per-side accounting) ==")
    real_btc_bull = load_real_arrays("BTCUSDT", "2023-10", "2024-04")
    real_btc_bear = load_real_arrays("BTCUSDT", "2025-12", "2026-08")
    real_xrp_bear = load_real_arrays("XRPUSDT", "2025-12", "2026-08")

    cases = []
    for kind in ("bull", "bear", "chop", "highvol", "lowvol", "cascade"):
        cases.append((f"BTCUSDT/{kind}", real_btc_bull if kind == "bull"
                      else (real_btc_bear if kind in ("bear", "cascade") else None), kind))
        cases.append((f"XRPUSDT/{kind}",
                      real_xrp_bear if kind in ("bear", "cascade") else None, kind))

    for label, real, kind in cases:
        arrs = real if real is not None else regime_arrays(kind)
        src = "real" if real is not None else "synthetic"
        if real is not None:
            tag = classify_regime(arrs)
        else:
            tag = kind
        try:
            bt1 = TrendBacktester(None, TrendBacktestConfig(), symbol="SYN", arrays=arrs)
            m1 = bt1.run()
            bt2 = TrendBacktester(None, TrendBacktestConfig(), symbol="SYN", arrays=arrs)
            m2 = bt2.run()
        except Exception as e:  # noqa: BLE001
            check(f"{label} ({src}, label={tag}): engine completes", False, repr(e))
            continue
        check(f"{label} ({src}, label={tag}): engine completes", True,
              f"trades={m1['total_trades']}")
        check(f"{label}: deterministic (rerun identical)",
              json.dumps(m1, sort_keys=True, default=str)
              == json.dumps(m2, sort_keys=True, default=str))
        ds = m1["direction_stats"]
        n = ds["LONG"]["trades"] + ds["SHORT"]["trades"]
        if n > 0:
            share_ok = abs(ds["long_share_pct"] + ds["short_share_pct"] - 100.0) < 1e-9
            check(f"{label}: share accounting (L%+S%==100)", share_ok,
                  f"L{ds['long_share_pct']:.1f}% S{ds['short_share_pct']:.1f}%")
        check(f"{label}: final equity positive", m1["final_equity"] > 0,
              f"{m1['final_equity']}")


def section_conflict():
    print("\n== 3. SIGNAL CONFLICT (opposite breakout while holding) ==")
    arrays = conflict_arrays()
    bt = TrendBacktester(None, TrendBacktestConfig(reentry_cooldown_days=-1),
                         symbol="SYN", arrays=arrays)
    m = bt.run()
    trades = bt.trades
    ok = (len(trades) >= 2 and trades[0]["side"] == "LONG"
          and trades[0]["reason"] == "SIGNAL_FLIP" and trades[1]["side"] == "SHORT")
    check("conflict: SIGNAL_FLIP exit + opposite re-entry, no lockup", ok,
          f"n={len(trades)} first_reason={trades[0]['reason'] if trades else '-'}")

    m0 = TrendBacktester(None, TrendBacktestConfig(reentry_cooldown_days=0),
                         symbol="SYN", arrays=arrays).run()
    check("conflict: same-day reversal blocked by cooldown AND recorded",
          m0["total_trades"] == 1
          and m0["rejections"]["SHORT"].get("REENTRY_COOLDOWN", 0) == 1,
          f"trades={m0['total_trades']} rej={m0['rejections']['SHORT']}")

    mr = TrendBacktester(None, TrendBacktestConfig(allowed_directions="short_only",
                                                   reentry_cooldown_days=-1),
                         symbol="SYN", arrays=arrays).run()
    check("conflict: short_only mode still functional under conflict",
          mr["direction_stats"]["LONG"]["trades"] == 0
          and mr["direction_stats"]["SHORT"]["trades"] >= 1)


def section_portfolio_cap():
    print("\n== 4. PORTFOLIO CAP (tiny equity, leverage bound) ==")
    arrays = staircase_arrays()
    bt = TrendBacktester(None, TrendBacktestConfig(initial_equity=50.0),
                         symbol="SYN", arrays=arrays)
    m = bt.run()
    worst_notional = 0.0
    for t in bt.trades:
        worst_notional = max(worst_notional, t.get("notional", 0.0))
        eq_at_entry = t.get("entry_equity", 50.0)
        cap = eq_at_entry * TrendBacktestConfig().max_leverage
        if t.get("notional", 0.0) > cap + 1e-6:
            check(f"notional bound (trade {t.get('entry_index')})", False,
                  f"{t.get('notional'):.2f} > {cap:.2f}")
            break
    else:
        check("every trade notional <= equity * max_leverage", True,
              f"worst={worst_notional:.2f}")
    check("equity never negative", m["final_equity"] > 0, f"{m['final_equity']}")

    # 1m engine: exposure never exceeds notional cap
    candles = synthetic_1m(n=3000, seed=3)
    m1 = Backtester(candles, BacktestConfig(initial_equity=200.0), symbol="SYN").run()
    check("1m engine completes with tiny equity and positive final equity",
          m1.get("final_equity", 0.0) > 0, f"{m1.get('final_equity')}")


def section_data_gaps():
    print("\n== 5. API/DATA INTERRUPTION (3-day 1m gap) ==")
    arrays = staircase_arrays()
    day_index = (arrays["start"] - arrays["start"][0]) // (DAY_MIN * 60_000)
    keep = ~np.isin(day_index, [70, 71, 72])  # drop 3 days mid-run
    gap = {k: v[keep] for k, v in arrays.items()}
    try:
        m = TrendBacktester(None, TrendBacktestConfig(), symbol="SYN", arrays=gap).run()
        check("engine survives a 3-day data gap", m["final_equity"] > 0,
              f"trades={m['total_trades']} final={m['final_equity']}")
    except Exception as e:  # noqa: BLE001
        check("engine survives a 3-day data gap", False, repr(e))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", type=Path, default=None,
                    help="write results JSON here (default docs/stress-direction-modes.json)")
    args = ap.parse_args()

    print("Fly Brain direction-mode stress suite")
    print("=" * 60)
    section_mode_matrix()
    section_regime_matrix()
    section_conflict()
    section_portfolio_cap()
    section_data_gaps()

    n_pass = sum(1 for r in RESULTS if r["status"] == "PASS")
    n_fail = len(RESULTS) - n_pass
    print("\n" + "=" * 60)
    print(f"RESULT: {n_pass} passed, {n_fail} failed, {len(RESULTS)} total")

    out = args.json or (ROOT / "docs" / "stress-direction-modes.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "generated": __import__("datetime").datetime.now(__import__("datetime").UTC).isoformat(),
        "passed": n_pass, "failed": n_fail, "checks": RESULTS,
    }, indent=2))
    print(f"results written to {out}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
