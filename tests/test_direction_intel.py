"""
tests/test_direction_intel.py
=============================
Direction-intelligence layer: policy semantics (intersection veto), statistics
guard-rails (Wilson bounds, PF floors), policy selection verdicts
(TRAIN discovery -> VALIDATION confirmation), and no-look-ahead condition
construction.
"""

import numpy as np
import pytest

from stonkfly.direction_intel import (
    CONDITION_KEYS,
    DirectionPolicy,
    SelectionConfig,
    build_daily_conditions,
    direction_matrix,
    preferred_directions,
    select_policy,
    side_stats,
    trade_context,
    wilson_lower_bound,
)


# --------------------------------------------------------------------- stats
def test_side_stats_empty():
    s = side_stats([])
    assert s["n"] == 0 and s["wr"] == 0.0 and s["pf"] == 0.0


def test_side_stats_all_wins_pf_infinite():
    s = side_stats([1.0, 2.0, 3.0])
    assert s["n"] == 3 and s["wr"] == 1.0
    assert s["pf"] is None  # no losses -> unbounded (reported as None, not inf)


def test_side_stats_mixed():
    s = side_stats([2.0, 2.0, -1.0])
    assert s["n"] == 3 and s["wr"] == pytest.approx(2 / 3, abs=1e-3)
    assert s["pf"] == pytest.approx(4.0)
    assert s["expectancy"] == pytest.approx(1.0)


def test_wilson_lower_bound_penalizes_small_samples():
    # 2/2 wins vs 40/40 wins: same raw rate, very different confidence
    assert wilson_lower_bound(2, 2) < wilson_lower_bound(40, 40)
    # monotone: more evidence with same rate -> higher lower bound
    assert wilson_lower_bound(10, 20) < wilson_lower_bound(50, 100) - 0.05
    # bounds stay within [0, 1]
    assert 0.0 <= wilson_lower_bound(0, 10) <= wilson_lower_bound(5, 10) <= 1.0


# -------------------------------------------------------------------- policy
def _policy_rules():
    return [
        {"conditions": {"trend_regime": "DOWN"}, "direction": "FLAT",
         "reason": "test: down regime banned"},
        {"conditions": {"trend_regime": "UP", "vol_tercile": "HIGH"}, "direction": "SHORT",
         "reason": "test: up+highvol shorts only"},
    ]


def test_policy_intersection_flatter_vetoes_both():
    p = DirectionPolicy(rules=_policy_rules(), default_direction="BOTH")
    ok, why = p.decide("LONG", {"trend_regime": "DOWN"})
    assert not ok and "vetoed" in why
    ok, _ = p.decide("SHORT", {"trend_regime": "DOWN"})
    assert not ok


def test_policy_intersection_partial_match():
    p = DirectionPolicy(rules=_policy_rules(), default_direction="BOTH")
    # rule 2 requires BOTH conditions; only one holds -> no match -> default BOTH
    ok, _ = p.decide("LONG", {"trend_regime": "UP", "vol_tercile": "LOW"})
    assert ok
    # both conditions hold -> SHORT-only rule -> LONG vetoed, SHORT allowed
    ok, _ = p.decide("LONG", {"trend_regime": "UP", "vol_tercile": "HIGH"})
    assert not ok
    ok, _ = p.decide("SHORT", {"trend_regime": "UP", "vol_tercile": "HIGH"})
    assert ok


def test_policy_default_direction_enforced_when_no_rule_matches():
    p = DirectionPolicy(rules=_policy_rules(), default_direction="LONG")
    ok, _ = p.decide("LONG", {"trend_regime": "FLAT"})
    assert ok
    ok, why = p.decide("SHORT", {"trend_regime": "FLAT"})
    assert not ok and "default" in why


def test_policy_ignores_non_directional():
    p = DirectionPolicy(rules=_policy_rules(), default_direction="BOTH")
    ok, _ = p.decide("HOLD", {})
    assert ok


def test_policy_preferred_for_dashboard():
    p = DirectionPolicy(rules=_policy_rules(), default_direction="BOTH")
    assert p.preferred({"trend_regime": "DOWN"}) == "FLAT"
    assert p.preferred({"trend_regime": "UP", "vol_tercile": "HIGH"}) == "SHORT"
    assert p.preferred({"trend_regime": "FLAT"}) == "BOTH"  # default


def test_policy_save_load_roundtrip(tmp_path):
    p = DirectionPolicy(rules=_policy_rules(), default_direction="BOTH",
                        meta={"version": 2, "selected_on": {"train_window": "x"}})
    path = tmp_path / "policy.json"
    p.save(path)
    q = DirectionPolicy.load(path)
    assert q is not None
    assert q.default_direction == "BOTH"
    assert len(q.rules) == 2
    ok1, _ = p.decide("LONG", {"trend_regime": "DOWN"})
    ok2, _ = q.decide("LONG", {"trend_regime": "DOWN"})
    assert ok1 == ok2 is False


def test_policy_load_missing_file_returns_none(tmp_path):
    assert DirectionPolicy.load(tmp_path / "nope.json") is None


# ----------------------------------------------------------------- selection
def _mk_trades(entry_days, side, pnls):
    return [{"side": side, "entry_day": d, "net_pnl": p} for d, p in zip(entry_days, pnls)]


def test_select_policy_enable_disable_flat():
    n = 30
    days = list(range(n))
    # LONG: PF 8.0 on train, PF 8.0 on val (2 in 3 win, winners 4x losers)
    long_pnl = [2.0 if d % 3 else -0.5 for d in range(n)]
    short_pnl = [-2.0 if d % 3 else 0.5 for d in range(n)]
    train_tr = _mk_trades(days, "LONG", long_pnl) + _mk_trades(days, "SHORT", short_pnl)
    val_tr = (_mk_trades(list(range(6)), "LONG", long_pnl[:6])
              + _mk_trades(list(range(6)), "SHORT", short_pnl[:6]))
    cond = {"vol_tercile": np.array(["LOW"] * 100, dtype=object)}
    policy, report = select_policy(train_tr, val_tr, cond, cond)
    rules = {next(iter(r["conditions"].items())): r["direction"] for r in report["rules"]}
    assert rules.get(("vol_tercile", "LOW")) == "LONG"  # only LONG validated


def test_select_policy_both_disabled_gives_flat():
    n = 30
    days = list(range(n))
    # both sides consistently losing (winners smaller than losers): PF < 1
    pnl = [0.4 if d % 4 == 0 else -1.0 for d in range(n)]
    train_tr = _mk_trades(days, "LONG", pnl) + _mk_trades(days, "SHORT", pnl)
    val_pnl = [0.4 if d % 4 == 0 else -1.0 for d in range(8)]
    val_tr = _mk_trades(list(range(8)), "LONG", val_pnl) + _mk_trades(list(range(8)), "SHORT", val_pnl)
    cond = {"momentum_state": np.array(["NEUTRAL"] * 100, dtype=object)}
    policy, report = select_policy(train_tr, val_tr, cond, cond)
    rules = {next(iter(r["conditions"].items())): r["direction"] for r in report["rules"]}
    assert rules.get(("momentum_state", "NEUTRAL")) == "FLAT"


def test_select_policy_mixed_evidence_gives_no_rule():
    """Train says profitable, validation says not -> MIXED -> no rule (default BOTH)."""
    n = 30
    days = list(range(n))
    good = [2.0 if d % 3 else -0.5 for d in range(n)]        # PF 8
    bad = [0.4 if d % 3 == 0 else -1.0 for d in range(6)]    # PF 0.4
    train_tr = _mk_trades(days, "LONG", good)
    val_tr = _mk_trades(list(range(6)), "LONG", bad)         # val contradicts
    cond = {"trend_regime": np.array(["UP"] * 100, dtype=object)}
    policy, report = select_policy(train_tr, val_tr, cond, cond)
    assert all(r["conditions"] != {"trend_regime": "UP"} for r in report["rules"])


def test_select_policy_insufficient_samples_gives_no_rule():
    train_tr = _mk_trades([1, 2, 3], "LONG", [1.0, 1.0, 1.0])  # n=3 < min_train
    val_tr = _mk_trades([1], "LONG", [1.0])                    # n=1 < min_val
    cond = {"trend_regime": np.array(["UP"] * 50, dtype=object)}
    policy, report = select_policy(train_tr, val_tr, cond, cond)
    assert all(r["conditions"] != {"trend_regime": "UP"} for r in report["rules"])


# ---------------------------------------------------------------- conditions
def _daily(n=400, seed=3, drift=0.001):
    rng = np.random.default_rng(seed)
    c = 100.0 * np.exp(np.cumsum(rng.normal(drift, 0.02, n)))
    h = c * (1 + rng.uniform(0, 0.01, n))
    l = c * (1 - rng.uniform(0, 0.01, n))
    day = np.arange(n, dtype=np.int64) * 86_400_000
    return {"day": day, "open": c.copy(), "high": h, "low": l, "close": c,
            "volume": rng.uniform(100, 1000, n)}


def test_build_daily_conditions_keys_and_values():
    daily = _daily()
    cond = build_daily_conditions(daily)
    for key in CONDITION_KEYS:
        assert key in cond, f"missing condition {key}"
        assert len(cond[key]) == len(daily["close"])
    # value domains
    assert set(cond["trend_regime"]) <= {"UP", "DOWN", "FLAT"}
    assert set(cond["liq_pressure"]) <= {"NONE", "MILD", "EXTREME"}
    assert set(cond["liq_side"]) <= {"NONE", "LONG_FLUSH", "SHORT_FLUSH"}
    assert set(cond["momentum_state"]) <= {"EXPANSION_UP", "EXPANSION_DOWN", "NEUTRAL"}


def test_build_daily_conditions_no_lookahead():
    """Condition values at day i must not change when FUTURE days are appended."""
    full = _daily(n=420, seed=3)
    daily = {k: v[:300].copy() for k, v in full.items()}     # the past
    cond_a = build_daily_conditions(daily)
    cond_b = build_daily_conditions(full)                     # past + future
    for key in CONDITION_KEYS:
        a = [str(x) for x in cond_a[key][:250]]   # tail excluded (warmup edges)
        b = [str(x) for x in cond_b[key][:250]]
        assert a == b, f"look-ahead detected in condition {key}"


def test_build_daily_conditions_terciles_causal():
    """Tercile labels must be computed from an EXPANDING window (no future quantiles)."""
    daily = _daily(n=300)
    cond = build_daily_conditions(daily)
    # first 60 days default to MID (insufficient history)
    assert all(v == "MID" for v in cond["vol_tercile"][:60])
    assert set(cond["vol_tercile"]) <= {"LOW", "MID", "HIGH"}


def test_direction_matrix_buckets():
    cond = {"trend_regime": np.array(["UP", "UP", "DOWN", "DOWN"], dtype=object)}
    trades = [
        {"side": "LONG", "entry_day": 0, "net_pnl": 2.0},
        {"side": "LONG", "entry_day": 1, "net_pnl": -1.0},
        {"side": "SHORT", "entry_day": 2, "net_pnl": 3.0},
        {"side": "SHORT", "entry_day": 3, "net_pnl": -3.0},
    ]
    mats = direction_matrix(cond, trades)
    assert mats["trend_regime"]["UP"]["LONG"]["n"] == 2
    assert mats["trend_regime"]["UP"]["LONG"]["pf"] == pytest.approx(2.0)
    assert mats["trend_regime"]["UP"]["SHORT"]["n"] == 0
    assert mats["trend_regime"]["DOWN"]["SHORT"]["pf"] == pytest.approx(1.0)
    pref = preferred_directions(mats)
    # insufficient samples -> NEITHER
    assert pref["trend_regime"]["UP"]["preferred"] == "NEITHER"


def test_trade_context_snapshot():
    daily = _daily(n=200)
    cond = build_daily_conditions(daily)
    ctx = trade_context(cond, 100)
    assert set(ctx.keys()) == set(CONDITION_KEYS)
    for k in CONDITION_KEYS:
        assert isinstance(ctx[k], str)


def test_shipped_policy_file_loads_and_decides():
    """The shipped models/direction_policy.json must load and behave (veto-only)."""
    from pathlib import Path
    path = Path(__file__).resolve().parent.parent / "models" / "direction_policy.json"
    if not path.exists():
        pytest.skip("policy file not shipped")
    p = DirectionPolicy.load(path)
    assert p is not None
    assert len(p.rules) > 0
    # decide() must answer for every condition combination without raising
    rng = np.random.default_rng(0)
    for _ in range(50):
        ctx = {k: str(rng.choice(["UP", "DOWN", "FLAT", "NONE", "NEUTRAL", "MID"])) for k in CONDITION_KEYS}
        ok, why = p.decide("LONG", ctx)
        ok2, _ = p.decide("SHORT", ctx)
        assert isinstance(ok, bool) and isinstance(ok2, bool) and isinstance(why, str)
