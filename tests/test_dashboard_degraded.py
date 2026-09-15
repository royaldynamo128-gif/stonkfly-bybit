"""
tests/test_dashboard_degraded.py
================================
The dashboard server must NEVER crash on a fresh unpack just because the
~1.1 GB fly-connectome dataset (data/graph.npz, annotations.feather) is not
present. Regression test for the v2.2 graceful-degradation fix:

  * build_static() -> empty placeholders, META.available == False, and every
    key the frontend touches (groups/superclasses/bounds/uv maps) exists
  * hop_distance() -> empty array
  * trades_history() -> server-side summary from stonkfly.metrics (the
    authoritative layer) even in degraded mode
"""

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / "dashboard" / "server.py"

FRONTEND_META_KEYS = (
    "n", "superclasses", "superclass_sizes", "type_names", "groups",
    "retina_uv", "r8_uv", "r8_channel",
    "bounds_min", "bounds_max",
)
FRONTEND_GROUP_KEYS = ("dnp20_L", "dnp20_R", "gate", "reward", "aversive",
                       "mbon", "kc", "retina", "r8")


@pytest.fixture()
def degraded_server(tmp_path, monkeypatch):
    """Imports dashboard/server.py with NO connectome data and a temp run dir."""
    data_dir = tmp_path / "data"          # empty: no graph.npz / annotations
    run_dir = tmp_path / "runs" / "demo"
    data_dir.mkdir(parents=True)
    run_dir.mkdir(parents=True)
    monkeypatch.setenv("STONKFLY_DATA", str(data_dir))
    monkeypatch.setenv("STONKFLY_RUN", str(run_dir))
    monkeypatch.setenv("STONKFLY_ANIM", str(tmp_path / "anim"))
    monkeypatch.setenv("STONKFLY_VIZ_CACHE", str(tmp_path / "cache"))
    # server.py prefers sys.argv[1] as RUN; under pytest that would be the
    # test node id — neutralize argv so the env var above takes effect.
    monkeypatch.setattr(sys, "argv", ["server.py"])

    # dashboard/server.py is a script, not a package module
    spec = importlib.util.spec_from_file_location("stonkfly_dash_server", SERVER)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["stonkfly_dash_server"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_build_static_degrades_without_connectome(degraded_server):
    pos, sc, ty, meta = degraded_server.build_static()
    assert len(pos) == 0 and len(sc) == 0 and len(ty) == 0
    assert meta.get("available") is False
    for k in FRONTEND_META_KEYS:
        assert k in meta, f"frontend needs META['{k}'] in degraded mode"
    for k in FRONTEND_GROUP_KEYS:
        assert isinstance(meta["groups"].get(k), list)


def test_module_level_statics_are_safe_placeholders(degraded_server):
    assert len(degraded_server.POS) == 0
    assert len(degraded_server.HOP) == 0
    assert degraded_server.META.get("available") is False


def test_trades_history_recomputes_summary_server_side(degraded_server):
    run = Path(degraded_server.RUN)
    rows = [
        {"side": "LONG", "net_pnl": 10.0, "fee": 1.0},
        {"side": "LONG", "net_pnl": -4.0, "fee": 1.0},
        {"side": "SHORT", "net_pnl": 6.0, "fee": 1.0},
    ]
    (run / "learning_audit.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n")
    out = degraded_server.trades_history()
    assert [t["side"] for t in out["trades"]] == ["LONG", "LONG", "SHORT"]
    summary = out["summary"]
    assert summary["total_trades"] == 3
    assert abs(summary["net_pnl"] - 12.0) < 1e-9
    ds = summary["direction_stats"]
    assert ds["LONG"]["trades"] == 2 and ds["SHORT"]["trades"] == 1
    assert abs(ds["LONG"]["net_pnl"] - 6.0) < 1e-9


def test_state_serves_direction_fields_in_degraded_mode(degraded_server):
    run = Path(degraded_server.RUN)
    (run / "latest.json").write_text(json.dumps({
        "performance": {
            "total_trades": 2, "win_rate": "50.0%",
            "direction_stats": {
                "LONG": {"trades": 1, "net_pnl": 5.0},
                "SHORT": {"trades": 1, "net_pnl": -2.0},
            },
            "direction_diagnostics": {
                "proposals": {"LONG": 3, "SHORT": 2},
                "executed": {"LONG": 1, "SHORT": 1},
                "rejected": {"LONG": {}, "SHORT": {}},
            },
        },
        "neural": {"direction_policy": {
            "applied": True, "allowed": True, "preferred": "LONG",
            "reason": "test",
        }},
    }))
    st = degraded_server.state()
    stats = st["stats"]
    assert stats["direction_stats"]["LONG"]["trades"] == 1
    assert stats["direction_diagnostics"]["proposals"]["LONG"] == 3
    assert stats["direction_policy"]["preferred"] == "LONG"
    # totals stay consistent: per-side trade counts sum to the headline number
    assert (stats["direction_stats"]["LONG"]["trades"]
            + stats["direction_stats"]["SHORT"]["trades"]
            == stats["total_trades"])


def test_hop_distance_empty_without_connectome(degraded_server):
    hop = degraded_server.hop_distance()
    assert isinstance(hop, np.ndarray) and len(hop) == 0
