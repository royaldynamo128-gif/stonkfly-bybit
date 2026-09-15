"""Stonkfly live neural dashboard (read-only).

Reads the checkpoints, events and ledger that `python -m stonkfly run` writes into
a run directory and serves them to index.html. It never writes to the run and
refuses every non-GET request.

Usage (from the repository root):
    python dashboard/server.py [RUN_DIR]        # default: runs/paper

Environment variables: see README.md ("Dashboard configuration").
"""

import json
import re
import os
import sqlite3
from decimal import Decimal
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
# Repository root (the directory that contains the `stonkfly` package and `data/`).
ROOT = Path(os.environ.get("STONKFLY_ROOT", HERE.parent)).resolve()
RUN = Path(
    sys.argv[1] if len(sys.argv) > 1 else os.environ.get("STONKFLY_RUN", ROOT / "runs/bybit_demo")
).resolve()
PORT = int(os.environ.get("PORT", "8765"))
# Localhost by default. Set HOST=0.0.0.0 to open it to your LAN (read-only, no auth).
HOST = os.environ.get("HOST", "127.0.0.1")
CACHE = Path(os.environ.get("STONKFLY_VIZ_CACHE", HERE / "cache"))
ANIM_DIR = Path(os.environ.get("STONKFLY_ANIM", HERE / "anim"))
# Optional links to other dashboards, e.g. "BTC fly:8765,PEPE fly:8766".
FLIES = [
    {"name": name.strip(), "port": int(port)}
    for name, _, port in (
        item.rpartition(":") for item in os.environ.get("STONKFLY_FLIES", "").split(",") if item.strip()
    )
]
os.environ.setdefault("STONKFLY_DATA", str(ROOT / "data"))
DATA = Path(os.environ["STONKFLY_DATA"])
sys.path.insert(0, str(ROOT))


def _empty_static():
    """Safe placeholders when the fly-connectome dataset is absent. The
    trading/telemetry panels work without it; only the brain visualization
    renders empty (documented degradation, never a crash)."""
    meta = {
        "available": False,
        "n": 0,
        "superclasses": [],
        "superclass_sizes": [],
        "type_names": [],
        "groups": {k: [] for k in ("dnp20_L", "dnp20_R", "gate", "reward",
                                   "aversive", "mbon", "kc", "retina", "r8")},
        "retina_uv": [], "r8_uv": [], "r8_channel": [],
        "measured_positions": 0, "inferred_positions": 0, "unplaced": 0,
        "bounds_min": [0.0, 0.0, 0.0], "bounds_max": [1.0, 1.0, 1.0],
    }
    return (np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.uint8),
            np.zeros(0, dtype=np.uint16), meta)


def build_static():
    """Neuron positions, superclasses and identified groups; cached on disk.
    Degrades to empty placeholders when the connectome dataset is missing
    (fresh unpack without data/graph.npz) instead of crashing the server."""
    if (CACHE / "static.npz").exists() and (CACHE / "meta.json").exists():
        z = np.load(CACHE / "static.npz")
        return z["pos"], z["sc"], z["type"], json.loads((CACHE / "meta.json").read_text())
    if not ((DATA / "graph.npz").exists() and (DATA / "annotations.feather").exists()):
        print(
            f"Note: connectome dataset not found under {DATA} — "
            "brain visualization disabled; trading/telemetry panels unaffected.",
            flush=True,
        )
        return _empty_static()
    import pyarrow.feather as feather

    from stonkfly.neural.visual import projection

    g = np.load(DATA / "graph.npz")
    ids, ptr, post, retina = g["ids"], g["ptr"], g["post"], g["retina"]
    n = len(ids)
    cols = [
        "bodyId", "type", "superclass", "somaSide", "rootSide",
        "somaLocation", "tosomaLocation", "assignedOlHex1", "assignedOlHex2",
    ]
    a = (
        feather.read_table(DATA / "annotations.feather", columns=cols)
        .to_pandas()
        .set_index("bodyId")
        .loc[ids]
    )
    pos = np.full((n, 3), np.nan, dtype=np.float64)
    for col in ["somaLocation", "tosomaLocation"]:
        values = a[col].to_numpy()
        for i in np.flatnonzero(np.isnan(pos[:, 0])):
            v = values[i]
            if isinstance(v, (list, tuple, np.ndarray)) and len(v) == 3:
                pos[i] = v
    measured = ~np.isnan(pos[:, 0])
    # Cells without a soma in the volume (e.g. photoreceptors) are placed at
    # the mean position of their synaptic partners. Display only.
    src = np.repeat(np.arange(n, dtype=np.int32), np.diff(ptr))
    for _ in range(4):
        miss = np.isnan(pos[:, 0])
        if not miss.any():
            break
        known = ~miss
        acc = np.zeros((n, 3))
        out_e = miss[src] & known[post]
        in_e = miss[post] & known[src]
        cnt = np.bincount(src[out_e], minlength=n) + np.bincount(post[in_e], minlength=n)
        for k in range(3):
            acc[:, k] = np.bincount(
                src[out_e], weights=pos[post[out_e], k], minlength=n
            ) + np.bincount(post[in_e], weights=pos[src[in_e], k], minlength=n)
        fill = miss & (cnt > 0)
        pos[fill] = acc[fill] / cnt[fill, None]
    del src

    superclass = a.superclass.fillna("unassigned").astype(str).to_numpy()
    names, sc = np.unique(superclass, return_inverse=True)
    t = a.type.fillna("").astype(str).to_numpy(dtype=str)
    side = a.somaSide.fillna("").astype(str).to_numpy(dtype=str)
    type_names, type_code = np.unique(t, return_inverse=True)

    def idx(mask):
        return np.flatnonzero(mask).tolist()

    brain = SimpleNamespace(ptr=ptr, post=post, weight=g["weight"], retina=retina)
    r8, r8_uv, _ = projection(brain, a)
    groups = {
        "dnp20_L": idx((t == "DNp20") & (side == "L")),
        "dnp20_R": idx((t == "DNp20") & (side == "R")),
        "gate": idx(t == "DNpe017"),
        "reward": idx(t == "PAM11"),
        "aversive": idx(t == "PPL101"),
        "mbon": idx(np.isin(t, ["MBON07", "MBON11"])),
        "kc": idx(np.char.startswith(t, "KC")),
        "retina": retina.tolist(),
        "r8": r8.tolist(),
    }
    meta = {
        "n": n,
        "superclasses": names.tolist(),
        "superclass_sizes": np.bincount(sc, minlength=len(names)).tolist(),
        "type_names": type_names.tolist(),
        "groups": groups,
        "retina_uv": np.round(g["uv"], 4).tolist(),
        "r8_uv": np.round(r8_uv, 4).tolist(),
        "r8_channel": np.where(a.type.iloc[r8].eq("R8p"), 2, 1).tolist(),
        "measured_positions": int(measured.sum()),
        "inferred_positions": int((~measured & ~np.isnan(pos[:, 0])).sum()),
        "unplaced": int(np.isnan(pos[:, 0]).sum()),
        "bounds_min": np.nanmin(pos, axis=0).tolist(),
        "bounds_max": np.nanmax(pos, axis=0).tolist(),
    }
    pos = pos.astype(np.float32)
    sc = sc.astype(np.uint8)
    type_code = type_code.astype(np.uint16)
    CACHE.mkdir(exist_ok=True)
    np.savez(CACHE / "static.npz", pos=pos, sc=sc, type=type_code)
    (CACHE / "meta.json").write_text(json.dumps(meta))
    return pos, sc, type_code, meta


def hop_distance():
    """Synaptic hops from the photoreceptors (R1-R6 and R8). 255 = unreachable.
    Empty array when the connectome dataset is absent (see build_static)."""
    path = CACHE / "hop.npy"
    if path.exists():
        return np.load(path)
    if not (DATA / "graph.npz").exists() or META is None or not META.get("groups"):
        return np.zeros(0, dtype=np.uint8)
    g = np.load(DATA / "graph.npz")
    ptr, post = g["ptr"], g["post"]
    n = len(ptr) - 1
    src = np.repeat(np.arange(n, dtype=np.int32), np.diff(ptr))
    hop = np.full(n, 255, dtype=np.uint8)
    seeds = np.r_[g["retina"], np.asarray(META["groups"]["r8"], dtype=np.int32)]
    hop[seeds] = 0
    frontier = hop == 0
    level = 0
    while frontier.any() and level < 254:
        level += 1
        reached = np.zeros(n, dtype=bool)
        reached[post[frontier[src]]] = True
        reached &= hop == 255
        hop[reached] = level
        frontier = reached
    np.save(path, hop)
    return hop


POS, SC, TYPE, META = build_static()
HOP = hop_distance() if len(POS) else np.zeros(0, dtype=np.uint8)
_checkpoint = {"key": None}


def checkpoint():
    files = sorted(RUN.glob("brain-*.npz"), key=lambda p: p.stat().st_mtime_ns)
    if not files:
        return None
    key = (str(files[-1]), files[-1].stat().st_mtime_ns)
    if _checkpoint["key"] != key:
        with np.load(files[-1], allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
            efficacy = 1 + z["memory_w"]
            hist, edges = np.histogram(efficacy, bins=40, range=(0.1, 2.0))
            _checkpoint.update(
                key=key,
                counts=np.minimum(z["counts"], 255).astype(np.uint8).tobytes(),
                luminance=np.round(z["luminance"], 3).tolist(),
                r8_light=np.round(z["r8_light"], 3).tolist(),
                efficacy_hist=hist.tolist(),
                efficacy_edges=np.round(edges, 3).tolist(),
                brain_ms=meta["cursor"] * 0.1,
                mtime=files[-1].stat().st_mtime,
            )
    return _checkpoint


def ledger():
    try:
        db = sqlite3.connect(f"file:{RUN / 'ledger.sqlite'}?mode=ro", uri=True)
        meta = {k: json.loads(v) for k, v in db.execute("SELECT key,value FROM meta")}
        db.close()
        return {
            k: meta.get(k)
            for k in ["mode", "tick", "cash", "positions", "initial_cash", "halted"]
        }
    except sqlite3.Error:
        return {}


def trade_pnl():
    """Realized P&L of every settled SELL, keyed by its fill, on average cost."""
    out = {}
    try:
        db = sqlite3.connect(f"file:{RUN / 'ledger.sqlite'}?mode=ro", uri=True)
        rows = db.execute(
            "SELECT plan, settlement FROM orders"
            " WHERE status='SETTLED' AND settlement IS NOT NULL ORDER BY created"
        ).fetchall()
        db.close()
    except sqlite3.Error:
        return out
    held = {}
    for plan, settlement in rows:
        p, s = json.loads(plan), json.loads(settlement)
        base, quote, fee = Decimal(s["base"]), Decimal(s["quote"]), Decimal(s["fee"])
        qty, cost = held.get(p["product"], (Decimal(0), Decimal(0)))
        if p["side"] == "BUY":
            held[p["product"]] = (qty + base, cost + quote + fee)
        elif qty > 0:
            sold = min(base, qty)
            basis = cost * sold / qty
            out[f"{s['base']}|{s['quote']}"] = float(quote - fee - basis)
            held[p["product"]] = (qty - sold, cost - basis)
    return out


def read_jsonl_tail(path: Path, limit: int = 50) -> list:
    if not path.exists():
        return []
    try:
        lines = path.read_text().strip().splitlines()
        result = []
        for line in lines[-limit:]:
            if line.strip():
                try:
                    result.append(json.loads(line))
                except Exception:
                    pass
        return result
    except Exception:
        return []


def trades_history(limit: int = 500) -> dict:
    """Per-trade history from learning_audit.jsonl (the SAME records the
    fly-brain learning loop trains on) with a server-side recomputed summary
    from stonkfly.metrics — the dashboard never invents its own math."""
    rows = []
    path = RUN / "learning_audit.jsonl"
    if path.exists():
        try:
            lines = [l for l in path.read_text().splitlines() if l.strip()]
            for line in lines[-limit:]:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
        except Exception:
            rows = []
    summary = None
    if rows:
        try:
            sys.path.insert(0, str(ROOT))
            from stonkfly.metrics import compute_metrics
            summary = compute_metrics(rows)
        except Exception:
            summary = None
    return {"trades": rows, "summary": summary}


def state():
    # Events use the CURRENT row schema (v2): quote/position/capital/
    # performance/neural/context/execution. Metrics come from the unified
    # stonkfly.metrics layer via latest.json (single source of truth).
    events = []
    if (RUN / "events.jsonl").exists():
        try:
            lines = (RUN / "events.jsonl").read_text().splitlines()
        except Exception:
            lines = []
        for line in lines[-200:]:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            nr = r.get("neural", {})
            perf = r.get("performance", {})
            pos = r.get("position", {})
            events.append(
                {
                    "tick": r.get("tick"),
                    "time": r.get("wall_time"),
                    "product": r.get("product"),
                    "bid": r.get("quote", {}).get("bid"),
                    "equity": float(perf.get("equity", r.get("capital", {}).get("equity", 0.0)) or 0.0),
                    "pnl": float(pos.get("unrealized_pnl", 0.0) or 0.0),
                    "side": nr.get("side"),
                    "left_hz": nr.get("left_hz"),
                    "right_hz": nr.get("right_hz"),
                    "diff_hz": nr.get("difference_hz"),
                    "gate": nr.get("gate_spikes"),
                    "stimulus": nr.get("stimulus"),
                    "reward_spikes": nr.get("reward_spikes"),
                    "aversive_spikes": nr.get("aversive_spikes"),
                    "kc_spikes": nr.get("KC_spikes"),
                    "total_spikes": nr.get("total_spikes"),
                    "compute": nr.get("compute_seconds"),
                    "changed_edges": (nr.get("memory") or {}).get("changed_edges"),
                    "mean_efficacy": (nr.get("memory") or {}).get("mean_efficacy"),
                    "min_efficacy": (nr.get("memory") or {}).get("minimum_efficacy"),
                    "execution": r.get("execution", {}).get("status"),
                    "reason": r.get("execution", {}).get("reason"),
                }
            )

    led = ledger()
    positions = led.get("positions", {}) if isinstance(led.get("positions"), dict) else {}
    cash = led.get("cash", "0")
    initial_cash = led.get("initial_cash", "1000")

    latest_event = events[-1] if events else {}
    current_equity = latest_event.get("equity", float(initial_cash))
    total_pnl = current_equity - float(initial_cash)

    equities = [e.get("equity", 0.0) for e in events]

    latest_data = {}
    if (RUN / "latest.json").exists():
        try:
            latest_data = json.loads((RUN / "latest.json").read_text())
        except Exception:
            pass

    # Unified performance block (stonkfly.metrics via the run loop)
    perf_block = latest_data.get("performance", {})
    total_trades = perf_block.get("total_trades", 0)
    win_rate = perf_block.get("win_rate", "0.0%")
    realized_pnl = perf_block.get("realized_pnl", "+0.0000")
    profit_factor = perf_block.get("profit_factor", "0.00")
    expectancy = perf_block.get("expectancy", "+0.0000")
    max_dd = perf_block.get("drawdown", "0.00%")
    # Directional breakdown + rejection diagnostics (authoritative source:
    # stonkfly.metrics.direction_stats via the run loop's performance block)
    direction_stats = perf_block.get("direction_stats", {}) or {}
    direction_diag = perf_block.get("direction_diagnostics", {}) or {}
    policy = (latest_data.get("neural", {}) or {}).get("direction_policy", {}) or {}

    telem = {}
    if (RUN / "telemetry.json").exists():
        try:
            telem = json.loads((RUN / "telemetry.json").read_text())
        except Exception:
            pass

    active_params = {}
    if (RUN / "active_parameters.json").exists():
        try:
            active_params = json.loads((RUN / "active_parameters.json").read_text())
        except Exception:
            pass

    symbol = latest_data.get("product", latest_event.get("product", "XRPUSDT"))
    xrp_price = str(latest_data.get("quote", {}).get("bid", latest_event.get("bid", "0")))
    pos_info = latest_data.get("position", {})
    perf_info = latest_data.get("performance", {})
    neural_info = latest_data.get("neural", {})
    ctx_info = latest_data.get("context", {})

    pos_side = pos_info.get("side", "FLAT")
    pos_size = str(pos_info.get("size", "0"))
    entry_p = str(pos_info.get("entry_price", "0"))
    margin_val = str(pos_info.get("margin", "0"))
    exposure_val = str(pos_info.get("exposure", "0"))
    unreal_pnl = str(pos_info.get("unrealized_pnl", "0"))
    raw_pnl = pos_info.get("realized_pnl", realized_pnl)
    try:
        real_pnl = f"{float(raw_pnl):+.4f}"
    except (ValueError, TypeError):
        real_pnl = str(raw_pnl)

    fin = telem.get("financial", {})
    cum_fees_val = float(perf_info.get("cumulative_fees", fin.get("cumulative_fees_usdt", 0.0)) or 0.0)
    net_pnl_val = float(perf_info.get("net_pnl", fin.get("net_realized_pnl_usdt", 0.0)) or 0.0)
    gross_pnl_val = float(perf_info.get("gross_profit", 0.0) or 0.0)
    fee_drag_pct = (cum_fees_val / max(0.01, abs(gross_pnl_val) + cum_fees_val)) * 100.0 if (abs(gross_pnl_val) + cum_fees_val) > 0 else 0.0

    raw_equity = perf_info.get("equity", current_equity)
    try:
        demo_equity_val = f"{float(raw_equity):.4f}"
    except (ValueError, TypeError):
        demo_equity_val = str(raw_equity)

    capital_info = latest_data.get("capital", {})
    stats = {
        "environment": "BYBIT DEMO",
        "domain": "api-demo.bybit.com",
        "symbol": symbol,
        "leverage_target": latest_data.get("leverage_target", "100x"),
        "leverage_verified": latest_data.get("leverage_verified", "Pending Whitelist"),
        "xrp_price": xrp_price,
        "btc_price": str(ctx_info.get("btc_price", "0")),
        "position_side": pos_side,
        "position_size": pos_size,
        "entry_price": entry_p,
        "margin": margin_val,
        "exposure": exposure_val,
        "unrealized_pnl": unreal_pnl,
        "realized_pnl": real_pnl,
        "gross_pnl": f"{gross_pnl_val:+.4f}",
        "cumulative_fees": f"{cum_fees_val:.4f}",
        "net_pnl": f"{net_pnl_val:+.4f}",
        "fee_drag_pct": f"{fee_drag_pct:.1f}%",
        "profit_factor": str(profit_factor),
        "expectancy": str(expectancy),
        "risk_adjusted_return": str(fin.get("risk_adjusted_return", "0.00")),
        "demo_equity": demo_equity_val,
        "demo_balance": str(capital_info.get("available_balance", cash)),
        "available_balance": str(capital_info.get("available_balance", cash)),
        "deployed_margin": str(capital_info.get("deployed_margin", margin_val)),
        "capital_utilization": str(capital_info.get("utilization_pct", "0.0%")),
        "cumulative_fees": str(perf_info.get("cumulative_fees", "0.0000")),
        "base_order_qty": str(capital_info.get("base_order_qty", "0.0")),
        "max_exposure_qty": str(capital_info.get("max_exposure_qty", "0.0")),
        "win_rate": str(win_rate),
        "max_drawdown": str(max_dd),
        "total_trades": total_trades,
        "direction_stats": direction_stats,
        "direction_diagnostics": direction_diag,
        "direction_policy": {
            "applied": policy.get("applied", False),
            "preferred": policy.get("preferred", "BOTH"),
            "reason": policy.get("reason", ""),
            "context": policy.get("context", {}),
        },
        "last_decision": neural_info.get("side", latest_event.get("side", "HOLD")),
        "last_stimulus": neural_info.get("stimulus", latest_event.get("stimulus", "none")),
        "changed_edges": neural_info.get("memory", {}).get("changed_edges", latest_event.get("changed_edges", 0)),
        "mean_efficacy": neural_info.get("memory", {}).get("mean_efficacy", latest_event.get("mean_efficacy", 1.0)),
        "neural_load": neural_info.get("load_state", "ACTIVE"),
        "btc_context": f"{ctx_info.get('regime', 'NEUTRAL')} ({float(ctx_info.get('btc_change_1m', 0.0) or 0.0):+.2f}%)",
        "eth_context": f"{float(ctx_info.get('eth_change_1m', 0.0) or 0.0):+.2f}%",
        "api_health": latest_data.get("api_health", "CONNECTED (Bybit Demo)"),
        "trading_engine": latest_data.get("trading_engine", "ACTIVE_RUNNING"),
        "current_position": f"{pos_side} {pos_size} {symbol}",
        "total_pnl": real_pnl,
        "active_parameters": active_params,
    }

    cp = checkpoint()
    return {
        "run": RUN.name,
        "now": time.time(),
        "stats": stats,
        "latest": latest_data,
        "events": events,
        "ledger": led,
        "stopped": (RUN / "STOP").exists(),
        "checkpoint": None
        if cp is None
        else {k: cp[k] for k in ["luminance", "r8_light", "efficacy_hist", "efficacy_edges", "brain_ms", "mtime"]},
        "bug_ledger": read_jsonl_tail(RUN / "bug_ledger.jsonl", 30),
        "improvement_ledger": read_jsonl_tail(RUN / "improvement_ledger.jsonl", 30),
    }


class Handler(BaseHTTPRequestHandler):
    def send(self, body, ctype, cache=False):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_range(self, path, ctype):
        # <video> needs byte ranges to seek and loop reliably.
        size = path.stat().st_size
        start, end = 0, size - 1
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:
                start = max(0, size - int(m.group(2)))
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "max-age=3600")
        self.end_headers()
        try:
            with path.open("rb") as f:
                f.seek(start)
                self.wfile.write(f.read(end - start + 1))
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        route = self.path.split("?")[0]
        if route in ("/", "/index.html"):
            return self.send((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if route == "/flies.json":
            return self.send(json.dumps(FLIES).encode(), "application/json")
        if route == "/meta.json":
            return self.send(json.dumps(META).encode(), "application/json", True)
        if route == "/pos.bin":
            return self.send(POS.tobytes(), "application/octet-stream", True)
        if route == "/sc.bin":
            return self.send(SC.tobytes(), "application/octet-stream", True)
        if route == "/hop.bin":
            return self.send(HOP.tobytes(), "application/octet-stream", True)
        if route == "/type.bin":
            return self.send(TYPE.tobytes(), "application/octet-stream", True)
        if route == "/state.json":
            return self.send(json.dumps(state()).encode(), "application/json")
        if route == "/trades.json":
            return self.send(json.dumps(trades_history()).encode(), "application/json")
        if route == "/bug_ledger.json":
            return self.send(json.dumps(read_jsonl_tail(RUN / "bug_ledger.jsonl", 50)).encode(), "application/json")
        if route == "/improvement_ledger.json":
            return self.send(json.dumps(read_jsonl_tail(RUN / "improvement_ledger.jsonl", 50)).encode(), "application/json")
        if route == "/counts.bin":
            cp = checkpoint()
            return self.send(cp["counts"] if cp else b"", "application/octet-stream")
        if route == "/input.png" and (RUN / "latest-input.png").exists():
            return self.send((RUN / "latest-input.png").read_bytes(), "image/png")
        m = re.fullmatch(r"/anim/(buy|sell_profit|sell_loss|hold)\.mp4", route)
        if m and (ANIM_DIR / f"{m.group(1)}.mp4").is_file():
            return self.send_range(ANIM_DIR / f"{m.group(1)}.mp4", "video/mp4")
        self.send_error(404)

    # Read-only dashboard: refuse every method that could change state.
    def refuse(self):
        self.send_error(405, "Read-only dashboard")

    do_POST = do_PUT = do_PATCH = do_DELETE = refuse

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    if not (RUN / "events.jsonl").exists():
        print(f"Note: {RUN} has no events yet; start `python -m stonkfly run` first.", flush=True)
    print(f"Stonkfly dashboard: http://{HOST}:{PORT}  (run: {RUN.name})", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
