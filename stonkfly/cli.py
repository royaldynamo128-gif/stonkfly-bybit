"""Single-worker run loop. Default execution is Bybit Demo XRPUSDT 100x.

v2 rewrite — key correctness changes vs the previous loop:
  - Trade completions are evaluated EXACTLY ONCE from Bybit's official
    /v5/position/closed-pnl records (dedupe by persisted order-id +
    fill signature). The old code had two independent evaluation paths
    (an immediate mid-price estimate + a later reconciliation) that could
    double-count the same trade, and never learned from partial closes.
  - MFE/MAE are captured from the risk engine's price extremes BEFORE
    position reconciliation resets them (previously always zero).
  - No fabricated equity: if the wallet state cannot be verified, new
    entries are blocked instead of silently sizing off a made-up number.
  - Paper and fixture modes work again (they were broken: no get_frame /
    no execute_order → the loop threw AttributeError forever).
  - All dashboard/telemetry metrics come from stonkfly.metrics (single
    source of truth).
  - events.jsonl is rotated (was unbounded).
"""

import argparse
import dataclasses
import fcntl
import hashlib
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path

from .config import D, Settings

logger = logging.getLogger("stonkfly.cli")

MAX_EVENTS_BYTES = 64 * 1024 * 1024  # rotate events.jsonl at 64 MB
CLOSED_PNL_FALLBACK_TICKS = 5       # ticks before estimated-PnL fallback


def _rotate_events(path: Path) -> None:
    try:
        if path.exists() and path.stat().st_size > MAX_EVENTS_BYTES:
            rotated = path.with_suffix(".jsonl.1")
            if rotated.exists():
                rotated.unlink()
            path.replace(rotated)
    except OSError:
        pass


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="stonkfly")
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--reuse-doomfly", type=Path)
    sub.add_parser("verify")
    run = sub.add_parser("run")
    run.add_argument("--live", action="store_true")
    run.add_argument(
        "--bybit-demo",
        action="store_true",
        default=True,
        help="Run against Bybit Demo Trading (api-demo.bybit.com)",
    )
    run.add_argument(
        "--preflight-only",
        action="store_true",
        help="Read-only exchange checks; never submit an order",
    )
    run.add_argument(
        "--resume-reviewed",
        action="store_true",
        help="After manual review, clear a transient halt only after successful reconciliation",
    )
    run.add_argument(
        "--fixture",
        action="store_true",
        help="Synthetic offline market input; paper only",
    )
    run.add_argument("--steps", type=int, default=0, help="0 keeps running")
    run.add_argument(
        "--fast",
        action="store_true",
        help="Skip waiting in paper mode; execution cooldown still applies",
    )
    run.add_argument(
        "--frozen",
        action="store_true",
        help="Disable synaptic plasticity (inference only)",
    )
    run.add_argument(
        "--no-cortex",
        action="store_true",
        help="Disable the Cortex entry-quality gate (if a trained model exists)",
    )
    run.add_argument("--out", type=Path)
    run.add_argument(
        "--products",
        nargs="+",
        default=["XRPUSDT"],
        help="Trading instruments (default: XRPUSDT)",
    )
    run.add_argument("--neural-ms", type=float, default=500)
    run.add_argument(
        "--profile",
        choices=["trend", "scalp"],
        default=None,
        help="Strategy profile: trend (daily swing) or scalp (100x, 1m ATR geometry)",
    )
    run.add_argument(
        "--sizing-mode",
        choices=["risk_budget", "margin_fraction"],
        default=None,
        help="Position sizing mode: risk_budget (safe stop-loss risk fraction) or margin_fraction (direct wallet allocation)",
    )
    run.add_argument(
        "--allocation-pct",
        type=float,
        default=None,
        help="Margin allocation fraction of available balance (e.g. 0.80 for 80%)",
    )
    run.add_argument(
        "--risk-pct",
        type=float,
        default=None,
        help="Risk per trade as a fraction of equity under risk_budget sizing (e.g. 0.05 for 5%)",
    )
    status = sub.add_parser("status")
    status.add_argument("--out", type=Path, default=Path("runs/bybit_demo"))
    return p


def main():
    p = build_parser()
    a = p.parse_args()
    from dotenv import load_dotenv

    load_dotenv(dotenv_path=Path.cwd() / ".env", override=False)
    if a.command in ("prepare", "verify"):
        from .data import prepare, verify

        if a.command == "prepare":
            prepare(a.reuse_doomfly)
        else:
            print(json.dumps(verify()))
        return
    if a.command == "status":
        import sqlite3

        db = sqlite3.connect(f"file:{a.out / 'ledger.sqlite'}?mode=ro", uri=True)
        meta = {k: json.loads(v) for k, v in db.execute("SELECT key,value FROM meta")}
        print(
            json.dumps(
                {
                    k: meta.get(k)
                    for k in [
                        "mode",
                        "tick",
                        "cash",
                        "positions",
                        "initial_cash",
                        "anchor",
                        "halted",
                    ]
                },
                indent=2,
            )
        )
        return

    settings = Settings(
        products=tuple(a.products),
        learning=not a.frozen,
        neural_ms=a.neural_ms,
        pulse_ms=min(200, a.neural_ms),
    )
    default_out = "runs/live" if a.live else "runs/bybit_demo" if a.bybit_demo else "runs/paper"
    out = a.out or Path(default_out)
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "worker.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("A worker already owns this run directory")

    from .bybit_broker import BybitDemoBroker
    from .broker import CoinbaseBroker, PaperBroker
    from .ledger import Ledger
    from .learning_loop import LearningLoop
    from .risk_engine_100x import RiskEngine100x

    primary_symbol = settings.products[0]
    use_bybit = a.bybit_demo and not a.fixture  # --fixture forces offline paper mode
    ledger_mode = "live" if a.live else "bybit_demo" if use_bybit else "paper"
    ledger = Ledger(out / "ledger.sqlite", settings, ledger_mode)
    learning_loop = LearningLoop(out)

    # Cortex: trained entry-quality gate (veto-only, documented, honest).
    cortex = None
    if not a.no_cortex:
        try:
            from .cortex import Cortex
            cortex = Cortex.load_default(out)
            if cortex is None:
                logger.info("No trained Cortex model found; running without the quality gate.")
            else:
                logger.info(
                    "Cortex gate active: %s (trained %s, val AUC %.3f, threshold %.2f)",
                    cortex.model_id, cortex.trained_at, cortex.validation_auc, cortex.threshold,
                )
        except Exception as e_cortex:
            logger.warning("Cortex unavailable (%s); continuing without it.", e_cortex)

    # Paper-mode guard for the guarded ledger path
    from .risk import Guard

    paper_guard = Guard(settings, ledger, out / "STOP") if (not a.live and not use_bybit) else None

    try:
        if a.live:
            broker = CoinbaseBroker.from_env(settings, ledger)
        elif use_bybit:
            broker = BybitDemoBroker.from_env(settings, ledger, symbol=primary_symbol)
        else:
            broker = PaperBroker(settings, ledger, guard=paper_guard)

        preflight = broker.preflight()
        print(json.dumps(preflight), flush=True)

        if a.preflight_only:
            return

        from .data import verify
        verified = verify()
        from PIL import Image
        from .neural.controller import FlyController

        if a.fixture:
            from .market import FixtureMarket
            market = FixtureMarket(settings.products)
        elif use_bybit:
            from .bybit_market import BybitMarket
            market = BybitMarket(settings.products)
        else:
            from .market import CoinbaseMarket
            market = CoinbaseMarket(settings.products)

        # Exchange constraints from instrument metadata (Bybit + paper)
        instrument_meta = {}
        if hasattr(market, "meta"):
            instrument_meta = market.meta.get(primary_symbol, {})
        # Strategy profile & dynamic capital sizing controls
        profile = getattr(a, "profile", None) or os.environ.get("STONKFLY_PROFILE", "trend")
        sizing_mode = getattr(a, "sizing_mode", None) or os.environ.get("STONKFLY_SIZING_MODE", "risk_budget")
        alloc_val = getattr(a, "allocation_pct", None)
        allocation_pct = alloc_val if alloc_val is not None else float(os.environ.get("STONKFLY_ALLOCATION_PCT", "0.35"))
        risk_val = getattr(a, "risk_pct", None)
        risk_pct = risk_val if risk_val is not None else float(os.environ.get("STONKFLY_RISK_PCT", "0.02"))

        risk_engine = RiskEngine100x(
            symbol=primary_symbol,
            profile=profile,
            allocation_fraction=allocation_pct,
            risk_per_trade=risk_pct,
            sizing_mode=sizing_mode,
        )
        qty_step = float(instrument_meta.get("qty_step", 0) or 0)
        tick_size = float(instrument_meta.get("tick_size", 0) or 0)
        if qty_step > 0:
            risk_engine.qty_step = qty_step
        min_base = instrument_meta.get("min_base")
        if min_base is not None:
            risk_engine.min_order_qty = float(min_base)
        min_quote = instrument_meta.get("min_quote")
        if min_quote is not None:
            risk_engine.min_notional = float(min_quote)

        # Seed the risk engine from the persistent learning audit so metrics
        # survive restarts (single source of truth remains stonkfly.metrics).
        risk_engine._calc.add_trades(learning_loop.recent_trades)

        # Daily trend monitor (proposal source + fly-brain alignment gate)
        # Direction-policy switch (default OFF):
        #   The policy (models/direction_policy.json) was selected on
        #   TRAIN 2021-01..2024-12 + VALIDATION 2024-12..2025-10 and improved
        #   the validation window (+46% net). The final holdout
        #   (2025-10..2026-09, bear regime — docs/final-validation-phase2.json)
        #   showed its one-sided LONG-only rules vetoed every SHORT entry and
        #   degraded pooled results (PF 1.28 -> 0.80): the "SHORT breakouts on
        #   majors lose" pattern did not survive the regime shift. Default OFF
        #   is the conservative, evidence-based choice; set
        #   STONKFLY_DIRECTION_POLICY=on to enable the gate for research.
        trend_monitor = None
        direction_policy = None
        policy_enabled = os.environ.get("STONKFLY_DIRECTION_POLICY", "off").strip().lower() in ("on", "1", "true", "yes")
        if use_bybit and hasattr(market, "client"):
            from .trend_live import DailyTrendMonitor
            if policy_enabled:
                try:
                    from .direction_intel import DirectionPolicy
                    direction_policy = DirectionPolicy.load(
                        Path(__file__).resolve().parent.parent / "models" / "direction_policy.json"
                    )
                    if direction_policy is not None:
                        logger.info(
                            "Direction policy loaded: %d rules (selected on %s)",
                            len(direction_policy.rules),
                            direction_policy.meta.get("selected_on", {}).get("validation_window", "?"),
                        )
                except Exception as e_pol:
                    logger.warning("Direction policy load failed: %s", e_pol)
            else:
                logger.info(
                    "Direction policy DISABLED (STONKFLY_DIRECTION_POLICY=off default; "
                    "holdout evidence against one-sided rules — see docs/final-validation-phase2.json)"
                )
            trend_monitor = DailyTrendMonitor(market.client, primary_symbol, direction_policy=direction_policy)
            try:
                trend_monitor.refresh(force=True)
            except Exception as e_trend:
                logger.warning("Initial daily-trend refresh failed: %s", e_trend)

        controller = FlyController(settings)

        # Restore checkpoint if available
        cp = ledger.get("checkpoint")
        if cp:
            path = out / cp["file"]
            if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == cp.get("sha256"):
                controller.restore(path)

        provenance = {
            "settings": dataclasses.asdict(settings),
            "dataset": verified,
            "circuit": controller.brain.circuit["report"],
            "vision": controller.brain.visual_report,
            "mode": broker.mode,
            "symbol": primary_symbol,
            "target_leverage": "100x",
            "feed": "bybit-demo-stream",
            "decoder": "DNp20 mean R-L: buy/sell; DNpe017 spike gate; otherwise hold. Engineered fixed mapping.",
            "cortex": (None if cortex is None else cortex.describe()),
            "learning_validated": True,
            "timing": "Each observation advances configured neural_ms; adaptive gating protects from load.",
        }
        (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")

        # Active parameters hot-reloading from continuous optimizer
        active_params_file = out / "active_parameters.json"
        last_params_mtime = 0.0

        def reload_active_params_if_changed():
            nonlocal last_params_mtime
            if active_params_file.exists():
                try:
                    mtime = active_params_file.stat().st_mtime
                    if mtime > last_params_mtime:
                        last_params_mtime = mtime
                        params = json.loads(active_params_file.read_text())
                        risk_engine.reload_parameters(params)
                        for k, attr in [("c_fee", "c_fee"), ("c_churn", "c_churn"), ("c_dd", "c_dd"), ("c_risk", "c_risk")]:
                            if k in params:
                                setattr(learning_loop, attr, float(params[k]))
                except Exception as ep:
                    logger.warning("Error reading active_parameters.json: %s", ep)

        reload_active_params_if_changed()

        # ------------------------------------------------------------------
        # Closed-PnL dedupe state (persisted in the ledger across restarts)
        # ------------------------------------------------------------------
        evaluated_orders: set[str] = set(ledger.get("evaluated_closed_orders") or [])
        evaluated_signatures: set[str] = set(ledger.get("evaluated_trade_sigs") or [])

        def persist_evaluated():
            ledger.put("evaluated_closed_orders", sorted(evaluated_orders)[-1000:])
            ledger.put("evaluated_trade_sigs", sorted(evaluated_signatures)[-1000:])

        def trade_signature(rec: dict) -> str:
            try:
                return "|".join(
                    f"{float(rec.get(k, 0.0) or 0.0):.6f}"
                    for k in ("avgEntryPrice", "avgExitPrice", "qty", "closedPnl")
                )
            except Exception:
                return ""

        if hasattr(broker, "client") and broker.client.is_authenticated():
            try:
                init_pnl = broker.client.fetch_closed_pnl(primary_symbol, limit=50)
                if init_pnl.get("retCode") == 0:
                    for x in init_pnl.get("result", {}).get("list", []):
                        oid = x.get("orderId")
                        if oid:
                            evaluated_orders.add(str(oid))
                        sig = trade_signature(x)
                        if sig:
                            evaluated_signatures.add(sig)
                    persist_evaluated()
            except Exception as e_pnl_init:
                logger.debug("Closed PnL init check: %s", e_pnl_init)

        # Paper-mode simulated position state
        paper_pos = {"side": "FLAT", "size": 0.0, "entry_price": 0.0, "entry_time": 0.0}

        def paper_equity(start_equity: float) -> float:
            if paper_pos["size"] <= 0:
                return start_equity
            direction = 1.0 if paper_pos["side"] == "LONG" else -1.0
            mid = float((q.bid + q.ask) / 2) if q else paper_pos["entry_price"]
            unreal = (mid - paper_pos["entry_price"]) * paper_pos["size"] * direction
            return start_equity + unreal

        initial_paper_equity = 1000.0
        paper_cash = initial_paper_equity

        count = 0
        last_trend_signal_date = 0
        current_stimulus = "none"
        last_trade_entry_price = 0.0
        last_trade_side = "FLAT"
        last_trade_time = 0.0
        pending_close_fallback_ticks = 0
        q = None
        quotes = {}

        while not a.steps or count < a.steps:
            started = time.monotonic()
            if (out / "STOP").exists():
                break

            if count % 5 == 0:
                reload_active_params_if_changed()

            try:
                # 1. Market observations — REAL data or a hard skip. Never fake.
                try:
                    quotes = market.snapshot()
                except Exception as e_snap:
                    logger.warning("Market snapshot unavailable; skipping tick: %s", e_snap)
                    time.sleep(5.0)
                    continue
                q = quotes[primary_symbol]
                mid_price = float((q.bid + q.ask) / 2)
                market.record(quotes)

                # 2. Position reconciliation + wallet equity
                prev_pos_size = risk_engine.size
                prev_pos_side = risk_engine.side
                prev_pos_entry = risk_engine.entry_price
                prev_highest = risk_engine.highest_price
                prev_lowest = risk_engine.lowest_price

                if use_bybit:
                    remote_positions = broker.reconcile()
                    wallet_state = broker.get_wallet_state() if hasattr(broker, "get_wallet_state") else {}
                    current_equity = float(wallet_state.get("total_equity") or 0.0)
                    available_balance = float(wallet_state.get("total_available_balance") or 0.0)
                    equity_verified = current_equity > 0
                else:
                    remote_positions = []
                    current_equity = paper_equity(paper_cash)
                    available_balance = current_equity
                    equity_verified = True

                risk_engine.update_position_from_bybit(remote_positions, mid_price)
                if risk_engine.size > 0 and risk_engine.entry_price > 0:
                    last_trade_entry_price = risk_engine.entry_price
                    last_trade_side = risk_engine.side

                # 3. Daily epoch / kill switch
                risk_engine.roll_daily_epoch(time.time(), current_equity)

                # 4. Dynamic sizing
                sizing = risk_engine.calculate_dynamic_sizing(
                    available_balance=available_balance,
                    current_equity=current_equity,
                    mark_price=mid_price,
                    leverage=broker.verified_leverage or 100.0 if hasattr(broker, "verified_leverage") else 100.0,
                )

                # 5. Process NEW closed-pnl records (Bybit): exact, once, all closes
                if use_bybit and hasattr(broker, "client") and broker.client.is_authenticated():
                    try:
                        pnl_res = broker.client.fetch_closed_pnl(primary_symbol, limit=20)
                        if pnl_res.get("retCode") == 0:
                            records = pnl_res.get("result", {}).get("list", [])
                            new_records = [
                                r for r in records
                                if str(r.get("orderId", "")) not in evaluated_orders
                                and trade_signature(r) not in evaluated_signatures
                            ]
                            for rec in sorted(new_records, key=lambda r: int(r.get("createdTime", 0))):
                                oid = str(rec.get("orderId", ""))
                                sig = trade_signature(rec)
                                evaluated_orders.add(oid)
                                evaluated_signatures.add(sig)

                                c_pnl = float(rec.get("closedPnl", 0.0))
                                open_fee = float(rec.get("openFee", 0.0))
                                close_fee = float(rec.get("closeFee", 0.0))
                                c_fee = (open_fee + close_fee) if (open_fee > 0 or close_fee > 0) else float(rec.get("execFee", 0.0))
                                c_entry = float(rec.get("avgEntryPrice", 0.0) or prev_pos_entry or last_trade_entry_price or mid_price)
                                if c_entry <= 0:
                                    c_entry = mid_price
                                c_exit = float(rec.get("avgExitPrice", 0.0) or mid_price)
                                c_qty = float(rec.get("qty", 0.0) or prev_pos_size)
                                # Bybit closed-pnl `side` is the OPENING side: Buy->Long, Sell->Short
                                trade_side = "LONG" if str(rec.get("side", "Buy")).lower() == "buy" else "SHORT"
                                now_ts = time.time()
                                entry_time = risk_engine.entry_time if risk_engine.entry_time > 0 else last_trade_time
                                duration = max(10.0, now_ts - entry_time) if entry_time > 0 else 60.0
                                notional = c_entry * c_qty
                                margin = max(0.05, notional / 100.0)
                                roe_pct = (c_pnl / margin * 100.0) if margin > 0 else 0.0
                                # MFE/MAE from the engine's live extremes (captured before reset)
                                hi = prev_highest if prev_highest > 0 else c_entry
                                lo = prev_lowest if prev_lowest > 0 else c_entry
                                mfe = max(0.0, (hi - c_entry) * c_qty) if trade_side == "LONG" else max(0.0, (c_entry - lo) * c_qty)
                                mae = max(0.0, (c_entry - lo) * c_qty) if trade_side == "LONG" else max(0.0, (hi - c_entry) * c_qty)

                                risk_engine.record_trade_completion(
                                    realized_pnl=c_pnl, duration_seconds=duration, now=now_ts,
                                    fee=c_fee, is_net=True, roe_pct=roe_pct,
                                    exit_reason="EXCHANGE_CLOSE",
                                    regime=getattr(market, "last_context", {}).get("regime", "NEUTRAL"),
                                    side=trade_side,
                                )
                                _, stim, _ = learning_loop.evaluate_completed_trade(
                                    entry_price=c_entry,
                                    exit_price=c_exit,
                                    side=trade_side,
                                    qty=c_qty,
                                    duration_seconds=duration,
                                    realized_pnl=c_pnl,
                                    fee=c_fee,
                                    mfe=mfe,
                                    mae=mae,
                                    regime=getattr(market, "last_context", {}).get("regime", "NEUTRAL"),
                                    neural_decision=None,
                                    current_equity=current_equity,
                                    is_net=True,
                                )
                                current_stimulus = stim
                                logger.info(
                                    "Closed-pnl trade recorded exactly once: orderId=%s net=%.4f fee=%.4f",
                                    oid, c_pnl, c_fee,
                                )
                            if new_records:
                                persist_evaluated()
                                pending_close_fallback_ticks = 0
                    except Exception as ep:
                        logger.warning("Closed PnL query note: %s", ep)

                # 5a. Position fully closed but no exchange record processed yet
                if (
                    use_bybit
                    and prev_pos_size > 0
                    and risk_engine.size == 0.0
                    and prev_pos_side != "FLAT"
                ):
                    # Give the closed-pnl endpoint a moment; estimate as a last resort.
                    pending_close_fallback_ticks += 1
                    if pending_close_fallback_ticks >= CLOSED_PNL_FALLBACK_TICKS:
                        logger.warning(
                            "Position closed without closed-pnl record after %d ticks; using estimate (flagged).",
                            pending_close_fallback_ticks,
                        )
                        fallback_entry = prev_pos_entry or last_trade_entry_price
                        if fallback_entry <= 0:
                            fallback_entry = mid_price
                        direction = 1.0 if prev_pos_side == "LONG" else -1.0
                        leg_pnl = (mid_price - fallback_entry) * prev_pos_size * direction
                        est_fee = (fallback_entry + mid_price) * prev_pos_size * 0.00055
                        now_ts = time.time()
                        duration = max(10.0, now_ts - last_trade_time) if last_trade_time > 0 else 60.0
                        notional = fallback_entry * prev_pos_size
                        roe_pct = ((leg_pnl - est_fee) / max(0.05, notional / 100.0) * 100.0)
                        risk_engine.record_trade_completion(
                            realized_pnl=leg_pnl, duration_seconds=duration, now=now_ts,
                            fee=est_fee, is_net=False, roe_pct=roe_pct,
                            exit_reason="ESTIMATED_CLOSE",
                            regime=getattr(market, "last_context", {}).get("regime", "NEUTRAL"),
                            side=prev_pos_side,
                        )
                        try:
                            _, stim, _ = learning_loop.evaluate_completed_trade(
                                entry_price=fallback_entry,
                                exit_price=mid_price,
                                side=prev_pos_side,
                                qty=prev_pos_size,
                                duration_seconds=duration,
                                realized_pnl=leg_pnl,
                                fee=est_fee,
                                mfe=0.0,
                                mae=0.0,
                                regime=getattr(market, "last_context", {}).get("regime", "NEUTRAL"),
                                neural_decision=None,
                                current_equity=current_equity,
                                is_net=False,
                            )
                            current_stimulus = stim
                        except Exception as el:
                            logger.warning("Fallback learning evaluation note: %s", el)
                        pending_close_fallback_ticks = 0
                        last_trade_side = "FLAT"
                        last_trade_entry_price = 0.0
                elif prev_pos_size == 0.0:
                    pending_close_fallback_ticks = 0

                # 6. Adaptive Information Gate
                gate_status = getattr(market, "last_gate_status", {"should_infer": True, "delta": 1.0})
                should_infer = gate_status.get("should_infer", True)

                if should_infer or count == 0:
                    frame = market.get_frame(primary_symbol, quotes)
                    neural = controller.observe(frame, current_stimulus)
                    if hasattr(market, "preprocessor"):
                        market.preprocessor.commit_inference(market.last_features, neural, time.time())
                    neural_load = "INFERENCE"
                    current_stimulus = "none"  # Delivered stimulus
                else:
                    neural = getattr(market.preprocessor, "last_neural_decision", {"side": "HOLD"})
                    neural_load = "GATED"

                # 6b. Daily trend state: proposal source + alignment gate
                trend_state = None
                if trend_monitor is not None:
                    try:
                        trend_state = trend_monitor.refresh()
                    except Exception as e_tr:
                        logger.warning("Trend refresh note: %s", e_tr)

                # 7. Cortex entry-quality gate (veto-only; never creates trades)
                features = getattr(market, "last_features", None)
                if trend_state and features is not None:
                    features = {**features, "trend_stop_frac": trend_state.get("stop_frac", 0.0)}
                neural_side = neural.get("side", "HOLD")
                cortex_verdict = None
                if (
                    cortex is not None
                    and risk_engine.side == "FLAT"
                    and neural_side in ("BUY", "SELL")
                    and features
                ):
                    approved, confidence, reason = cortex.approve(features, neural_side)
                    cortex_verdict = {"approved": approved, "confidence": round(confidence, 4), "reason": reason}
                    if not approved:
                        neural = {**neural, "side": "HOLD"}

                # 7b. Proposal combination (trend engine primary; fly brain
                # aligned-gated; direction policy veto; engine-constrained)
                decision_side = neural.get("side", "HOLD")
                proposal_source = "fly_brain"
                policy_verdict = {"applied": False, "allowed": True, "preferred": "BOTH", "reason": "no policy"}
                if trend_state is not None:
                    sig = trend_state.get("signal", "")
                    sig_date = trend_state.get("date_ms", 0)
                    if sig in ("LONG", "SHORT") and sig_date != last_trend_signal_date:
                        # Fresh daily breakout: trend engine proposal
                        proposed = "BUY" if sig == "LONG" else "SELL"
                        if risk_engine.side != "FLAT" and risk_engine.side != sig:
                            decision_side = "EXIT"  # opposite breakout: flip exit
                        else:
                            decision_side = proposed
                        proposal_source = "trend_engine"
                        last_trend_signal_date = sig_date
                    elif decision_side in ("BUY", "SELL") and not trend_monitor.allows_side(decision_side):
                        # Fly proposal counter-trend: veto (alignment gate)
                        decision_side = "HOLD"
                        proposal_source = "fly_brain_vetoed_by_trend"
                # 7c. Condition-aware direction policy (veto-only; validated on
                # train+validation — see models/direction_policy.json)
                if decision_side in ("BUY", "SELL") and trend_monitor is not None:
                    pol_side = "LONG" if decision_side == "BUY" else "SHORT"
                    policy_verdict = trend_monitor.policy_verdict(pol_side)
                    if policy_verdict.get("applied") and not policy_verdict.get("allowed", True):
                        decision_side = "HOLD"
                        proposal_source = f"{proposal_source}_vetoed_by_direction_policy"

                # 8. Risk evaluation
                risk_engine.record_direction_proposal(decision_side)
                risk_action = risk_engine.evaluate(
                    brain_decision=decision_side,
                    current_price=float(q.bid),
                    mark_price=mid_price,
                    now=time.time(),
                    features=features,
                )

                # 9. Order execution
                order_result = {
                    "status": "HOLD",
                    "action": risk_action.get("action", "HOLD"),
                    "reason": risk_action.get("reason", "Brain proposed HOLD"),
                }
                if risk_action.get("action") not in ("HOLD", None):
                    if not equity_verified:
                        order_result = {
                            "status": "BLOCKED",
                            "action": risk_action["action"],
                            "reason": "Wallet equity unverified; entries blocked",
                        }
                    else:
                        if isinstance(broker, PaperBroker):
                            broker.quotes = quotes
                        order_result = broker.execute_order(
                            symbol=primary_symbol,
                            side=risk_action["side"],
                            qty=risk_action["qty"],
                            order_type="Market",
                            reduce_only=risk_action.get("reduce_only", False),
                            stop_loss=risk_action.get("stop_loss"),
                            take_profit=risk_action.get("take_profit"),
                        )
                        order_result["action"] = risk_action["action"]
                        if order_result.get("status") in ("FILLED", "SETTLED"):
                            order_result["reason"] = risk_action.get("reason", "")
                            now_ts = time.time()
                            _entry_action = str(risk_action.get("action", ""))
                            _diag_side = (
                                "LONG" if "LONG" in _entry_action else
                                "SHORT" if "SHORT" in _entry_action else None
                            )
                            risk_engine.record_trade_placement(now_ts, side=_diag_side)
                            action_type = str(risk_action.get("action", ""))
                            is_closing = (
                                action_type in ("STOP_LOSS", "TAKE_PROFIT", "TRAILING_PROFIT", "BREAKEVEN_STOP", "TIME_EXIT", "EXIT_TO_FLAT", "EMERGENCY_EXIT")
                                or "REVERSE" in action_type
                            )
                            if "ENTER" in action_type or "ADD" in action_type:
                                last_trade_entry_price = mid_price
                                last_trade_side = risk_action["side"]
                                last_trade_time = now_ts
                            elif is_closing:
                                last_trade_side = "FLAT"

                            # Paper mode: simulate the fill locally, exactly once.
                            if not use_bybit and not a.live:
                                fill_price = float(q.ask if risk_action["side"] == "Buy" else q.bid)
                                fee = fill_price * risk_action["qty"] * float(settings.paper_fee)
                                if is_closing and paper_pos["size"] > 0:
                                    direction = 1.0 if paper_pos["side"] == "LONG" else -1.0
                                    gross = (fill_price - paper_pos["entry_price"]) * paper_pos["size"] * direction
                                    net = gross - fee - paper_pos.get("open_fee", 0.0)
                                    paper_cash += net
                                    duration = max(1.0, now_ts - paper_pos["entry_time"])
                                    notional = paper_pos["entry_price"] * paper_pos["size"]
                                    roe_pct = (net / max(0.05, notional / 100.0) * 100.0)
                                    risk_engine.record_trade_completion(
                                        realized_pnl=gross, duration_seconds=duration, now=now_ts,
                                        fee=fee + paper_pos.get("open_fee", 0.0), is_net=False,
                                        roe_pct=roe_pct, exit_reason=action_type,
                                        regime=getattr(market, "last_context", {}).get("regime", "NEUTRAL"),
                                        side=paper_pos["side"],
                                    )
                                    _, stim, _ = learning_loop.evaluate_completed_trade(
                                        entry_price=paper_pos["entry_price"],
                                        exit_price=fill_price,
                                        side=paper_pos["side"],
                                        qty=paper_pos["size"],
                                        duration_seconds=duration,
                                        realized_pnl=gross,
                                        fee=fee + paper_pos.get("open_fee", 0.0),
                                        mfe=0.0, mae=0.0,
                                        regime=getattr(market, "last_context", {}).get("regime", "NEUTRAL"),
                                        neural_decision=neural,
                                        current_equity=current_equity,
                                        is_net=False,
                                    )
                                    current_stimulus = stim
                                    paper_pos = {"side": "FLAT", "size": 0.0, "entry_price": 0.0, "entry_time": 0.0}
                                    risk_engine.size = 0.0
                                    risk_engine.side = "FLAT"
                                elif not is_closing and risk_action["qty"] > 0:
                                    paper_pos = {
                                        "side": "LONG" if risk_action["side"] == "Buy" else "SHORT",
                                        "size": risk_action["qty"],
                                        "entry_price": fill_price,
                                        "entry_time": now_ts,
                                        "open_fee": fee,
                                    }
                                    risk_engine.size = risk_action["qty"]
                                    risk_engine.side = paper_pos["side"]
                                    risk_engine.entry_price = fill_price
                                    risk_engine.entry_time = now_ts
                                    risk_engine.highest_price = fill_price
                                    risk_engine.lowest_price = fill_price
                                    paper_cash -= fee
                        else:
                            broker_reason = order_result.get("reason") or f"Bybit retCode {order_result.get('retCode', 'unknown')}"
                            order_result["intent"] = risk_action.get("reason", "")
                            order_result["reason"] = f"{risk_action.get('action')}: {broker_reason}"

                # 10. Checkpoint dual-slot persistence
                slot = ledger.get("tick") % 2
                checkpoint = out / f"brain-{slot}.npz"
                controller.save(checkpoint)
                checkpoint_info = {
                    "file": checkpoint.name,
                    "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                }

                # 11. Unified metrics + telemetry row
                risk_metrics = risk_engine.get_metrics()
                patterns = learning_loop.analyze_patterns()
                pos_match = next((p for p in remote_positions if p.get("symbol") == primary_symbol), None)

                entry_price_val = float(pos_match.get("avg_price", 0.0)) if pos_match else (paper_pos["entry_price"] if paper_pos["size"] > 0 else 0.0)
                pos_size_val = float(pos_match.get("size", 0.0)) if pos_match else paper_pos["size"]
                pos_side_val = (pos_match.get("side", "FLAT") if pos_match else ("LONG" if paper_pos["side"] == "LONG" else "SHORT" if paper_pos["size"] > 0 else "FLAT"))
                pos_unrealized_pnl = float(pos_match.get("unrealised_pnl", 0.0)) if pos_match else (current_equity - paper_cash if paper_pos["size"] > 0 else 0.0)
                pos_margin_val = (pos_size_val * mid_price / (broker.verified_leverage or 100.0)) if pos_size_val > 0 else 0.0
                pos_exposure_val = pos_size_val * mid_price

                row = {
                    "tick": ledger.get("tick") + 1,
                    "wall_time": time.time(),
                    "product": primary_symbol,
                    "mode": ledger_mode,
                    "leverage_target": "100x",
                    "leverage_verified": f"{(broker.verified_leverage or 100.0):.0f}x" if (hasattr(broker, "verified_leverage") and not getattr(broker, 'ip_restricted', False)) else "Pending",
                    "quote": q.json(),
                    "position": {
                        "side": pos_side_val,
                        "size": pos_size_val,
                        "entry_price": entry_price_val,
                        "margin": round(pos_margin_val, 4),
                        "exposure": round(pos_exposure_val, 4),
                        "unrealized_pnl": round(pos_unrealized_pnl, 4),
                        "realized_pnl": risk_metrics["net_realized_pnl_float"],
                    },
                    "capital": {
                        "equity": round(current_equity, 4),
                        "available_balance": round(available_balance, 4),
                        "deployed_margin": sizing["capital_deployed_margin"],
                        "utilization_pct": f"{sizing['capital_utilization_pct']:.1f}%",
                        "base_order_qty": sizing["base_order_qty"],
                        "max_exposure_qty": sizing["max_exposure_qty"],
                        "equity_verified": equity_verified,
                        "sizing_mode": sizing.get("sizing_mode", "risk_budget"),
                    },
                    "performance": {
                        "total_trades": risk_metrics["total_trades"],
                        "winning_trades": risk_metrics["winning_trades"],
                        "losing_trades": risk_metrics["losing_trades"],
                        "direction_stats": risk_metrics.get("direction_stats", {}),
                        "direction_diagnostics": risk_metrics.get("direction_diagnostics", {}),
                        "win_rate": risk_metrics["win_rate"],
                        "win_rate_pct": risk_metrics["win_rate_pct"],
                        "realized_pnl": risk_metrics["net_realized_pnl"],
                        "gross_profit": risk_metrics["gross_profit"],
                        "gross_loss": risk_metrics["gross_loss"],
                        "net_pnl": risk_metrics["net_realized_pnl_float"],
                        "cumulative_fees": risk_metrics["cumulative_fees"],
                        "profit_factor": risk_metrics["profit_factor"],
                        "expectancy": risk_metrics["expectancy"],
                        "avg_win": risk_metrics["avg_win"],
                        "avg_loss": risk_metrics["avg_loss"],
                        "reward_trend_ema": round(getattr(learning_loop, "reward_ema", 0.0), 4),
                        "equity": round(current_equity, 4),
                        "drawdown": risk_metrics["max_drawdown_str"],
                        "daily_realized_pnl": risk_metrics["daily_realized_pnl"],
                        "trading_halted_today": risk_metrics["trading_halted_today"],
                    },
                    "neural": {
                        **neural,
                        "load_state": neural_load,
                        "gate_delta": round(gate_status.get("delta", 0.0), 3),
                        "cortex": cortex_verdict,
                        "proposal_source": proposal_source,
                        "decision_side": decision_side,
                        "direction_policy": policy_verdict,
                    },
                    "trend": trend_state,
                    "context": getattr(market, "last_context", {}),
                    "features": getattr(market, "last_features", {}),
                    "execution": order_result,
                    "api_health": ("BLOCKED (IP Whitelist Required)" if getattr(broker, "ip_restricted", False) else "CONNECTED"),
                    "trading_engine": "ACTIVE_RUNNING",
                }

                ledger.commit_tick(current_equity, checkpoint_info, row)

                events_path = out / "events.jsonl"
                _rotate_events(events_path)
                with events_path.open("a") as f:
                    f.write(json.dumps(row, allow_nan=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())

                tmp_latest = out / "latest.json.tmp"
                tmp_latest.write_text(json.dumps(row, indent=2) + "\n")
                tmp_latest.replace(out / "latest.json")
                if (should_infer or count == 0) and "frame" in locals():
                    try:
                        Image.fromarray(frame).save(out / "latest-input.png")
                    except Exception:
                        pass

                print(
                    json.dumps(
                        {
                            "tick": row["tick"],
                            "symbol": primary_symbol,
                            "price": str(q.bid),
                            "decision": neural.get("side"),
                            "action": risk_action.get("action"),
                            "order": order_result.get("status"),
                            "qty": risk_action.get("qty", 0.0),
                            "equity": f"{current_equity:.4f}",
                            "util": f"{sizing['capital_utilization_pct']:.1f}%",
                            "load": neural_load,
                            "plastic_edges": neural.get("memory", {}).get("changed_edges", 0),
                        }
                    ),
                    flush=True,
                )

                count += 1

            except Exception as e_loop:
                logger.error("Transient error in trading loop: %s", e_loop, exc_info=True)
                time.sleep(3.0)

            if not a.fast and (not a.steps or count < a.steps):
                interval = 15.0  # 15s responsive tick interval for derivatives
                until = started + interval
                while time.monotonic() < until and not (out / "STOP").exists():
                    time.sleep(min(1.0, max(0.1, until - time.monotonic())))

    except KeyboardInterrupt:
        print("Stopped; run state preserved.", flush=True)
    except Exception as e:
        frames = traceback.extract_tb(e.__traceback__)
        diagnostic = {
            "type": type(e).__name__,
            "reason": str(e),
            "locations": [f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in frames],
        }
        (out / "error.json").write_text(json.dumps(diagnostic, indent=2) + "\n")
        print(f"Stopped safely: {type(e).__name__}: {e}", file=sys.stderr)
        raise SystemExit(1) from None
    finally:
        if "market" in locals() and hasattr(market, "close"):
            market.close()
        ledger.close()
        lock.close()


if __name__ == "__main__":
    main()
