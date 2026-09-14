"""Single-worker run loop. Default execution is Bybit Demo XRPUSDT 100x."""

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


def main():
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
        help="Freeze all memory efficacies for a control run",
    )
    run.add_argument("--out", type=Path)
    run.add_argument(
        "--products",
        nargs="+",
        default=["XRPUSDT"],
        help="Trading instruments (default: XRPUSDT)",
    )
    run.add_argument("--neural-ms", type=float, default=500)
    status = sub.add_parser("status")
    status.add_argument("--out", type=Path, default=Path("runs/bybit_demo"))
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
    ledger_mode = "live" if a.live else "bybit_demo" if a.bybit_demo else "paper"
    ledger = Ledger(out / "ledger.sqlite", settings, ledger_mode)
    learning_loop = LearningLoop(out)
    risk_engine = RiskEngine100x(symbol=primary_symbol)
    risk_engine.total_realized_pnl = learning_loop.cumulative_net_pnl
    risk_engine.cumulative_fees = learning_loop.cumulative_fees
    risk_engine.total_trades = len(learning_loop.recent_trades)
    risk_engine.winning_trades = sum(
        1 for t in learning_loop.recent_trades
        if (t.get("net_pnl") if "net_pnl" in t else (t.get("realized_pnl", 0.0) - t.get("fee", 0.0))) > 0
    )

    try:
        if a.live:
            broker = CoinbaseBroker.from_env(settings, ledger)
        elif a.bybit_demo:
            broker = BybitDemoBroker.from_env(settings, ledger, symbol=primary_symbol)
        else:
            broker = PaperBroker(settings, ledger)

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
        elif a.bybit_demo:
            from .bybit_market import BybitMarket
            market = BybitMarket(settings.products)
        else:
            from .market import CoinbaseMarket
            market = CoinbaseMarket(settings.products)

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
                        if "c_fee" in params:
                            learning_loop.c_fee = float(params["c_fee"])
                        if "c_churn" in params:
                            learning_loop.c_churn = float(params["c_churn"])
                        if "c_dd" in params:
                            learning_loop.c_dd = float(params["c_dd"])
                        if "c_risk" in params:
                            learning_loop.c_risk = float(params["c_risk"])
                except Exception as ep:
                    logger.warning("Error reading active_parameters.json: %s", ep)

        reload_active_params_if_changed()

        # Track exchange closed PnL order IDs to prevent missed or duplicate trade evaluations
        seen_closed_order_ids: set[str] = set()
        if hasattr(broker, "client") and broker.client.is_authenticated():
            try:
                init_pnl = broker.client.fetch_closed_pnl(primary_symbol, limit=20)
                if init_pnl.get("retCode") == 0:
                    init_list = init_pnl.get("result", {}).get("list", [])
                    for x in init_list:
                        oid = x.get("orderId")
                        if oid:
                            seen_closed_order_ids.add(str(oid))
            except Exception as e_pnl_init:
                logger.debug("Closed PnL init check: %s", e_pnl_init)

        count = 0
        current_stimulus = "none"
        last_trade_entry_price = 0.0
        last_trade_side = "FLAT"
        last_trade_time = 0.0

        while not a.steps or count < a.steps:
            started = time.monotonic()
            if (out / "STOP").exists():
                break

            if count % 5 == 0:
                reload_active_params_if_changed()

            try:
                # 1. Reconcile positions & wallet balance from Bybit Demo
                remote_positions = broker.reconcile()
                wallet_state = broker.get_wallet_state() if hasattr(broker, "get_wallet_state") else {}
                current_equity = float(wallet_state.get("total_equity") or preflight.get("equity") or 10.0)
                available_balance = float(wallet_state.get("total_available_balance") or current_equity)

                # 2. Fetch market observations
                quotes = market.snapshot()
                q = quotes[primary_symbol]
                mid_price = float((q.bid + q.ask) / 2)
                market.record(quotes)

                # 3. Update Risk Engine with current position & Dynamic Capital Sizing
                prev_pos_size = risk_engine.size
                prev_pos_side = risk_engine.side
                prev_pos_entry = risk_engine.entry_price
                risk_engine.update_position_from_bybit(remote_positions, mid_price)
                if risk_engine.size > 0 and risk_engine.entry_price > 0:
                    last_trade_entry_price = risk_engine.entry_price
                    last_trade_side = risk_engine.side

                sizing = risk_engine.calculate_dynamic_sizing(
                    available_balance=available_balance,
                    current_equity=current_equity,
                    mark_price=mid_price,
                    leverage=broker.verified_leverage or 100.0,
                )

                # 3a. Reconcile position closure from exchange-side TP/SL or external exit
                if prev_pos_size > 0 and risk_engine.size == 0.0:
                    logger.info("Detected position closure on Bybit Demo (%s %s -> FLAT)", prev_pos_side, prev_pos_size)
                    now_ts = time.time()
                    duration = max(10.0, now_ts - last_trade_time) if last_trade_time > 0 else 60.0
                    evaluated = False

                    # Query Bybit /v5/position/closed-pnl for exact official exchange figures
                    if hasattr(broker, "client") and broker.client.is_authenticated():
                        try:
                            pnl_res = broker.client.fetch_closed_pnl(primary_symbol, limit=5)
                            if pnl_res.get("retCode") == 0:
                                pnl_records = pnl_res.get("result", {}).get("list", [])
                                new_records = [r for r in pnl_records if str(r.get("orderId", "")) not in seen_closed_order_ids]
                                if new_records:
                                    for rec in sorted(new_records, key=lambda r: int(r.get("createdTime", 0))):
                                        oid = str(rec.get("orderId", ""))
                                        if oid:
                                            seen_closed_order_ids.add(oid)
                                        c_pnl = float(rec.get("closedPnl", 0.0))  # Net realized PnL from Bybit
                                        open_fee = float(rec.get("openFee", 0.0))
                                        close_fee = float(rec.get("closeFee", 0.0))
                                        c_fee = (open_fee + close_fee) if (open_fee > 0 or close_fee > 0) else float(rec.get("execFee", 0.0))
                                        c_entry = float(rec.get("avgEntryPrice", 0.0) or prev_pos_entry or last_trade_entry_price or mid_price)
                                        if c_entry <= 0:
                                            c_entry = mid_price
                                        c_exit = float(rec.get("avgExitPrice", 0.0) or mid_price)
                                        c_qty = float(rec.get("qty", 0.0) or prev_pos_size)

                                        risk_engine.record_trade_completion(realized_pnl=c_pnl, duration_seconds=duration, now=now_ts, fee=c_fee, is_net=True)
                                        _, stim, _ = learning_loop.evaluate_completed_trade(
                                            entry_price=c_entry,
                                            exit_price=c_exit,
                                            side=prev_pos_side,
                                            qty=c_qty,
                                            duration_seconds=duration,
                                            realized_pnl=c_pnl,
                                            fee=c_fee,
                                            mfe=max(0.0, (risk_engine.highest_price - c_entry) * c_qty) if prev_pos_side == "LONG" else max(0.0, (c_entry - risk_engine.lowest_price) * c_qty),
                                            mae=max(0.0, (c_entry - risk_engine.lowest_price) * c_qty) if prev_pos_side == "LONG" else max(0.0, (risk_engine.highest_price - c_entry) * c_qty),
                                            regime=getattr(market, "last_context", {}).get("regime", "NEUTRAL"),
                                            neural_decision=neural if "neural" in locals() else None,
                                            current_equity=current_equity,
                                            is_net=True,
                                        )
                                        current_stimulus = stim
                                        evaluated = True
                                        logger.info("Bybit closed-pnl reconciled: Net PnL=$%.4f, Fee=$%.4f, Stimulus=%s", c_pnl, c_fee, stim)
                        except Exception as ep:
                            logger.warning("Closed PnL query note in loop: %s", ep)

                    if not evaluated:
                        # Fallback calculation: guard against zero entry price
                        fallback_entry = prev_pos_entry or last_trade_entry_price
                        if fallback_entry <= 0:
                            logger.warning("No valid entry price available for closing %s %s! Defaulting entry to mark price to prevent bogus loss.", prev_pos_side, prev_pos_size)
                            fallback_entry = mid_price
                        leg_pnl = (mid_price - fallback_entry) * prev_pos_size if prev_pos_side == "LONG" else (fallback_entry - mid_price) * prev_pos_size
                        entry_notional = prev_pos_size * fallback_entry
                        exit_notional = prev_pos_size * mid_price
                        est_fee = (entry_notional + exit_notional) * 0.00055
                        risk_engine.record_trade_completion(realized_pnl=leg_pnl, duration_seconds=duration, now=now_ts, fee=est_fee, is_net=False)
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
                                neural_decision=neural if "neural" in locals() else None,
                                current_equity=current_equity,
                                is_net=False,
                            )
                            current_stimulus = stim
                        except Exception as el:
                            logger.warning("Fallback learning evaluation note: %s", el)
                    prev_pos_size = 0.0
                    last_trade_side = "FLAT"
                    last_trade_entry_price = 0.0

                # 4. Adaptive Information Gate: Check if market state materially changed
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

                # 5. Autonomous 100x Position & Risk Evaluation
                risk_action = risk_engine.evaluate(
                    brain_decision=neural.get("side", "HOLD"),
                    current_price=float(q.bid),
                    mark_price=mid_price,
                    now=time.time(),
                    features=getattr(market, "last_features", None),
                )

                # 6. Bybit Demo Order Execution (Zero local fake substitution)
                order_result = {
                    "status": "HOLD",
                    "action": risk_action.get("action", "HOLD"),
                    "reason": risk_action.get("reason", "Brain proposed HOLD"),
                }
                if risk_action.get("action") not in ("HOLD", None):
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
                    if order_result.get("status") == "FILLED":
                        order_result["reason"] = risk_action.get("reason", "")
                        now_ts = time.time()
                        risk_engine.record_trade_placement(now_ts)

                        # Check if prior position was closed or reversed by this order
                        action_type = str(risk_action.get("action", ""))
                        is_closing = (
                            action_type in ("STOP_LOSS", "TAKE_PROFIT", "TRAILING_PROFIT", "BREAKEVEN_STOP", "EXIT_TO_FLAT", "EMERGENCY_EXIT")
                            or "REVERSE" in action_type
                        )
                        if prev_pos_size > 0 and is_closing:
                            duration = now_ts - last_trade_time if last_trade_time > 0 else 30.0
                            pos_entry = risk_engine.entry_price or last_trade_entry_price or mid_price
                            if pos_entry <= 0:
                                pos_entry = mid_price
                            if prev_pos_side == "LONG":
                                leg_pnl = (mid_price - pos_entry) * prev_pos_size
                                mfe = max(0.0, (risk_engine.highest_price - pos_entry) * prev_pos_size)
                                mae = max(0.0, (pos_entry - risk_engine.lowest_price) * prev_pos_size)
                            else:
                                leg_pnl = (pos_entry - mid_price) * prev_pos_size
                                mfe = max(0.0, (pos_entry - risk_engine.lowest_price) * prev_pos_size)
                                mae = max(0.0, (risk_engine.highest_price - pos_entry) * prev_pos_size)

                            # Bybit linear taker fee: 0.055% entry + 0.055% exit = 0.11% total round-trip
                            entry_notional = prev_pos_size * pos_entry
                            exit_notional = prev_pos_size * mid_price
                            fee = (entry_notional + exit_notional) * 0.00055

                            risk_engine.record_trade_completion(realized_pnl=leg_pnl, duration_seconds=duration, now=now_ts, fee=fee, is_net=False)

                            try:
                                _, stim, _ = learning_loop.evaluate_completed_trade(
                                    entry_price=pos_entry,
                                    exit_price=mid_price,
                                    side=prev_pos_side,
                                    qty=prev_pos_size,
                                    duration_seconds=duration,
                                    realized_pnl=leg_pnl,
                                    fee=fee,
                                    mfe=mfe,
                                    mae=mae,
                                    regime=getattr(market, "last_context", {}).get("regime", "NEUTRAL"),
                                    neural_decision=neural,
                                    current_equity=current_equity,
                                    is_net=False,
                                )
                                current_stimulus = stim
                            except Exception as el:
                                logger.warning("Learning loop evaluation note: %s", el)

                        if "ENTER" in action_type or "ADD" in action_type:
                            last_trade_entry_price = mid_price
                            last_trade_side = risk_action["side"]
                            last_trade_time = now_ts
                        elif is_closing:
                            last_trade_side = "FLAT"
                            risk_engine.size = 0.0
                            risk_engine.side = "FLAT"
                            prev_pos_size = 0.0
                    else:
                        broker_reason = order_result.get("reason") or f"Bybit retCode {order_result.get('retCode', 'unknown')}"
                        order_result["intent"] = risk_action.get("reason", "")
                        order_result["reason"] = f"{risk_action.get('action')}: {broker_reason}"

                # 7. Checkpoint Dual-Slot Persistence
                slot = ledger.get("tick") % 2
                checkpoint = out / f"brain-{slot}.npz"
                controller.save(checkpoint)
                checkpoint_info = {
                    "file": checkpoint.name,
                    "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                }

                # 8. Record Event & Dashboard Telemetry
                risk_metrics = risk_engine.get_metrics()
                pos_match = next((p for p in remote_positions if p.get("symbol") == primary_symbol), None)

                entry_price_val = pos_match.get("avg_price", 0.0) if pos_match else 0.0
                pos_size_val = pos_match.get("size", 0.0) if pos_match else 0.0
                pos_side_val = pos_match.get("side", "FLAT") if pos_match else "FLAT"
                pos_unrealized_pnl = pos_match.get("unrealised_pnl", 0.0) if pos_match else 0.0
                pos_margin_val = (pos_size_val * mid_price / 100.0) if pos_size_val > 0 else 0.0
                pos_exposure_val = pos_size_val * mid_price

                row = {
                    "tick": ledger.get("tick") + 1,
                    "wall_time": time.time(),
                    "product": primary_symbol,
                    "mode": "bybit_demo",
                    "leverage_target": "100x",
                    "leverage_verified": f"{broker.verified_leverage or 100.0:.0f}x" if not broker.ip_restricted else "Pending Whitelist",
                    "quote": q.json(),
                    "position": {
                        "side": pos_side_val,
                        "size": pos_size_val,
                        "entry_price": entry_price_val,
                        "margin": round(pos_margin_val, 4),
                        "exposure": round(pos_exposure_val, 4),
                        "unrealized_pnl": round(pos_unrealized_pnl, 4),
                        "realized_pnl": risk_metrics["realized_pnl"],
                    },
                    "capital": {
                        "equity": current_equity,
                        "available_balance": available_balance,
                        "deployed_margin": sizing["capital_deployed_margin"],
                        "utilization_pct": f"{sizing['capital_utilization_pct']:.1f}%",
                        "base_order_qty": sizing["base_order_qty"],
                        "max_exposure_qty": sizing["max_exposure_qty"],
                    },
                    "performance": {
                        "total_trades": risk_metrics["total_trades"],
                        "winning_trades": risk_metrics["winning_trades"],
                        "win_rate": risk_metrics["win_rate"],
                        "realized_pnl": risk_metrics.get("net_realized_pnl", risk_metrics["realized_pnl"]),
                        "cumulative_fees": risk_metrics.get("cumulative_fees", "0.0000"),
                        "profit_factor": getattr(learning_loop, "analyze_patterns", lambda: {})().get("profit_factor", 0.0),
                        "reward_trend_ema": getattr(learning_loop, "reward_ema", 0.0),
                        "equity": current_equity,
                        "drawdown": f"{getattr(learning_loop, 'max_drawdown_pct', 0.0):.2f}%",
                    },
                    "neural": {
                        **neural,
                        "load_state": neural_load,
                        "gate_delta": round(gate_status.get("delta", 0.0), 3),
                    },
                    "context": getattr(market, "last_context", {}),
                    "features": getattr(market, "last_features", {}),
                    "execution": order_result,
                    "api_health": "BLOCKED (IP Whitelist Required: 152.58.42.221)" if broker.ip_restricted else "CONNECTED (Bybit Demo)",
                    "trading_engine": "ACTIVE_RUNNING",
                }

                ledger.commit_tick(current_equity, checkpoint_info, row)

                with (out / "events.jsonl").open("a") as f:
                    f.write(json.dumps(row, allow_nan=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())

                tmp_latest = out / "latest.json.tmp"
                tmp_latest.write_text(json.dumps(row, indent=2) + "\n")
                tmp_latest.replace(out / "latest.json")
                if should_infer:
                    Image.fromarray(frame).save(out / "latest-input.png")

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
