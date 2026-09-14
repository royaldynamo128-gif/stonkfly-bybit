"""
Fly Brain historical replay training.
Replays real historical 1m candles through the MaleCNS connectome as sensory
frames, closes each proposed trade with the v2 engine rules, and delivers the
profit/loss outcome as PAM11/PPL101 dopamine stimulation (the documented
biological plasticity path). Saves the trained brain checkpoint + a report.

Honest labeling: the MaleCNS decoder is an engineered readout; profitable
learning via this plasticity rule is NOT claimed. This replay advances the
biological memory state on far more data than live ticking alone would.
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from stonkfly.config import Settings
from stonkfly.historical_data import load_symbol_history, candles_to_records
from stonkfly.market_preprocessor import MarketPreprocessor, propose_signal
from stonkfly.neural.controller import FlyController
from stonkfly.composite_display import generate_composite_frame
from stonkfly.trend import daily_ohlc_from_1m, trend_features_frame, compute_trend_state

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("fly_replay")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--months", default="2024-01,2024-03", help="inclusive month range")
    ap.add_argument("--out", type=Path, default=Path("models/fly_brain"))
    ap.add_argument("--max-decisions", type=int, default=400)
    ap.add_argument("--stride-bars", type=int, default=15, help="one decision per N 1m bars")
    args = ap.parse_args()

    start_m, end_m = args.months.split(",")
    df = load_symbol_history(Path("data/history"), args.symbol, "1m", start=start_m, end=end_m)
    if df.empty:
        raise SystemExit("no data for range")
    candles = candles_to_records(df)
    logger.info("Loaded %d bars for %s (%s..%s)", len(candles), args.symbol, start_m, end_m)

    settings = Settings(products=(args.symbol,))
    controller = FlyController(settings)
    pre = MarketPreprocessor(symbol=args.symbol)

    daily = daily_ohlc_from_1m(
        np.array([c["start"] for c in candles], dtype=np.int64),
        np.array([c["open"] for c in candles]),
        np.array([c["high"] for c in candles]),
        np.array([c["low"] for c in candles]),
        np.array([c["close"] for c in candles]),
    )
    frame = trend_features_frame(daily)

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    stimulus = "none"
    decisions = []
    t0 = time.time()
    idx = 260
    n_done = 0
    while idx < len(candles) - 300 and n_done < args.max_decisions:
        bar = candles[idx]
        window = candles[max(0, idx + 1 - 960):idx + 1]
        pre.update_candles_for_backtest(window)
        quote = {"bid": bar["close"], "ask": bar["close"], "last": bar["close"]}
        ctx = {"btc_price": 0, "btc_change_1m": 0, "eth_price": 0, "eth_change_1m": 0,
               "regime": "NEUTRAL_CONSOLIDATION", "macro_bias": 0.0}
        features = pre.compute_features(quote, {"imbalance": 0.0, "total_depth": 0.0}, ctx)

        # Sensory frame for the fly (same renderer as live)
        frame_img = generate_composite_frame(
            product=args.symbol, xrp_candles=pre.candles_1m, bid=bar["close"], ask=bar["close"],
            imbalance=0.0, volatility=features.get("volatility", 0.1), context=ctx,
        )

        # Brain observes with the pending stimulus from the previous trade
        out = controller.observe(frame_img, stimulus)
        side = out.get("side", "HOLD")

        # Trade outcome (engine geometry, conservative walk) for the proposal
        stim_next = "none"
        if side in ("BUY", "SELL"):
            closes = np.array([c["close"] for c in candles])
            opens = np.array([c["open"] for c in candles])
            highs = np.array([c["high"] for c in candles])
            lows = np.array([c["low"] for c in candles])
            stop_frac = float(features.get("atr_slow_pct", 0.003) or 0.003)
            slf = min(0.006, max(0.0015, stop_frac * 1.2))
            tpf = min(0.015, max(0.003, stop_frac * 2.4))
            entry_i = idx + 1
            entry = opens[entry_i] * (1.00015 if side == "BUY" else 0.99985)
            slp = entry * (1 - slf) if side == "BUY" else entry * (1 + slf)
            tpp = entry * (1 + tpf) if side == "BUY" else entry * (1 - tpf)
            net = None
            for j in range(entry_i, min(entry_i + 240, len(candles))):
                o, h, l = opens[j], highs[j], lows[j]
                if side == "BUY":
                    if o <= slp or l <= slp:
                        net = (slp * 0.99985 / entry - 1) - 0.0011; break
                    if o >= tpp or h >= tpp:
                        net = (tpp * 0.99985 / entry - 1) - 0.0011; break
                else:
                    if o >= slp or h >= slp:
                        net = (slp * 1.00015 / entry - 1) * -1 - 0.0011; break
                    if o <= tpp or l <= tpp:
                        net = (tpp * 1.00015 / entry - 1) * -1 - 0.0011; break
            if net is None:
                last_close = closes[min(entry_i + 239, len(candles) - 1)]
                net = ((last_close / entry - 1) * (1 if side == "BUY" else -1)) - 0.0011
            stim_next = "reward" if net > 0.0005 else ("aversive" if net < -0.0005 else "none")
            decisions.append({"bar": idx, "side": side, "net": round(net, 6), "stim": stim_next})

        stimulus = stim_next
        n_done += 1
        idx += args.stride_bars
        if n_done % 25 == 0:
            el = time.time() - t0
            logger.info("decision %d/%d (%.1fs each) side=%s stim=%s", n_done, args.max_decisions, el / n_done, side, stim_next)

    # Save checkpoint + report
    ckpt = out_dir / f"fly_brain_replay_{args.symbol}_{int(time.time())}.npz"
    controller.save(ckpt)
    mem = controller.brain.memory()
    report = {
        "symbol": args.symbol,
        "months": args.months,
        "decisions": n_done,
        "runtime_seconds": round(time.time() - t0, 1),
        "trades_evaluated": len(decisions),
        "win_rate_replay": round(sum(1 for d in decisions if d["net"] > 0) / len(decisions) * 100, 2) if decisions else None,
        "mean_net_per_trade": round(float(np.mean([d["net"] for d in decisions])), 6) if decisions else None,
        "memory": mem,
        "checkpoint": str(ckpt),
        "note": "MaleCNS replay with engineered dopamine reinforcement; profitable biological learning is NOT claimed.",
    }
    (out_dir / "fly_replay_report.json").write_text(json.dumps(report, indent=2))
    logger.info("Replay complete: %s", json.dumps({k: report[k] for k in ["decisions", "trades_evaluated", "win_rate_replay", "mean_net_per_trade"]}))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
