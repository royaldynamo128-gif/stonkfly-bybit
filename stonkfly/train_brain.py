"""
stonkfly/train_brain.py
=======================
Fly Brain training pipeline on expanded Binance historical data.

Stages:
  1. LOAD      — historical 1m candles for all symbols (data hygiene enforced
                 by stonkfly.historical_data: dedupe, gap report, sanity).
  2. SPLIT     — strict chronological TRAIN (70%) / VALIDATION (15%) /
                 FINAL HOLDOUT (15%). The holdout is touched exactly once at
                 the very end, and never influences any choice.
  3. SAMPLES   — for every candidate entry (momentum proposal, both sides),
                 features are computed ONLY from completed candles at bar t;
                 the label simulates the ATR-geometry trade filled at the
                 open of t+1 (adverse slippage, both-leg taker fees,
                 stop-first conservative intrabar exits). No feature ever
                 uses information after bar t.
  4. TRAIN     — HistGradientBoostingClassifier on the train segment only.
  5. CALIBRATE — decision threshold selected on the VALIDATION segment via
                 the full engine backtest (max PF subject to min trades).
  6. HOLDOUT   — one final evaluation of engine+cortex on the holdout.

Usage:
    python -m stonkfly.train_brain --history-dir data/history --out models
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .backtest import BacktestConfig, Backtester
from .cortex import FEATURE_COLUMNS, MARKET_STATES, REGIMES, Cortex, build_feature_vector
from .historical_data import (
    DEFAULT_SYMBOLS,
    TF_MS,
    candles_to_records,
    load_symbol_history,
    make_temporal_split,
)
from .market_preprocessor import MarketPreprocessor, propose_signal
from .metrics import compute_metrics, format_metrics

logger = logging.getLogger("stonkfly.train_brain")

# Engine geometry used for labels — must match the live RiskEngine100x defaults
# (15m-ATR based: SL = 1.2x, TP = 2.4x, max hold 4h = 240 1m bars).
LABEL_SL_MULT = 1.2
LABEL_TP_MULT = 2.4
LABEL_MIN_SL = 0.0015
LABEL_MAX_SL = 0.0060
LABEL_MIN_TP = 0.0030
LABEL_MAX_TP = 0.0150
LABEL_MAX_HOLD_BARS = 240
TAKER_FEE = 0.00055
SLIPPAGE = 0.00015


def simulate_trade_outcome(
    candles: List[Dict[str, float]],
    entry_index: int,          # index of the bar whose OPEN is the fill
    side: str,                 # "BUY" | "SELL"
    atr_pct: float,
) -> Optional[Dict[str, float]]:
    """
    Fast SL/TP outcome simulation for labeling (conservative, engine-geometry).
    Entry fills at candles[entry_index].open with adverse slippage.
    Returns net PnL as a fraction of notional, or None if invalid.
    """
    sl_frac = min(LABEL_MAX_SL, max(LABEL_MIN_SL, atr_pct * LABEL_SL_MULT)) if atr_pct > 0 else 0.004
    tp_frac = min(LABEL_MAX_TP, max(LABEL_MIN_TP, atr_pct * LABEL_TP_MULT)) if atr_pct > 0 else 0.008
    entry_bar = candles[entry_index]
    raw_open = entry_bar["open"]
    if raw_open <= 0:
        return None
    entry = raw_open * (1 + SLIPPAGE) if side == "BUY" else raw_open * (1 - SLIPPAGE)
    direction = 1.0 if side == "BUY" else -1.0
    sl_price = entry * (1 - sl_frac) if side == "BUY" else entry * (1 + sl_frac)
    tp_price = entry * (1 + tp_frac) if side == "BUY" else entry * (1 - tp_frac)

    for j in range(entry_index, min(entry_index + LABEL_MAX_HOLD_BARS, len(candles))):
        bar = candles[j]
        if j == entry_index:
            # The entry bar itself: gap-opens already handled; check levels
            o, h, l = bar["open"], bar["high"], bar["low"]
        else:
            o, h, l = bar["open"], bar["high"], bar["low"]
        if side == "BUY":
            # Stop-first (conservative)
            if o <= sl_price:
                exit_price = o * (1 - SLIPPAGE)
            elif l <= sl_price:
                exit_price = sl_price * (1 - SLIPPAGE)
            elif o >= tp_price:
                exit_price = o * (1 - SLIPPAGE)
            elif h >= tp_price:
                exit_price = tp_price * (1 - SLIPPAGE)
            else:
                continue
        else:
            if o >= sl_price:
                exit_price = o * (1 + SLIPPAGE)
            elif h >= sl_price:
                exit_price = sl_price * (1 + SLIPPAGE)
            elif o <= tp_price:
                exit_price = o * (1 + SLIPPAGE)
            elif l <= tp_price:
                exit_price = tp_price * (1 + SLIPPAGE)
            else:
                continue
        gross = (exit_price - entry) * direction
        net = gross - 2 * TAKER_FEE
        return {"net_frac": net, "r_multiple": gross / sl_frac if sl_frac > 0 else 0.0}

    # Time exit at the close of the last bar in the window
    last = candles[min(entry_index + LABEL_MAX_HOLD_BARS, len(candles)) - 1]
    exit_price = last["close"] * (1 - SLIPPAGE) if side == "BUY" else last["close"] * (1 + SLIPPAGE)
    gross = (exit_price - entry) * direction
    return {"net_frac": gross - 2 * TAKER_FEE, "r_multiple": gross / sl_frac if sl_frac > 0 else 0.0}


def generate_samples(
    df: pd.DataFrame,
    features_frame: "pd.DataFrame",
    start_bar: int,
    end_bar: int,
    momentum_threshold: float = 0.0008,
    stride: int = 1,
    symbol: str = "",
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """
    Generates (X, y, meta) training samples for bars [start_bar, end_bar).
    Features come from stonkfly.features_fast (verified identical to the live
    MarketPreprocessor); labels simulate the engine-geometry trade filled at
    the open of bar t+1. Nothing at bar t uses information after bar t.
    """
    from .cortex import FEATURE_COLUMNS, MARKET_STATES, REGIMES

    n = len(df)
    warm = 400
    lo = max(start_bar, warm)
    hi = min(end_bar, n - 2)
    if hi <= lo:
        return np.zeros((0, 34)), np.zeros(0, dtype=int), []

    f = features_frame
    idx_range = np.arange(lo, hi, stride)

    state = f["market_state"].to_numpy()[idx_range]
    brk_up = f["breakout_up"].to_numpy()[idx_range].astype(bool)
    brk_dn = f["breakout_dn"].to_numpy()[idx_range].astype(bool)

    proposals = np.full(len(idx_range), "HOLD", dtype=object)
    proposals[brk_up] = "BUY"
    proposals[brk_dn] = "SELL"

    cand_mask = proposals != "HOLD"
    cand_idx = idx_range[cand_mask]
    cand_sides = proposals[cand_mask]

    if len(cand_idx) == 0:
        return np.zeros((0, 34)), np.zeros(0, dtype=int), []

    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    atr_slow = f["atr_slow_pct"].to_numpy()

    cols = [np.asarray(f[c].to_numpy()[cand_idx], dtype=np.float64) for c in FEATURE_COLUMNS]
    side_buy = (cand_sides == "BUY").astype(np.float64)
    side_sell = (cand_sides == "SELL").astype(np.float64)
    state_arr = f["market_state"].to_numpy()[cand_idx]
    regime_arr = f["context_regime"].to_numpy()[cand_idx]
    onehots = [
        (state_arr == s_).astype(np.float64) for s_ in MARKET_STATES
    ] + [
        (regime_arr == r_).astype(np.float64) for r_ in REGIMES
    ]
    sign = np.where(cand_sides == "BUY", 1.0, -1.0)
    interactions = [
        sign * f["momentum_5m"].to_numpy()[cand_idx],
        sign * f["momentum_360m"].to_numpy()[cand_idx],
        sign * f["context_bias"].to_numpy()[cand_idx],
        sign * f["imbalance"].to_numpy()[cand_idx],
    ]
    X = np.column_stack(cols + [side_buy, side_sell] + onehots + interactions).astype(np.float32)

    y_list: List[int] = []
    keep_rows: List[int] = []
    metas: List[Dict[str, Any]] = []
    for k, (t, side) in enumerate(zip(cand_idx, cand_sides)):
        atr = float(atr_slow[t]) if np.isfinite(atr_slow[t]) else 0.0
        ok, net, r_mult = _simulate_outcome_fast(
            opens, highs, lows, closes, int(t) + 1, str(side), atr
        )
        if not ok:
            continue
        keep_rows.append(k)
        y_list.append(1 if net > 0 else 0)
        metas.append({"symbol": symbol, "bar": int(t), "side": str(side), "net_frac": net, "r": r_mult})

    if not keep_rows:
        return np.zeros((0, X.shape[1])), np.zeros(0, dtype=int), metas
    X = X[keep_rows]
    y = np.asarray(y_list, dtype=int)
    return X, y, metas


def _simulate_outcome_fast(
    opens: np.ndarray, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
    entry_index: int, side: str, atr_slow_pct: float,
) -> Tuple[bool, float, float]:
    """Numpy-slice twin of simulate_trade_outcome (SL/TP geometry labels)."""
    n = len(opens)
    if entry_index >= n:
        return False, 0.0, 0.0
    sl_frac = min(LABEL_MAX_SL, max(LABEL_MIN_SL, atr_slow_pct * LABEL_SL_MULT)) if atr_slow_pct > 0 else 0.004
    tp_frac = min(LABEL_MAX_TP, max(LABEL_MIN_TP, atr_slow_pct * LABEL_TP_MULT)) if atr_slow_pct > 0 else 0.008
    raw_open = float(opens[entry_index])
    if raw_open <= 0:
        return False, 0.0, 0.0
    entry = raw_open * (1 + SLIPPAGE) if side == "BUY" else raw_open * (1 - SLIPPAGE)
    direction = 1.0 if side == "BUY" else -1.0
    sl_price = entry * (1 - sl_frac) if side == "BUY" else entry * (1 + sl_frac)
    tp_price = entry * (1 + tp_frac) if side == "BUY" else entry * (1 - tp_frac)

    end = min(entry_index + LABEL_MAX_HOLD_BARS, n)
    o = opens[entry_index:end]
    h = highs[entry_index:end]
    l = lows[entry_index:end]

    if side == "BUY":
        gap_sl = o <= sl_price
        hit_sl = l <= sl_price
        gap_tp = o >= tp_price
        hit_tp = h >= tp_price
        # first occurrence ordering: bar 0 gap handled explicitly
        i_gap_sl = int(np.argmax(gap_sl)) if gap_sl.any() else 10 ** 9
        i_hit_sl = int(np.argmax(hit_sl)) if hit_sl.any() else 10 ** 9
        i_gap_tp = int(np.argmax(gap_tp)) if gap_tp.any() else 10 ** 9
        i_hit_tp = int(np.argmax(hit_tp)) if hit_tp.any() else 10 ** 9
        # Conservative: SL first within a bar; across bars earliest index wins.
        if i_gap_sl < i_hit_tp and i_gap_sl <= i_hit_sl:
            exit_price = float(o[i_gap_sl]) * (1 - SLIPPAGE)
        elif i_hit_sl < i_hit_tp and i_hit_sl <= i_gap_tp:
            exit_price = sl_price * (1 - SLIPPAGE)
        elif i_gap_tp < i_hit_sl:
            exit_price = float(o[i_gap_tp]) * (1 - SLIPPAGE)
        elif i_hit_tp < i_hit_sl:
            exit_price = tp_price * (1 - SLIPPAGE)
        else:
            exit_price = None
    else:
        gap_sl = o >= sl_price
        hit_sl = h >= sl_price
        gap_tp = o <= tp_price
        hit_tp = l <= tp_price
        i_gap_sl = int(np.argmax(gap_sl)) if gap_sl.any() else 10 ** 9
        i_hit_sl = int(np.argmax(hit_sl)) if hit_sl.any() else 10 ** 9
        i_gap_tp = int(np.argmax(gap_tp)) if gap_tp.any() else 10 ** 9
        i_hit_tp = int(np.argmax(hit_tp)) if hit_tp.any() else 10 ** 9
        if i_gap_sl < i_hit_tp and i_gap_sl <= i_hit_sl:
            exit_price = float(o[i_gap_sl]) * (1 + SLIPPAGE)
        elif i_hit_sl < i_hit_tp and i_hit_sl <= i_gap_tp:
            exit_price = sl_price * (1 + SLIPPAGE)
        elif i_gap_tp < i_hit_sl:
            exit_price = float(o[i_gap_tp]) * (1 + SLIPPAGE)
        elif i_hit_tp < i_hit_sl:
            exit_price = tp_price * (1 + SLIPPAGE)
        else:
            exit_price = None

    if exit_price is None:
        exit_price = float(closes[end - 1]) * (1 - SLIPPAGE if side == "BUY" else 1 + SLIPPAGE)

    gross = (exit_price - entry) * direction
    net = gross - 2 * TAKER_FEE
    return True, float(net), float(gross / sl_frac if sl_frac > 0 else 0.0)


def train_cortex(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> Any:
    """Trains the histogram gradient-boosting classifier."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    pos = float(y_train.sum())
    neg = float(len(y_train) - pos)
    if pos < 50 or neg < 50:
        raise ValueError(f"Insufficient class balance: pos={pos}, neg={neg}")
    clf = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.06,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
    )
    clf.fit(X_train, y_train)
    return clf


def calibration_report(y_true: np.ndarray, proba: np.ndarray) -> Dict[str, Any]:
    from sklearn.metrics import roc_auc_score

    if len(np.unique(y_true)) < 2:
        return {"auc": 0.5, "base_rate": float(y_true.mean()) if len(y_true) else 0.0}
    return {
        "auc": float(roc_auc_score(y_true, proba)),
        "base_rate": float(y_true.mean()),
    }


def run_engine_backtest(
    candles: List[Dict[str, float]],
    cortex: Optional[Cortex],
    legacy: bool = False,
    initial_equity: float = 10_000.0,
    momentum_threshold: float = 0.0008,
    fee_stress: float = 1.0,
    symbol: str = "XRPUSDT",
    feature_frame=None,
) -> Dict[str, Any]:
    cfg = BacktestConfig(
        initial_equity=initial_equity,
        legacy_mode=legacy,
        momentum_threshold=momentum_threshold,
        fee_stress_multiplier=fee_stress,
    )
    bt = Backtester(candles, cfg, cortex=cortex, symbol=symbol, feature_frame=feature_frame)
    return bt.run()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--history-dir", type=Path, default=Path("data/history"))
    ap.add_argument("--out", type=Path, default=Path("models"))
    ap.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    ap.add_argument("--stride", type=int, default=1, help="Sample every Nth bar (default 1)")
    ap.add_argument("--momentum-threshold", type=float, default=0.0008)
    ap.add_argument("--skip-holdout", action="store_true", help="Train+calibrate only; do not touch the holdout")
    ap.add_argument("--holdout-only", type=str, default=None, help="Evaluate a saved cortex on the holdout (model dir)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    t_start = time.time()

    # ------------------------------------------------------------------ 1. LOAD
    datasets: Dict[str, pd.DataFrame] = {}
    splits: Dict[str, Any] = {}
    for symbol in args.symbols:
        df = load_symbol_history(args.history_dir, symbol, "1m")
        if len(df) < 50_000:
            logger.warning("%s: only %d rows; skipping", symbol, len(df))
            continue
        # Memory discipline (4 GB box): keep only needed columns as float32.
        df = df[["open_time", "open", "high", "low", "close", "volume"]].copy()
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(np.float32)
        datasets[symbol] = df
        split = make_temporal_split(df, feature_warmup_bars=260, interval_ms=TF_MS["1m"])
        splits[symbol] = split
        logger.info(
            "%s: %d bars  %s -> %s | train<%s val<%s hold<%s",
            symbol, len(df),
            time.strftime("%Y-%m-%d", time.gmtime(df["open_time"].iloc[0] / 1000)),
            time.strftime("%Y-%m-%d", time.gmtime(df["open_time"].iloc[-1] / 1000)),
            time.strftime("%Y-%m-%d", time.gmtime(split.train_end / 1000)),
            time.strftime("%Y-%m-%d", time.gmtime(split.validation_end / 1000)),
            time.strftime("%Y-%m-%d", time.gmtime(split.holdout_end / 1000)),
        )

    if not datasets:
        raise SystemExit("No usable historical data. Run stonkfly.historical_data first.")

    # Use the EARLIEST-ending symbol's boundaries so every symbol contributes
    # to every segment (no symbol leaks past the common boundary).
    common_train_end = min(s.train_end for s in splits.values())
    common_val_end = min(s.validation_end for s in splits.values())
    common_hold_end = min(s.holdout_end for s in splits.values())

    def seg_bounds(symbol: str) -> Tuple[int, int, int]:
        """Bar-index boundaries per symbol from common time boundaries."""
        import bisect
        times = datasets[symbol]["open_time"].tolist()
        i_train = bisect.bisect_left(times, common_train_end)
        i_val = bisect.bisect_left(times, common_val_end)
        i_hold = bisect.bisect_left(times, common_hold_end)
        return i_train, i_val, i_hold

    # ------------------------------------------------------------------ 2-3. SAMPLES
    logger.info("Generating training samples (stride=%d)...", args.stride)
    X_parts, y_parts = [], []
    val_X_parts, val_y_parts = [], []
    from .features_fast import build_feature_frame
    for symbol, df_sym in datasets.items():
        i_train, i_val, _ = seg_bounds(symbol)
        t0 = time.time()
        frame = build_feature_frame(df_sym)
        X, y, _meta = generate_samples(
            df_sym, frame, 0, i_train,
            momentum_threshold=args.momentum_threshold,
            stride=args.stride, symbol=symbol,
        )
        if len(X):
            X_parts.append(X)
            y_parts.append(y)
        n_train_sym, wr_train = len(X), (float(y.mean()) if len(y) else 0.0)
        del X, y
        Xv, yv, _ = generate_samples(
            df_sym, frame, i_train, i_val,
            momentum_threshold=args.momentum_threshold,
            stride=max(1, args.stride), symbol=symbol,
        )
        if len(Xv):
            val_X_parts.append(Xv)
            val_y_parts.append(yv)
        logger.info(
            "%s: train samples=%d (%.1f%% win) val samples=%d in %.0fs",
            symbol, n_train_sym, wr_train * 100.0, len(Xv), time.time() - t0,
        )
        del frame

    X_train = np.vstack(X_parts)
    y_train = np.concatenate(y_parts)
    X_val = np.vstack(val_X_parts) if val_X_parts else np.zeros((0, X_train.shape[1]))
    y_val = np.concatenate(val_y_parts) if val_y_parts else np.zeros(0, dtype=int)
    logger.info("TOTAL train=%d (win rate %.2f%%), val=%d", len(y_train), 100.0 * y_train.mean(), len(y_val))

    # ------------------------------------------------------------------ 4. TRAIN
    logger.info("Training Cortex classifier...")
    model = train_cortex(X_train, y_train)
    val_proba = model.predict_proba(X_val)[:, 1] if len(X_val) else np.zeros(0)
    val_report = calibration_report(y_val, val_proba) if len(y_val) else {"auc": 0.0}
    train_proba = model.predict_proba(X_train)[:, 1]
    train_report = calibration_report(y_train, train_proba)
    logger.info("Train AUC=%.4f  Val AUC=%.4f  base=%.3f", train_report["auc"], val_report["auc"], val_report.get("base_rate", 0))

    # ------------------------------------------------------------------ 5. CALIBRATE
    # Threshold picked on the VALIDATION engine backtest only.
    calibration_symbol = args.symbols[0]
    if calibration_symbol not in datasets:
        calibration_symbol = next(iter(datasets))
    cal_df = datasets[calibration_symbol]
    i_train, i_val, _ = seg_bounds(calibration_symbol)
    val_candles = candles_to_records(cal_df.iloc[i_train:i_val])

    logger.info("Baseline (engine-only, no cortex) on validation window of %s...", calibration_symbol)
    from .features_fast import build_feature_frame as _bff
    val_df = pd.DataFrame(val_candles).rename(columns={"start": "open_time"})
    val_frame = _bff(val_df)
    base_val = run_engine_backtest(
        val_candles, cortex=None, momentum_threshold=args.momentum_threshold,
        symbol=calibration_symbol, feature_frame=val_frame,
    )
    logger.info("Engine-only validation: %s", format_metrics(base_val))

    best = {"threshold": 0.5, "metrics": None}
    threshold_grid = [0.50, 0.55, 0.60, 0.65, 0.70]
    calibrated_metrics: Dict[str, Any] = {}
    for thr in threshold_grid:
        cortex_candidate = Cortex(
            model=model,
            feature_names=[],
            threshold=thr,
            model_id="calibration-candidate",
            trained_at="",
            validation_auc=val_report.get("auc", 0.0),
            validation_metrics={},
        )
        m = run_engine_backtest(
            val_candles, cortex=cortex_candidate,
            momentum_threshold=args.momentum_threshold,
            symbol=calibration_symbol, feature_frame=val_frame,
        )
        calibrated_metrics[thr] = {
            "trades": m["total_trades"], "pf": m["profit_factor"],
            "win_rate": m["win_rate"], "net": m["net_pnl"], "dd": m["max_drawdown_pct"],
        }
        logger.info("threshold=%.2f -> trades=%d PF=%s WR=%s net=%.2f", thr, m["total_trades"], m["profit_factor_str"], m["win_rate_str"], m["net_pnl"])
        # Selection: max PF with >= 120 validation trades, tie-break net PnL
        pf = m["profit_factor"] or 0.0
        if m["total_trades"] >= 120 and (best["metrics"] is None or pf > (best["metrics"]["profit_factor"] or 0.0)):
            best = {"threshold": thr, "metrics": m}

    if best["metrics"] is None:
        # Fall back to the highest-trade threshold with positive expectancy
        for thr in threshold_grid:
            m = calibrated_metrics[thr]
            if m["trades"] >= 60 and m["net"] > 0:
                best = {"threshold": thr, "metrics": m}
                break
    if best["metrics"] is None:
        best = {"threshold": 0.5, "metrics": base_val}
        logger.warning("No threshold met the trade floor; defaulting to 0.50 (cortex stays permissive).")

    logger.info("Selected threshold=%.2f (validation PF=%s)", best["threshold"], best["metrics"]["profit_factor_str"])

    cortex = Cortex(
        model=model,
        feature_names=FEATURE_COLUMNS + ["side_buy", "side_sell"] + [f"state_{s}" for s in MARKET_STATES] + [f"regime_{r}" for r in REGIMES] + ["mom_align", "trend_align", "bias_align", "imb_align"],
        threshold=float(best["threshold"]),
        model_id=f"cortex-gbdt-{int(time.time())}",
        trained_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        validation_auc=val_report.get("auc", 0.0),
        validation_metrics={
            "engine_only": {k: base_val[k] for k in ["total_trades", "win_rate", "profit_factor", "net_pnl", "max_drawdown_pct", "expectancy"]},
            "engine_plus_cortex": {k: best["metrics"][k] for k in ["total_trades", "win_rate", "profit_factor", "net_pnl", "max_drawdown_pct", "expectancy"]},
            "threshold_sweep": calibrated_metrics,
            "sample_auc": val_report,
        },
        train_symbols=list(datasets.keys()),
        train_period=(
            time.strftime("%Y-%m-%d", time.gmtime(common_train_end / 1000)) + " (train end)"
        ),
    )

    args.out.mkdir(parents=True, exist_ok=True)
    cortex.save(args.out)
    logger.info("Cortex saved to %s", args.out)

    # ------------------------------------------------------------------ 6. HOLDOUT
    report: Dict[str, Any] = {
        "trained_at": cortex.trained_at,
        "symbols": list(datasets.keys()),
        "boundaries": {
            "train_end": common_train_end, "validation_end": common_val_end, "holdout_end": common_hold_end,
        },
        "train_samples": int(len(y_train)),
        "train_win_rate": round(float(y_train.mean()), 4),
        "train_auc": train_report,
        "validation_auc": val_report,
        "threshold": cortex.threshold,
        "validation_engine_only": {k: base_val[k] for k in ["total_trades", "win_rate", "profit_factor", "net_pnl", "max_drawdown_pct", "expectancy", "avg_duration_seconds"]},
        "validation_engine_plus_cortex": {k: best["metrics"][k] for k in ["total_trades", "win_rate", "profit_factor", "net_pnl", "max_drawdown_pct", "expectancy", "avg_duration_seconds"]},
        "holdout": {},
        "runtime_seconds": round(time.time() - t_start, 1),
    }

    if not args.skip_holdout:
        logger.info("=== FINAL HOLDOUT EVALUATION (single pass, all symbols) ===")
        holdout_results: Dict[str, Any] = {}
        for symbol, sym_df in datasets.items():
            _, i_val, i_hold = seg_bounds(symbol)
            hold_candles = candles_to_records(sym_df.iloc[i_val:i_hold])
            if len(hold_candles) < 5_000:
                continue
            hold_df = pd.DataFrame(hold_candles).rename(columns={"start": "open_time"})
            hold_frame = _bff(hold_df)
            legacy_m = run_engine_backtest(hold_candles, cortex=None, legacy=True,
                                           momentum_threshold=args.momentum_threshold, symbol=symbol,
                                           feature_frame=hold_frame)
            engine_m = run_engine_backtest(hold_candles, cortex=None, legacy=False,
                                           momentum_threshold=args.momentum_threshold, symbol=symbol,
                                           feature_frame=hold_frame)
            full_m = run_engine_backtest(hold_candles, cortex=cortex,
                                         momentum_threshold=args.momentum_threshold, symbol=symbol,
                                         feature_frame=hold_frame)
            holdout_results[symbol] = {
                "legacy_v1": {k: legacy_m[k] for k in ["total_trades", "win_rate", "profit_factor", "net_pnl", "max_drawdown_pct", "expectancy", "final_equity"]},
                "engine_v2": {k: engine_m[k] for k in ["total_trades", "win_rate", "profit_factor", "net_pnl", "max_drawdown_pct", "expectancy", "final_equity"]},
                "engine_v2_plus_cortex": {k: full_m[k] for k in ["total_trades", "win_rate", "profit_factor", "net_pnl", "max_drawdown_pct", "expectancy", "final_equity"]},
            }
            logger.info(
                "%s HOLDOUT  v1: %s | v2: %s | v2+cortex: %s",
                symbol, format_metrics(legacy_m), format_metrics(engine_m), format_metrics(full_m),
            )
        report["holdout"] = holdout_results
        cortex.holdout_metrics = holdout_results
        cortex.save(args.out)

    (args.out / "training_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    logger.info("Training report written. Total runtime %.0fs", time.time() - t_start)
    print(json.dumps({k: report[k] for k in ["threshold", "train_samples", "train_win_rate", "validation_auc"]}, indent=2))


if __name__ == "__main__":
    main()
