"""
stonkfly/trend_backtest.py
==========================
Deterministic backtester for the daily trend-following strategy with 1m-bar
execution realism:
  * Decisions at each daily close (UTC), entry at the next day's first 1m open
    with adverse slippage.
  * Hard stop checked on EVERY 1m bar while in position (intrabar fills at the
    stop level; gaps fill at the worse open).
  * Exit on opposite 20d breakout flip or 14-day time exit (checked at daily
    closes).
  * Taker fees on both legs + funding (0.01% / 8h on notional).
  * Risk-based sizing: 1.5% of equity at the stop distance, leverage <= 5x.
  * Identical inputs + config -> identical outputs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .metrics import compute_metrics, direction_stats, format_metrics
from .trend import (
    DONCHIAN_LEN, MAX_HOLD_DAYS, RISK_PER_TRADE, MAX_LEVERAGE,
    daily_ohlc_from_1m, trend_features_frame,
)

logger = logging.getLogger("stonkfly.trend_backtest")

DAY_MS = 86_400_000


@dataclass
class TrendBacktestConfig:
    initial_equity: float = 10_000.0
    taker_fee: float = 0.00055
    slippage_frac: float = 0.0003      # daily-open market entry: 3 bps
    funding_rate_8h: float = 0.0001
    risk_per_trade: float = RISK_PER_TRADE
    max_leverage: float = MAX_LEVERAGE
    max_hold_days: int = MAX_HOLD_DAYS
    donchian_len: int = DONCHIAN_LEN
    stop_atr_mult: float = 3.0
    min_stop_frac: float = 0.015
    max_stop_frac: float = 0.12
    flip_exit: bool = True             # exit when the opposite 20d breakout fires
    reentry_cooldown_days: int = 0     # days to wait after an exit before re-entering
                                        # NOTE exact semantics: an entry DECIDED on day d
                                        # executes at day d+1's open; it is blocked while
                                        # (d - exit_day) <= cooldown. So cooldown=0 still
                                        # blocks the same-day decision (re-entry at
                                        # earliest at exit_day+2's open), and cooldown=3
                                        # blocks entry decisions on exit_day..exit_day+3
                                        # (re-entry at earliest exit_day+4's open). This
                                        # includes the SIGNAL_FLIP reversal: the opposite
                                        # entry decided on the flip day itself is
                                        # cooldown-blocked. Behaviour is identical for
                                        # LONG and SHORT and matches the phase-1 locked
                                        # configuration under which all reported results
                                        # were measured.
    allowed_directions: str = "both"   # "both" | "long_only" | "short_only"
    direction_policy: Optional[Any] = None  # callable(sig, frame, day) -> bool (extra gate)


class TrendBacktester:
    """Per-symbol trend strategy backtest with 1m execution."""

    def __init__(
        self,
        candles_1m: List[Dict[str, float]],
        config: TrendBacktestConfig,
        symbol: str = "BTCUSDT",
        daily_frame: Optional[Dict[str, np.ndarray]] = None,
        arrays: Optional[Dict[str, np.ndarray]] = None,
    ):
        """`arrays` (preferred for large histories): dict with start/open/high/low/close
        numpy arrays — avoids materializing millions of candle dicts."""
        self.cfg = config
        self.symbol = symbol
        if arrays is not None:
            self.times = np.asarray(arrays["start"], dtype=np.int64)
            self.opens = np.asarray(arrays["open"], dtype=np.float64)
            self.highs = np.asarray(arrays["high"], dtype=np.float64)
            self.lows = np.asarray(arrays["low"], dtype=np.float64)
            self.closes = np.asarray(arrays["close"], dtype=np.float64)
        else:
            self.times = np.array([c["start"] for c in candles_1m], dtype=np.int64)
            self.opens = np.array([c["open"] for c in candles_1m], dtype=np.float64)
            self.highs = np.array([c["high"] for c in candles_1m], dtype=np.float64)
            self.lows = np.array([c["low"] for c in candles_1m], dtype=np.float64)
            self.closes = np.array([c["close"] for c in candles_1m], dtype=np.float64)
        self.n = len(self.times)

        self.daily = daily_ohlc_from_1m(self.times, self.opens, self.highs, self.lows, self.closes)
        self.frame = daily_frame if daily_frame is not None else trend_features_frame(self.daily)

    # ------------------------------------------------------------------ run
    def run(self) -> Dict[str, Any]:
        """Runs the backtest. After returning, `self.trades` holds the trade
        list and `self.rejections` holds per-direction rejection counters
        (why signals did NOT become trades)."""
        cfg = self.cfg
        f = self.frame
        nd = len(f["close"])
        day_start_bar = self._day_start_bar_index()

        equity = cfg.initial_equity
        peak = equity
        max_dd = 0.0
        equity_curve = [equity]
        trades: List[Dict[str, Any]] = []
        self.rejections = {
            "LONG": {}, "SHORT": {},
            "signals": {"LONG": 0, "SHORT": 0},
            "executed": {"LONG": 0, "SHORT": 0},
        }

        def reject(side: str, reason: str) -> None:
            self.rejections[side][reason] = self.rejections[side].get(reason, 0) + 1

        allowed = cfg.allowed_directions  # "both" | "long_only" | "short_only"

        pos_side = 0            # 1 long, -1 short, 0 flat
        entry_price = 0.0
        entry_qty = 0.0
        entry_bar = 0
        entry_fees = 0.0
        sl_price = 0.0
        entry_equity = equity
        last_funding_bar = 0
        funding_paid = 0.0
        last_exit_day = -10**9
        open_trade_idx = -1      # index into trades for the currently open position

        for d in range(cfg.donchian_len + 2, nd - 1):
            # ---------------- manage open position on day d's 1m bars ------
            if pos_side != 0:
                b0, b1 = day_start_bar[d], day_start_bar[d + 1]
                # 1. intrabar hard stop on 1m bars
                if pos_side == 1:
                    hit = np.flatnonzero(self.lows[b0:b1] <= sl_price)
                else:
                    hit = np.flatnonzero(self.highs[b0:b1] >= sl_price)
                if len(hit):
                    j = int(hit[0]) + b0
                    exit_price = min(sl_price, self.opens[j]) if pos_side == 1 else max(sl_price, self.opens[j])
                    exit_price *= (1 - cfg.slippage_frac) if pos_side == 1 else (1 + cfg.slippage_frac)
                    equity, funding_paid = self._settle(
                        equity, pos_side, entry_price, entry_qty, exit_price,
                        entry_fees, j, entry_bar, last_funding_bar, funding_paid,
                        "STOP_LOSS", trades, entry_equity, open_trade_idx,
                    )
                    pos_side = 0
                    open_trade_idx = -1
                    last_exit_day = d
                else:
                    # 2. funding accrual for the day
                    bars_held = b1 - entry_bar if b1 > entry_bar else 1
                    funding = (entry_price * entry_qty) * cfg.funding_rate_8h * ((b1 - max(entry_bar, last_funding_bar)) / 480.0)
                    equity -= funding
                    funding_paid += funding
                    last_funding_bar = b1
                    # 3. exit checks at the day close
                    close_d = float(f["close"][d])
                    time_exit = (d + 1 - self._day_of_bar(entry_bar)) > cfg.max_hold_days
                    flip = cfg.flip_exit and (
                        (pos_side == 1 and bool(f["short_signal"][d]))
                        or (pos_side == -1 and bool(f["long_signal"][d]))
                    )
                    if time_exit or flip:
                        exit_price = float(self.closes[b1 - 1])
                        exit_price *= (1 - cfg.slippage_frac) if pos_side == 1 else (1 + cfg.slippage_frac)
                        reason = "TIME_EXIT" if time_exit else "SIGNAL_FLIP"
                        equity, funding_paid = self._settle(
                            equity, pos_side, entry_price, entry_qty, exit_price,
                            entry_fees, b1 - 1, entry_bar, last_funding_bar, funding_paid,
                            reason, trades, entry_equity, open_trade_idx,
                        )
                        pos_side = 0
                        open_trade_idx = -1
                        last_exit_day = d

                peak = max(peak, equity)
                dd = (peak - equity) / peak * 100.0 if peak > 0 else 0.0
                max_dd = max(max_dd, dd)
                equity_curve.append(equity)

            # ---------------- entries at next day open ---------------------
            if pos_side == 0:
                sig = 0
                if bool(f["long_signal"][d]):
                    sig = 1
                elif bool(f["short_signal"][d]):
                    sig = -1
                if sig == 0:
                    pass
                elif (d - last_exit_day) <= cfg.reentry_cooldown_days:
                    reject("LONG" if sig == 1 else "SHORT", "REENTRY_COOLDOWN")
                elif allowed == "long_only" and sig == -1:
                    reject("SHORT", "DIRECTION_DISABLED")
                elif allowed == "short_only" and sig == 1:
                    reject("LONG", "DIRECTION_DISABLED")
                elif cfg.direction_policy is not None and not cfg.direction_policy(
                    sig, self.frame, d,
                ):
                    reject("LONG" if sig == 1 else "SHORT", "DIRECTION_POLICY")
                else:
                    self.rejections["signals"]["LONG" if sig == 1 else "SHORT"] += 1
                    b = day_start_bar[d + 1]
                    if b >= self.n - 5:
                        reject("LONG" if sig == 1 else "SHORT", "END_OF_DATA")
                    else:
                        stop_frac = float(f["stop_frac"][d])
                        if not np.isfinite(stop_frac) or stop_frac <= 0:
                            reject("LONG" if sig == 1 else "SHORT", "INVALID_STOP_FRAC")
                        else:
                            notional = equity * cfg.risk_per_trade / stop_frac
                            notional = min(notional, equity * cfg.max_leverage)
                            entry_price = self.opens[b] * (1 + cfg.slippage_frac if sig == 1 else 1 - cfg.slippage_frac)
                            if entry_price <= 0:
                                reject("LONG" if sig == 1 else "SHORT", "INVALID_PRICE")
                            else:
                                entry_qty = notional / entry_price
                                entry_fees = notional * cfg.taker_fee
                                equity -= entry_fees
                                sl_price = entry_price * (1 - stop_frac) if sig == 1 else entry_price * (1 + stop_frac)
                                pos_side = sig
                                entry_bar = b
                                entry_equity = equity
                                last_funding_bar = b
                                self.rejections["executed"]["LONG" if sig == 1 else "SHORT"] += 1
                                trades.append({
                                    "side": "LONG" if sig == 1 else "SHORT",
                                    "entry_index": b,
                                    "entry_day": d,
                                    "entry_time": int(self.times[b]),
                                    "entry_price": entry_price,
                                    "qty": entry_qty,
                                    "notional": notional,
                                    "sl_price": sl_price,
                                    "stop_frac": stop_frac,
                                    "entry_equity": entry_equity,
                                })
                                open_trade_idx = len(trades) - 1

        # force-close at the end
        if pos_side != 0:
            exit_price = float(self.closes[-1]) * (1 - cfg.slippage_frac if pos_side == 1 else 1 + cfg.slippage_frac)
            equity, funding_paid = self._settle(
                equity, pos_side, entry_price, entry_qty, exit_price,
                entry_fees, self.n - 1, entry_bar, last_funding_bar, funding_paid,
                "END_OF_DATA", trades, entry_equity, open_trade_idx,
            )
            equity_curve.append(equity)

        metrics = compute_metrics(trades, equity_curve, cfg.initial_equity)
        metrics["funding_paid"] = round(funding_paid, 4)
        metrics["final_equity"] = round(equity, 4)
        metrics["direction_stats"] = direction_stats(trades)
        metrics["rejections"] = self.rejections
        self.trades = trades
        return metrics

    # ------------------------------------------------------------- helpers
    def _day_start_bar_index(self) -> np.ndarray:
        """First 1m bar index of each UTC day (aligned with self.daily)."""
        days_1m = self.times // DAY_MS
        uniq = np.unique(days_1m)
        first_bar = np.searchsorted(days_1m, uniq)
        # daily frame days must match uniq
        assert len(first_bar) == len(self.daily["day"]), "daily frame misaligned"
        return first_bar

    def _day_of_bar(self, bar_index: int) -> int:
        return int(self.times[bar_index] // DAY_MS - self.times[0] // DAY_MS)

    def _settle(
        self, equity, side, entry_price, qty, exit_price, entry_fees,
        exit_bar, entry_bar, last_funding_bar, funding_paid, reason, trades, entry_equity,
        open_trade_idx: int = -1,
    ):
        """Closes the open trade: computes net P&L and FINALIZES the trade
        record created at entry (no duplicate appends)."""
        cfg = self.cfg
        direction = float(side)
        gross = (exit_price - entry_price) * qty * direction
        exit_fee = exit_price * qty * cfg.taker_fee
        # remaining funding to exit bar
        bars = max(0, exit_bar - last_funding_bar)
        funding = (entry_price * qty) * cfg.funding_rate_8h * (bars / 480.0)
        net = gross - exit_fee - funding
        equity += net
        funding_paid += funding
        held_days = (self.times[exit_bar] - self.times[entry_bar]) / DAY_MS
        risk_amount = entry_equity * cfg.risk_per_trade
        record = {
            "net_pnl": net,
            "gross_pnl": gross,
            "fee": entry_fees + exit_fee,
            "duration_seconds": held_days * 86400.0,
            "roe_pct": (net / max(1e-9, entry_equity)) * 100.0,  # net as % of entry equity
            "reason": reason,
            "side": "LONG" if side == 1 else "SHORT",
            "entry_index": entry_bar,
            "exit_index": exit_bar,
            "entry_time": int(self.times[entry_bar]),
            "exit_time": int(self.times[exit_bar]),
            "entry_price": entry_price,
            "exit_price": exit_price,
            "qty": qty,
        }
        if 0 <= open_trade_idx < len(trades):
            trades[open_trade_idx].update(record)  # finalize in place
        else:
            trades.append(record)  # legacy fallback (should not happen)
        return equity, funding_paid


def run_trend_backtest(
    candles_1m: List[Dict[str, float]],
    symbol: str = "BTCUSDT",
    initial_equity: float = 10_000.0,
) -> Dict[str, Any]:
    cfg = TrendBacktestConfig(initial_equity=initial_equity)
    bt = TrendBacktester(candles_1m, cfg, symbol=symbol)
    return bt.run()
