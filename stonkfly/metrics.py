"""
stonkfly/metrics.py
===================
THE single authoritative trading-metric calculation layer for the whole project.

Every component (CLI run loop, supervisor, dashboard, forensic auditor,
continuous optimizer, learning loop, backtester) MUST source its metrics from
this module. Duplicating metric formulas elsewhere is forbidden.

Definitions (applied consistently everywhere):
  - A "trade" is a completed round-trip (entry ... exit) with a net PnL in
    quote currency. Fees are always included in net figures.
  - win  := net_pnl > 0
  - loss := net_pnl <= 0
  - Profit Factor = gross_profit / gross_loss where
        gross_profit = sum(net_pnl for winning trades)   (> 0)
        gross_loss   = abs(sum(net_pnl for losing trades))
    (PF of a lossless book is reported as `None` and rendered as `inf`.)
  - Expectancy = mean(net_pnl) per trade.
  - Max drawdown is computed from an equity curve (mark-to-market whenever a
    curve is supplied; otherwise from realized equity after each trade).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence


def _clean_trades(trades: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalizes trade records so downstream math cannot silently mis-read."""
    out: List[Dict[str, Any]] = []
    for t in trades:
        if t is None:
            continue
        if "net_pnl" in t and t["net_pnl"] is not None:
            net = float(t["net_pnl"])
            fee = float(t.get("fee", 0.0) or 0.0)
        else:
            realized = float(t.get("realized_pnl", 0.0) or 0.0)
            fee = float(t.get("fee", 0.0) or 0.0)
            net = realized - fee
        gross = float(t.get("gross_pnl", net + fee) or 0.0)
        out.append(
            {
                "net_pnl": net,
                "gross_pnl": gross,
                "fee": fee,
                "duration_seconds": float(t.get("duration_seconds", 0.0) or 0.0),
                "roe_pct": float(t.get("roe_pct", 0.0) or 0.0),
                "reason": t.get("reason", t.get("exit_reason", "")),
                "regime": t.get("regime", "UNKNOWN"),
                "side": t.get("side", ""),
                "timestamp": float(t.get("timestamp", 0.0) or 0.0),
            }
        )
    return out


def direction_stats(trades: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Per-direction performance breakdown (LONG vs SHORT).

    The single authoritative computation used by backtests, the live engine
    and the dashboard. Returns for each side: trade count, win rate, profit
    factor, expectancy, avg win/loss, net/gross P&L and win/loss counts.
    Sides other than LONG/SHORT (e.g. empty) are ignored.
    """
    out: Dict[str, Any] = {"LONG": _side_metrics([]), "SHORT": _side_metrics([])}
    by_side: Dict[str, List[Dict[str, Any]]] = {"LONG": [], "SHORT": []}
    for t in trades:
        if t is None:
            continue
        side = str(t.get("side", "")).upper()
        if side not in by_side:
            continue
        net = t["net_pnl"] if t.get("net_pnl") is not None else (
            float(t.get("realized_pnl", 0.0) or 0.0) - float(t.get("fee", 0.0) or 0.0)
        )
        by_side[side].append({
            "net_pnl": float(net),
            "fee": float(t.get("fee", 0.0) or 0.0),
        })
    for side, rows in by_side.items():
        out[side] = _side_metrics(rows)
    longs, shorts = out["LONG"], out["SHORT"]
    total = longs["trades"] + shorts["trades"]
    out["long_share_pct"] = round(longs["trades"] / total * 100.0, 2) if total else 0.0
    out["short_share_pct"] = round(shorts["trades"] / total * 100.0, 2) if total else 0.0
    return out


def _side_metrics(rows: List[Dict[str, float]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "trades": 0, "wins": 0, "losses": 0, "win_rate_pct": 0.0,
            "profit_factor": None, "profit_factor_str": "0.00",
            "expectancy": 0.0, "avg_win": 0.0,
            "avg_loss": 0.0, "net_pnl": 0.0, "gross_profit": 0.0,
            "gross_loss": 0.0, "total_fees": 0.0,
        }
    wins = [r["net_pnl"] for r in rows if r["net_pnl"] > 0]
    losses = [r["net_pnl"] for r in rows if r["net_pnl"] <= 0]
    gp = sum(wins)
    gl = abs(sum(losses))
    pf = (gp / gl) if gl > 0 else (None if gp > 0 else 0.0)
    return {
        "trades": n,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(len(wins) / n * 100.0, 2),
        "profit_factor": round(pf, 4) if pf is not None else None,
        "profit_factor_str": "inf" if pf is None else f"{pf:.2f}",
        "expectancy": round((gp - gl) / n, 6),
        "avg_win": round(gp / len(wins), 6) if wins else 0.0,
        "avg_loss": round(gl / len(losses), 6) if losses else 0.0,
        "net_pnl": round(gp - gl, 6),
        "gross_profit": round(gp, 6),
        "gross_loss": round(gl, 6),
        "total_fees": round(sum(r["fee"] for r in rows), 6),
    }


def max_drawdown(equity_curve: Sequence[float]) -> float:
    """Peak-to-trough max drawdown as a percentage (0..100)."""
    peak = -math.inf
    max_dd = 0.0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        if peak > 0:
            dd = (peak - eq) / peak
            if dd > max_dd:
                max_dd = dd
    return max_dd * 100.0


class PerformanceCalculator:
    """Stateful accumulator: feed completed trades + equity points, read metrics."""

    def __init__(self) -> None:
        self.trades: List[Dict[str, Any]] = []
        self.equity_curve: List[float] = []
        self.initial_equity: Optional[float] = None

    # ------------------------------------------------------------------ feed
    def add_trade(self, trade: Dict[str, Any]) -> None:
        self.trades.append(trade)

    def add_trades(self, trades: Iterable[Dict[str, Any]]) -> None:
        for t in trades:
            self.add_trade(t)

    def set_equity_curve(self, curve: Sequence[float], initial: Optional[float] = None) -> None:
        self.equity_curve = [float(x) for x in curve]
        if initial is not None:
            self.initial_equity = float(initial)

    def realized_equity_curve(self, initial_equity: float) -> List[float]:
        """Equity after each completed trade (fallback when no tick curve)."""
        curve = [float(initial_equity)]
        for t in _clean_trades(self.trades):
            curve.append(curve[-1] + t["net_pnl"])
        return curve

    # ------------------------------------------------------------------ read
    def compute(self, initial_equity: Optional[float] = None) -> Dict[str, Any]:
        trades = _clean_trades(self.trades)
        n = len(trades)
        wins = [t for t in trades if t["net_pnl"] > 0]
        losses = [t for t in trades if t["net_pnl"] <= 0]

        gross_profit = sum(t["net_pnl"] for t in wins)
        gross_loss = abs(sum(t["net_pnl"] for t in losses))
        net_pnl = gross_profit - gross_loss
        total_fees = sum(t["fee"] for t in trades)

        if gross_loss > 0:
            profit_factor: Optional[float] = gross_profit / gross_loss
        elif gross_profit > 0:
            profit_factor = None  # no losses at all: infinite PF
        else:
            profit_factor = 0.0

        win_rate = (len(wins) / n * 100.0) if n else 0.0
        avg_win = gross_profit / len(wins) if wins else 0.0
        avg_loss = (gross_loss / len(losses)) if losses else 0.0
        expectancy = (net_pnl / n) if n else 0.0
        payoff = (avg_win / avg_loss) if avg_loss > 0 else (None if avg_win else 0.0)

        roes = [t["roe_pct"] for t in trades if t.get("roe_pct")]
        if len(roes) >= 2:
            mean_r = sum(roes) / len(roes)
            var = sum((r - mean_r) ** 2 for r in roes) / len(roes)
            sharpe_proxy = (mean_r / math.sqrt(var)) if var > 1e-12 else 0.0
        else:
            sharpe_proxy = 0.0

        durations = [t["duration_seconds"] for t in trades if t["duration_seconds"] > 0]
        avg_duration = (sum(durations) / len(durations)) if durations else 0.0

        # Drawdown: prefer the supplied mark-to-market curve, else realized curve.
        ie = initial_equity if initial_equity is not None else self.initial_equity
        if self.equity_curve:
            dd = max_drawdown(self.equity_curve)
        elif ie is not None:
            dd = max_drawdown(self.realized_equity_curve(ie))
        else:
            dd = 0.0

        # Exit-reason and regime breakdowns (diagnostics, not vanity metrics).
        reason_counts: Dict[str, int] = {}
        for t in trades:
            key = t["reason"] or "UNKNOWN"
            reason_counts[key] = reason_counts.get(key, 0) + 1
        regime_stats: Dict[str, Dict[str, float]] = {}
        for t in trades:
            g = regime_stats.setdefault(
                t["regime"], {"trades": 0, "net_pnl": 0.0, "wins": 0}
            )
            g["trades"] += 1
            g["net_pnl"] += t["net_pnl"]
            g["wins"] += 1 if t["net_pnl"] > 0 else 0

        roi_pct = (net_pnl / ie * 100.0) if (ie is not None and ie > 0) else 0.0

        return {
            "total_trades": n,
            "winning_trades": len(wins),
            "losing_trades": len(losses),
            "direction_stats": direction_stats(trades),
            "win_rate": win_rate,
            "win_rate_str": f"{win_rate:.1f}%",
            "gross_profit": round(gross_profit, 6),
            "gross_loss": round(gross_loss, 6),
            "net_pnl": round(net_pnl, 6),
            "total_fees": round(total_fees, 6),
            "profit_factor": profit_factor,
            "profit_factor_str": (
                "inf" if profit_factor is None else f"{profit_factor:.2f}"
            ),
            "avg_win": round(avg_win, 6),
            "avg_loss": round(avg_loss, 6),
            "payoff_ratio": (round(payoff, 3) if payoff is not None else None),
            "expectancy": round(expectancy, 6),
            "expectancy_str": f"{expectancy:+.4f}",
            "sharpe_proxy": round(sharpe_proxy, 4),
            "avg_duration_seconds": round(avg_duration, 1),
            "max_drawdown_pct": round(dd, 2),
            "max_drawdown_str": f"{dd:.2f}%",
            "roi_pct": round(roi_pct, 2) if ie is not None else None,
            "exit_reasons": reason_counts,
            "regime_stats": regime_stats,
        }


def compute_metrics(
    trades: Iterable[Dict[str, Any]],
    equity_curve: Optional[Sequence[float]] = None,
    initial_equity: Optional[float] = None,
) -> Dict[str, Any]:
    """One-shot helper around PerformanceCalculator."""
    calc = PerformanceCalculator()
    calc.add_trades(trades)
    if equity_curve is not None:
        calc.set_equity_curve(equity_curve, initial_equity)
    return calc.compute(initial_equity)


def format_metrics(m: Dict[str, Any]) -> str:
    """Human-readable one-line summary used by CLI and reports."""
    return (
        f"trades={m['total_trades']} win_rate={m['win_rate_str']} "
        f"PF={m['profit_factor_str']} net=${m['net_pnl']:+.4f} "
        f"fees=${m['total_fees']:.4f} maxDD={m['max_drawdown_str']} "
        f"expectancy={m['expectancy_str']}"
    )
