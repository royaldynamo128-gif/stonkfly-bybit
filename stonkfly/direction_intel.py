"""
stonkfly/direction_intel.py
===========================
Condition-aware LONG/SHORT direction intelligence for the Fly Brain system.

Purpose
-------
"Do NOT assume LONG and SHORT should always be traded equally."  This module
builds, validates and serves a *direction policy*: for each measurable market
condition bucket, which direction (LONG / SHORT / NEITHER) historically had
the stronger edge, with statistical guard-rails:

  * discovery on TRAIN data only,
  * selection confirmed on VALIDATION data,
  * the FINAL HOLDOUT is never used for policy selection,
  * minimum sample counts and minimum edge thresholds before a direction is
    enabled in a bucket,
  * Wilson score intervals on win rate to avoid "2/2 = 100% WR" traps.

Conditions (all computed from completed daily/8h data — no look-ahead)
----------------------------------------------------------------------
  trend_regime      EMA20d-vs-EMA50d + slope      UP / DOWN / FLAT
  btc_regime        BTC EMA20d-vs-EMA50d          UP / DOWN / FLAT
                    (market-wide risk factor for alts)
  vol_tercile       ATR14d percentile             LOW / MID / HIGH
  volume_tercile    20d mean volume percentile    LOW / MID / HIGH
  momentum_state    7d momentum                   EXPANSION_UP / EXPANSION_DOWN / NEUTRAL
  funding_state     latest 8h funding             POSITIVE_HEAVY / POSITIVE / NEUTRAL / NEGATIVE / NEGATIVE_HEAVY
  liq_pressure      cascade proxy: 1-day displacement x volume z  NONE / MILD / EXTREME
                    (liquidation-cascade proxy built from taker-flow imbalance
                     and range displacement — Binance stopped publishing
                     liquidationSnapshot archives, so the proxy is honest and
                     documented)
  mtf_align         EMA20d vs EMA50d vs EMA100d   ALIGNED_UP / ALIGNED_DOWN / MIXED
  distance_to_range position vs prior 20d range  NEAR_LOW / MIDDLE / NEAR_HIGH

Policy format (JSON, `models/direction_policy.json`)
----------------------------------------------------
{
  "version": 2,
  "selected_on": {"train": "...", "validation": "..."},
  "rules": [
    {
      "conditions": {"trend_regime": "DOWN", "btc_regime": "DOWN"},   # AND-combined
      "direction": "SHORT",
      "train": {"n": 41, "wr": 0.51, "pf": 1.62},
      "validation": {"n": 12, "wr": 0.58, "pf": 1.71},
      "reason": "..."
    },
    ...
  ],
  "default": {"direction": "FLAT", "reason": "no validated edge in residual buckets"}
}

The policy is consulted as a VETO: it can block a direction the signal engine
proposed; it never creates a trade on its own.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger("stonkfly.direction_intel")

DAY_MS = 86_400_000

# ---------------------------------------------------------------------------
# Condition feature construction (daily, vectorized, no look-ahead)
# ---------------------------------------------------------------------------

EMA_SPAN_FAST = 20
EMA_SPAN_MID = 50
EMA_SPAN_SLOW = 100
MIN_SAMPLES_TRAIN = 20       # a bucket needs >= this many TRAIN trades per direction
MIN_SAMPLES_VAL = 6          # ... and >= this many VALIDATION trades to confirm
MIN_EDGE_PF = 1.05           # validation PF must exceed this to enable a direction
MIN_EDGE_WR = 0.50           # validation win rate must exceed this
LIQ_EXTREME_DISP = 0.07      # |1d return| >= 7%  → cascade-scale displacement
LIQ_EXTREME_VOLZ = 2.0       # volume z >= 2      → cascade-scale participation


def _ema(x: np.ndarray, span: int) -> np.ndarray:
    """First-value-seeded EMA (same recursion as stonkfly.trend.pd_ema)."""
    x = np.asarray(x, dtype=np.float64)
    alpha = 2.0 / (span + 1.0)
    if len(x) <= 1:
        return x.copy()
    from scipy.signal import lfilter, lfilter_zi
    coef = float(lfilter_zi([alpha], [1.0, -(1.0 - alpha)])[0])
    y, _ = lfilter([alpha], [1.0, -(1.0 - alpha)], x, zi=np.asarray([coef * float(x[0])], dtype=np.float64))
    return y


def _rma(x: np.ndarray, span: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= 1:
        return x.copy()
    from scipy.signal import lfilter, lfilter_zi
    alpha = 1.0 / span
    coef = float(lfilter_zi([alpha], [1.0, -(1.0 - alpha)])[0])
    y, _ = lfilter([alpha], [1.0, -(1.0 - alpha)], x, zi=np.asarray([coef * float(x[0])], dtype=np.float64))
    return y


def _true_range(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:
    prev_c = np.r_[c[0], c[:-1]]
    return np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))


def _tercile_labels(v: np.ndarray) -> np.ndarray:
    """LOW / MID / HIGH terciles of a series, computed EXPANDING (no future peek):
    at index i the tercile boundaries come from v[0..i]."""
    out = np.full(len(v), "MID", dtype=object)
    for i in range(len(v)):
        if i < 60 or not np.isfinite(v[i]):
            out[i] = "MID"
            continue
        hist = v[max(0, i - 1460):i + 1]  # up to ~4y expanding window
        hist = hist[np.isfinite(hist)]
        if len(hist) < 60:
            out[i] = "MID"
            continue
        q1, q2 = np.quantile(hist, [1 / 3, 2 / 3])
        if v[i] <= q1:
            out[i] = "LOW"
        elif v[i] >= q2:
            out[i] = "HIGH"
        else:
            out[i] = "MID"
    return out


def build_daily_conditions(
    daily: Dict[str, np.ndarray],
    funding_rate: Optional[np.ndarray] = None,   # aligned per-day (last 8h rate of the day)
    taker_buy_ratio: Optional[np.ndarray] = None,  # aligned per-day (day's taker buy share)
    btc_daily: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """Builds the condition frame. All values at index i use data up to and
    including day i's close (the decision point). `funding_rate` and
    `taker_buy_ratio` must be SHIFTED so index i holds the value KNOWN at day
    i's close (e.g. the day's final funding fix)."""
    c = np.asarray(daily["close"], dtype=np.float64)
    h = np.asarray(daily["high"], dtype=np.float64)
    l = np.asarray(daily["low"], dtype=np.float64)
    v = np.asarray(daily.get("volume", np.full(len(c), 1.0)), dtype=np.float64)
    n = len(c)

    ema20 = _ema(c, EMA_SPAN_FAST)
    ema50 = _ema(c, EMA_SPAN_MID)
    ema100 = _ema(c, EMA_SPAN_SLOW)
    atr14 = _rma(_true_range(h, l, c), 14)
    atr_pct = atr14 / np.maximum(c, 1e-12)
    mom7 = np.full(n, np.nan)
    mom7[7:] = c[7:] / c[:-7] - 1.0
    vol20 = np.convolve(v, np.ones(20) / 20.0, mode="full")[:n]
    for i in range(n):  # causal 20d mean volume
        vol20[i] = v[max(0, i - 19):i + 1].mean()

    # ---- trend regime (symbol's own) ----
    trend_regime = np.full(n, "FLAT", dtype=object)
    slope = ema20 - np.r_[ema20[0], ema20[:-1]]
    up = (c > ema50) & (ema20 > ema50) & (slope >= 0)
    dn = (c < ema50) & (ema20 < ema50) & (slope <= 0)
    trend_regime[up] = "UP"
    trend_regime[dn] = "DOWN"

    # ---- BTC regime (cross-asset risk factor) ----
    btc_regime = np.full(n, "FLAT", dtype=object)
    if btc_daily is not None and len(btc_daily.get("close", [])) == n:
        bc = np.asarray(btc_daily["close"], dtype=np.float64)
        bh = np.asarray(btc_daily["high"], dtype=np.float64)
        bl = np.asarray(btc_daily["low"], dtype=np.float64)
        b20 = _ema(bc, EMA_SPAN_FAST)
        b50 = _ema(bc, EMA_SPAN_MID)
        bslope = b20 - np.r_[b20[0], b20[:-1]]
        btc_regime[(bc > b50) & (b20 > b50) & (bslope >= 0)] = "UP"
        btc_regime[(bc < b50) & (b20 < b50) & (bslope <= 0)] = "DOWN"

    # ---- multi-timeframe alignment ----
    mtf = np.full(n, "MIXED", dtype=object)
    mtf[(ema20 > ema50) & (ema50 > ema100)] = "ALIGNED_UP"
    mtf[(ema20 < ema50) & (ema50 < ema100)] = "ALIGNED_DOWN"

    # ---- momentum state ----
    momentum = np.full(n, "NEUTRAL", dtype=object)
    momentum[(mom7 > 0.08)] = "EXPANSION_UP"
    momentum[(mom7 < -0.08)] = "EXPANSION_DOWN"

    # ---- funding state (crowding) ----
    funding_state = np.full(n, "NEUTRAL", dtype=object)
    if funding_rate is not None and len(funding_rate) == n:
        fr = np.asarray(funding_rate, dtype=np.float64)
        funding_state[(fr > 0.0003)] = "POSITIVE_HEAVY"
        funding_state[(fr > 0.0001) & (fr <= 0.0003)] = "POSITIVE"
        funding_state[(fr < -0.0003)] = "NEGATIVE_HEAVY"
        funding_state[(fr < -0.0001) & (fr >= -0.0003)] = "NEGATIVE"

    # ---- liquidation-cascade proxy ----
    # Binance liquidationSnapshot archives are no longer published; the proxy
    # combines (a) extreme single-day displacement, (b) volume participation,
    # (c) aggressive taker flow skew. All three fire together in real cascades.
    ret1 = np.full(n, np.nan)
    ret1[1:] = c[1:] / c[:-1] - 1.0
    vol_z = np.full(n, np.nan)
    if n > 20:
        v_mean = vol20
        v_std = np.zeros(n)
        for i in range(n):
            window = v[max(0, i - 19):i + 1]
            v_std[i] = window.std()
        vol_z = (v - v_mean) / np.maximum(v_std, 1e-12)
    taker_skew = np.full(n, np.nan)
    if taker_buy_ratio is not None and len(taker_buy_ratio) == n:
        tr_ = np.asarray(taker_buy_ratio, dtype=np.float64)
        # aggressive buy share deviation from neutral 0.5
        taker_skew = tr_ - 0.5
    liq_pressure = np.full(n, "NONE", dtype=object)
    extreme_disp = np.nan_to_num(np.abs(ret1), nan=0.0) >= LIQ_EXTREME_DISP
    extreme_vol = np.nan_to_num(vol_z, nan=0.0) >= LIQ_EXTREME_VOLZ
    liq_pressure[extreme_disp & extreme_vol] = "EXTREME"
    liq_pressure[(extreme_disp | extreme_vol) & ~(extreme_disp & extreme_vol)] = "MILD"

    # direction of the cascade (which side got flushed)
    liq_side = np.full(n, "NONE", dtype=object)
    is_extreme = liq_pressure == "EXTREME"
    liq_side[is_extreme & (ret1 < 0)] = "LONG_FLUSH"    # longs liquidated (price dumped)
    liq_side[is_extreme & (ret1 > 0)] = "SHORT_FLUSH"   # shorts liquidated (price squeezed)

    # ---- position vs prior 20d range ----
    prior_hi = np.full(n, np.nan)
    prior_lo = np.full(n, np.nan)
    for i in range(20, n):
        prior_hi[i] = h[i - 20:i].max()
        prior_lo[i] = l[i - 20:i].min()
    dist_range = np.full(n, "MIDDLE", dtype=object)
    with np.errstate(invalid="ignore"):
        near_hi = np.isfinite(prior_hi) & (c >= prior_hi - 0.25 * (prior_hi - prior_lo))
        near_lo = np.isfinite(prior_lo) & (c <= prior_lo + 0.25 * (prior_hi - prior_lo))
    dist_range[near_hi] = "NEAR_HIGH"
    dist_range[near_lo] = "NEAR_LOW"

    # ---- volatility & volume terciles (expanding, causal) ----
    vol_tercile = _tercile_labels(atr_pct)
    volume_tercile = _tercile_labels(vol20)

    return {
        "trend_regime": trend_regime,
        "btc_regime": btc_regime,
        "mtf_align": mtf,
        "momentum_state": momentum,
        "funding_state": funding_state,
        "liq_pressure": liq_pressure,
        "liq_side": liq_side,
        "dist_range": dist_range,
        "vol_tercile": vol_tercile,
        "volume_tercile": volume_tercile,
        # raw numeric context kept for policy conditions on magnitudes
        "funding_rate": np.nan_to_num(funding_rate, nan=0.0) if funding_rate is not None else np.zeros(n),
        "mom7": np.nan_to_num(mom7, nan=0.0),
        "ret1": np.nan_to_num(ret1, nan=0.0),
        "atr_pct": np.nan_to_num(atr_pct, nan=0.0),
        "ema20": ema20, "ema50": ema50, "ema100": ema100,
    }


CONDITION_KEYS = [
    "trend_regime", "btc_regime", "mtf_align", "momentum_state",
    "funding_state", "liq_pressure", "liq_side", "dist_range",
    "vol_tercile", "volume_tercile",
]


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def wilson_lower_bound(wins: int, n: int, z: float = 1.96) -> float:
    """Wilson score lower bound for a binomial win-rate (avoids 2/2 = 100%)."""
    if n == 0:
        return 0.0
    p = wins / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, max(0.0, (centre - margin) / denom))


def side_stats(nets: Sequence[float]) -> Dict[str, Any]:
    nets = [x for x in nets if x is not None and np.isfinite(x)]
    n = len(nets)
    if n == 0:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "expectancy": 0.0, "avg_win": 0.0,
                "avg_loss": 0.0, "net": 0.0, "wr_wilson_lb": 0.0}
    wins = [x for x in nets if x > 0]
    losses = [x for x in nets if x <= 0]
    gp = sum(wins)
    gl = abs(sum(losses))
    wr = len(wins) / n
    return {
        "n": n,
        "wr": round(wr, 4),
        "wr_wilson_lb": round(wilson_lower_bound(len(wins), n), 4),
        "pf": round(gp / gl, 4) if gl > 0 else (None if gp > 0 else 0.0),
        "expectancy": round(sum(nets) / n, 6),
        "avg_win": round(gp / len(wins), 6) if wins else 0.0,
        "avg_loss": round(gl / len(losses), 6) if losses else 0.0,
        "net": round(sum(nets), 6),
    }


# ---------------------------------------------------------------------------
# Directional performance matrix
# ---------------------------------------------------------------------------

def direction_matrix(
    conditions: Dict[str, np.ndarray],
    trades: List[Dict[str, Any]],
    day_index_key: str = "entry_day",
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """condition_value -> {LONG: stats, SHORT: stats} matrix for ONE condition
    key, plus every evaluated combination. `trades` must carry the day index
    at entry (`entry_day`) and net PnL (`net_pnl`) and `side`."""
    # single-condition matrices
    matrices: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for key in CONDITION_KEYS:
        series = conditions.get(key)
        if series is None:
            continue
        mat: Dict[str, Dict[str, Any]] = {}
        values = list(dict.fromkeys(series)) if len(series) else []
        for val in values:
            rows_long = [t["net_pnl"] for t in trades
                         if t.get("side") == "LONG" and day_index_key in t
                         and 0 <= t[day_index_key] < len(series)
                         and series[t[day_index_key]] == val]
            rows_short = [t["net_pnl"] for t in trades
                          if t.get("side") == "SHORT" and day_index_key in t
                          and 0 <= t[day_index_key] < len(series)
                          and series[t[day_index_key]] == val]
            mat[str(val)] = {"LONG": side_stats(rows_long), "SHORT": side_stats(rows_short)}
        matrices[key] = mat
    return matrices


def preferred_directions(matrices: Dict[str, Dict[str, Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    """For each single-condition bucket: the direction with the stronger edge,
    or NEITHER when no side clears the guard-rails. Diagnostics only — policy
    selection uses train+validation jointly (see select_policy)."""
    out: Dict[str, Dict[str, Any]] = {}
    for key, mat in matrices.items():
        rows = {}
        for val, sides in mat.items():
            L, S = sides["LONG"], sides["SHORT"]
            prefer = "NEITHER"
            why = "insufficient samples"
            if L["n"] >= MIN_SAMPLES_TRAIN and S["n"] >= MIN_SAMPLES_TRAIN:
                if L["pf"] and L["pf"] >= MIN_EDGE_PF and L["wr"] >= MIN_EDGE_WR and L["pf"] >= (S["pf"] or 0):
                    prefer = "LONG"
                    why = f"LONG PF {L['pf']:.2f} vs SHORT PF {S['pf']:.2f}"
                elif S["pf"] and S["pf"] >= MIN_EDGE_PF and S["wr"] >= MIN_EDGE_WR and S["pf"] > (L["pf"] or 0):
                    prefer = "SHORT"
                    why = f"SHORT PF {S['pf']:.2f} vs LONG PF {L['pf']:.2f}"
            rows[val] = {"LONG": L, "SHORT": S, "preferred": prefer, "reason": why}
        out[key] = rows
    return out


# ---------------------------------------------------------------------------
# Policy (loadable by backtester + live loop)
# ---------------------------------------------------------------------------

class DirectionPolicy:
    """Veto-only condition-aware direction gate.

    INTERSECTION semantics: a rule matches when ALL its named conditions match
    the current context; a proposed direction is allowed only if EVERY
    matching rule permits it. A single matching FLAT rule therefore vetoes
    the entry (safety-first). If NO rule matches, `default_direction` applies
    ("BOTH" = no veto). This is deliberately conservative: trades happen only
    where every measured condition signal is permissive.
    """

    def __init__(self, rules: List[Dict[str, Any]], default_direction: str = "BOTH",
                 meta: Optional[Dict[str, Any]] = None):
        self.rules = rules
        self.default_direction = default_direction
        self.meta = meta or {}

    # ---------------------------------------------------------------- decide
    def decide(self, side: str, ctx: Dict[str, Any]) -> Tuple[bool, str]:
        """Returns (allowed, reason). side: 'LONG' or 'SHORT' (1/-1 also ok).

        A direction is allowed only if EVERY matching rule permits it.
        """
        side = {1: "LONG", -1: "SHORT", "1": "LONG", "-1": "SHORT"}.get(side, str(side).upper())
        if side not in ("LONG", "SHORT"):
            return True, "policy ignores non-directional proposals"
        matched = self._matching_rules(ctx)
        if not matched:
            allowed_dirs = set(d.upper() for d in ([self.default_direction] if isinstance(self.default_direction, str) else self.default_direction))
            if not allowed_dirs or "BOTH" in allowed_dirs or side in allowed_dirs:
                return True, "default: direction allowed"
            return False, f"default: only {sorted(allowed_dirs)} allowed, {side} vetoed"
        for rule in matched:
            direction = str(rule.get("direction", "BOTH")).upper()
            conds = rule.get("conditions", {})
            if direction not in ("BOTH", side):
                return False, f"policy rule {conds}: only {direction} enabled, {side} vetoed"
        return True, f"policy: {len(matched)} matching rule(s) permit {side}"

    def preferred(self, ctx: Dict[str, Any]) -> str:
        """LONG / SHORT / BOTH / FLAT for the dashboard ('current bias').

        Intersects all matching rules: any FLAT match -> FLAT; else the
        common permitted direction (BOTH if rules disagree)."""
        matched = self._matching_rules(ctx)
        if not matched:
            return str(self.default_direction).upper()
        permitted: set = set()
        for rule in matched:
            d = str(rule.get("direction", "BOTH")).upper()
            permitted |= {"LONG", "SHORT"} if d == "BOTH" else {d}
            if d == "FLAT":
                return "FLAT"
        if permitted == {"LONG", "SHORT"}:
            return "BOTH"
        return next(iter(permitted)) if permitted else "FLAT"

    def reason_for(self, ctx: Dict[str, Any]) -> str:
        matched = self._matching_rules(ctx)
        if not matched:
            return str(self.meta.get("default_reason", "no rule matched; default applies"))
        return " | ".join(
            f"{r.get('conditions')}: {str(r.get('direction', 'BOTH')).upper()}" for r in matched
        )

    def _matching_rules(self, ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
        out = []
        for rule in self.rules:
            conds = rule.get("conditions", {})
            if conds and all(str(ctx.get(k, "")) == str(v) for k, v in conds.items()):
                out.append(rule)
        return out

    # ------------------------------------------------------------ persistence
    def describe(self) -> Dict[str, Any]:
        return {
            "version": self.meta.get("version", 2),
            "selected_on": self.meta.get("selected_on", {}),
            "rules": self.rules,
            "default": self.default_direction,
            "role": "veto-only condition-aware direction gate",
        }

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.describe(), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> Optional["DirectionPolicy"]:
        try:
            raw = json.loads(Path(path).read_text())
            return cls(
                rules=list(raw.get("rules", [])),
                default_direction=str(raw.get("default", "BOTH")),
                meta=raw,
            )
        except Exception as e:
            logger.warning("direction policy load failed: %s", e)
            return None


# ---------------------------------------------------------------------------
# Policy selection (TRAIN discovery -> VALIDATION confirmation)
# ---------------------------------------------------------------------------

@dataclass
class SelectionConfig:
    min_train: int = 15              # min TRAIN trades per bucket+direction
    min_val: int = 5                 # min VALIDATION trades per bucket+direction
    min_train_pf: float = 1.10       # train PF floor for a direction candidate
    min_val_pf: float = 1.05         # validation PF floor to confirm
    max_rules: int = 12              # policy complexity budget
    # NOTE: no fixed win-rate floor. Trend systems run WR 35-50% with fat
    # winners; the edge criterion is PROFIT FACTOR + positive expectancy,
    # which is what the guard-rails above test.


def _bucket_nets(trades: List[Dict[str, Any]], conditions: Dict[str, np.ndarray],
                 key: str, val: str, side: str, day_index_key: str = "entry_day") -> List[float]:
    series = conditions[key]
    return [t["net_pnl"] for t in trades
            if t.get("side") == side and day_index_key in t
            and 0 <= t[day_index_key] < len(series)
            and str(series[t[day_index_key]]) == val]


def select_policy(
    train_trades: List[Dict[str, Any]],
    val_trades: List[Dict[str, Any]],
    train_conditions: Dict[str, np.ndarray],
    val_conditions: Dict[str, np.ndarray],
    cfg: Optional[SelectionConfig] = None,
) -> Tuple[DirectionPolicy, Dict[str, Any]]:
    """Builds the direction policy from train+validation trade outcomes.

    Candidate rules are single-condition buckets (kept deliberately simple to
    avoid combinatorial overfitting). For each bucket+direction, the
    PRE-REGISTERED decision criterion:
      ENABLE D   iff train PF >= min_train_pf (n >= min_train)
                 AND val PF >= min_val_pf (n >= min_val) with val expectancy > 0
      DISABLE D  iff train PF <  min_train_pf (n >= min_train)
                 AND val PF <  min_val_pf (n >= min_val)          [consistent loss]
      MIXED      otherwise -> NO RULE for that direction (unresolved evidence;
                  the bucket keeps the default, which is BOTH)
    Bucket decision from the per-direction outcomes:
      only LONG enabled                  -> LONG
      only SHORT enabled                 -> SHORT
      both enabled                       -> BOTH
      both disabled                      -> FLAT
      anything mixed / insufficient      -> no rule (default BOTH)
    Rules are ranked by validated edge and the top `max_rules` survive.
    """
    cfg = cfg or SelectionConfig()
    candidates: List[Dict[str, Any]] = []

    for key in CONDITION_KEYS:
        if key not in train_conditions or key not in val_conditions:
            continue
        tr_series = train_conditions[key]
        vals = [str(v) for v in dict.fromkeys(tr_series)]
        for val in vals:
            verdict: Dict[str, str] = {}
            stats: Dict[str, Dict[str, Any]] = {}
            for side in ("LONG", "SHORT"):
                tr = side_stats(_bucket_nets(train_trades, train_conditions, key, val, side))
                va = side_stats(_bucket_nets(val_trades, val_conditions, key, val, side))
                stats[side] = {"train": tr, "validation": va}
                if tr["n"] == 0 and va["n"] == 0:
                    verdict[side] = "ABSENT"   # this direction's signals never occur here
                    continue
                if tr["n"] < cfg.min_train or va["n"] < cfg.min_val:
                    verdict[side] = "INSUFFICIENT"
                    continue
                train_good = bool(tr["pf"]) and tr["pf"] >= cfg.min_train_pf
                val_good = bool(va["pf"]) and va["pf"] >= cfg.min_val_pf and va["expectancy"] > 0
                if train_good and val_good:
                    verdict[side] = "ENABLE"
                elif (not train_good) and (not val_good):
                    verdict[side] = "DISABLE"
                else:
                    verdict[side] = "MIXED"
            present = [s for s, v in verdict.items() if v != "ABSENT"]
            if not present:
                continue
            if any(verdict[s] in ("INSUFFICIENT", "MIXED") for s in present):
                continue  # unresolved evidence for a direction that occurs here
            enabled = [s for s in present if verdict[s] == "ENABLE"]
            if len(enabled) == len(present):
                direction, why = ("BOTH" if len(present) == 2 else present[0]), "all occurring directions validated"
            elif not enabled:
                direction, why = "FLAT", "all occurring directions consistently unprofitable"
            else:
                direction, why = enabled[0], f"only {enabled[0]} validated"
            sides_ok = stats
            tr_l = sides_ok.get("LONG", {}).get("train", {})
            va_l = sides_ok.get("LONG", {}).get("validation", {})
            tr_s = sides_ok.get("SHORT", {}).get("train", {})
            va_s = sides_ok.get("SHORT", {}).get("validation", {})
            score = max(
                (va_l.get("expectancy", 0.0) or 0.0) * (va_l.get("n", 0) or 0),
                (va_s.get("expectancy", 0.0) or 0.0) * (va_s.get("n", 0) or 0),
            )
            candidates.append({
                "conditions": {key: val},
                "direction": direction,
                "train": {"LONG": tr_l, "SHORT": tr_s},
                "validation": {"LONG": va_l, "SHORT": va_s},
                "score": score,
                "reason": (
                    f"{key}={val}: {why} | "
                    f"LONG train PF {tr_l.get('pf') if tr_l.get('pf') is not None else 0:.2f} (n={tr_l.get('n', 0)}) "
                    f"val PF {va_l.get('pf') if va_l.get('pf') is not None else 0:.2f} (n={va_l.get('n', 0)}) | "
                    f"SHORT train PF {tr_s.get('pf') if tr_s.get('pf') is not None else 0:.2f} (n={tr_s.get('n', 0)}) "
                    f"val PF {va_s.get('pf') if va_s.get('pf') is not None else 0:.2f} (n={va_s.get('n', 0)})"
                ),
            })

    # de-duplicate by conditions; keep the highest-score decision
    best: Dict[str, Dict[str, Any]] = {}
    for cand in candidates:
        k = json.dumps(cand["conditions"], sort_keys=True)
        if k not in best or cand["score"] > best[k]["score"]:
            best[k] = cand
    # FLAT rules first (safest), then by score
    ranked = sorted(
        best.values(),
        key=lambda r: (0 if r["direction"] == "FLAT" else 1, -r["score"]),
    )[: cfg.max_rules]

    policy = DirectionPolicy(
        rules=ranked,
        default_direction="BOTH",
        meta={
            "version": 2,
            "selected_on": {
                "method": "single-condition buckets; train discovery + validation confirmation; three-way LONG/SHORT/FLAT",
                "guard_rails": {
                    "min_train_trades": cfg.min_train, "min_val_trades": cfg.min_val,
                    "min_train_pf": cfg.min_train_pf, "min_val_pf": cfg.min_val_pf,
                    "max_rules": cfg.max_rules,
                    "validation_expectancy_positive": True,
                },
            },
            "default_reason": "no validated directional edge for this bucket; both sides allowed",
        },
    )
    report = {
        "n_candidates": len(candidates),
        "n_rules": len(ranked),
        "rules": ranked,
    }
    return policy, report


# ---------------------------------------------------------------------------
# Trade-level context extraction (entry-day condition snapshot)
# ---------------------------------------------------------------------------

def trade_context(conditions: Dict[str, np.ndarray], day_index: int) -> Dict[str, Any]:
    """Condition values for a given day index (the entry decision day)."""
    ctx: Dict[str, Any] = {}
    for key in CONDITION_KEYS:
        series = conditions.get(key)
        ctx[key] = str(series[day_index]) if series is not None and 0 <= day_index < len(series) else ""
    return ctx
