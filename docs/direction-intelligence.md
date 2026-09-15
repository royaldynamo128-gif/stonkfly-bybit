# Direction Intelligence — LONG/SHORT Upgrade (Phase 2)

This document is the complete, honest record of the LONG/SHORT backtesting and
direction-intelligence upgrade: what was diagnosed, what was built, what the
data said, and what shipped. Every number below comes from committed artifacts
(`docs/*.json`, `models/direction_policy.json`) and is reproducible from the
scripts listed in the appendix.

---

## 1. The reported bug: "almost exclusively SHORT trades"

**Verdict: not a code bug — a bear-market signal distribution, made to LOOK
like a bug by dashboard aggregation. The full LONG pipeline was verified
end-to-end and is correct.**

### What was measured

The complete path was instrumented per direction
(signal → direction gate → risk checks → order simulation → position
management → exits → P&L → metrics → dashboard) on BOTH engines:

**1m engine (v1 + v2), holdout window 2025-10-25..2026-09-01** — the window
the user observed:

| Symbol | Breakout signals UP/DN | Proposals L/S | Executed L/S | SHORT share |
|--------|------------------------|---------------|--------------|-------------|
| BTCUSDT | 13,249 / 14,430 | 11,429 / 12,527 | 35 / 45 | 56% |
| ETHUSDT | 12,014 / 13,052 | 10,823 / 11,852 | 43 / 50 | 54% |
| SOLUSDT | 10,005 / 11,137 | 10,005 / 11,137 | 40 / 54 | 57% |
| XRPUSDT | 10,067 / 11,379 | 10,067 / 11,379 | 46 / 48 | 51% |

LONG trades are proposed, executed, exited and P&L-accounted on every symbol.
The SHORT lean (51-57%, not "almost exclusive") tracks the raw breakout
distribution one-to-one: the holdout was a -33% to -54% bear market, so
down-side breakouts outnumbered up-side breakouts.

**Trend engine, TRAIN 2021-01..2024-12** (bull period) — the mirror image:
LONG signals outnumber SHORT signals ~2:1 (e.g. BTC 88 vs 45) and trades
follow (33 LONG vs 24 SHORT). Same code, opposite regime, opposite skew.

### Why it looked like "almost only SHORT"

1. **Regime**: 2025-10..2026-08 was a persistent bear market (BTC -33.7%,
   ETH -43.2%, SOL -53.6%, XRP -53.2%). Downside breakouts dominated.
2. **Cooldown compression**: on the 1m engine ~11k proposals per side are
   compressed to ~40-50 executed trades per side by the cooldown (the top
   rejection reason, symmetric on both sides: ~10.2k LONG vs ~11.1k SHORT).
   The few visible trades therefore cluster, and in a bear market they
   cluster SHORT.
3. **Dashboard**: the phase-1 dashboard had no per-side breakdown panel, so
   a run of SHORT fills read as "SHORT only". Fixed this phase (section 6).

### What was verified (not assumed)

- `tests/test_direction_symmetry.py`: a reflected price series
  (p → 2C−p, true range preserved exactly) must flip LONG signals to SHORT
  signals one-for-one and produce mirrored trades — it does.
- Proposal conservation per side: `proposals[side] == executed[side] +
  Σ rejected[side][reason]` — no signal vanishes without a recorded reason.
- `long_only` / `short_only` modes block exactly one side and record
  `DIRECTION_DISABLED` rejections (both engines).
- P&L sign checks: rising-market LONG trades win, falling-market SHORT
  trades win, on constructed fixtures.

---

## 2. Directional performance matrix (spec: condition × direction)

Full matrix: `docs/direction-matrix.json` (event study, engine geometry,
de-overlapped samples, 4 symbols pooled). Conditions (all causal, computed
from completed daily data):

| Key | Values |
|-----|--------|
| trend_regime | UP / DOWN / FLAT (EMA20/50 + slope) |
| btc_regime | UP / DOWN / FLAT (market factor for alts) |
| mtf_align | ALIGNED_UP / ALIGNED_DOWN / MIXED (EMA20/50/100) |
| momentum_state | EXPANSION_UP / EXPANSION_DOWN / NEUTRAL (7d momentum ±8%) |
| funding_state | POSITIVE_HEAVY / POSITIVE / NEUTRAL / NEGATIVE / NEGATIVE_HEAVY |
| liq_pressure | NONE / MILD / EXTREME (cascade proxy, see §3) |
| liq_side | NONE / LONG_FLUSH / SHORT_FLUSH |
| dist_range | NEAR_HIGH / MIDDLE / NEAR_LOW (prior 20d range) |
| vol_tercile | LOW / MID / HIGH (expanding-percentile ATR) |
| volume_tercile | LOW / MID / HIGH |

Headline TRAIN (2021-01..2024-12) findings, per-side profit factors:

- LONG PF by regime: FLAT 2.59, DOWN n/a (no LONG signals fire in DOWN), UP mixed
- SHORT PF: consistently < 1.0 in most buckets on crypto majors (BTC 0.65,
  ETH 0.40, SOL 0.83, XRP 0.81 per-symbol) — shorting 20d-low breakouts on
  majors had negative expectancy through 2021-2025
- The matrix was confirmed on VALIDATION (2024-12..2025-10) before any
  holdout use; the holdout then overturned the SHORT conclusion (see §5) —
  the honest lesson of this phase.

---

## 3. Liquidation-cascade intelligence (spec: no naive rules)

Binance discontinued `liquidationSnapshot` archives, so cascades are
identified by a documented proxy: **EXTREME = |1-day return| ≥ 7% AND
volume z-score ≥ 2.0** (all three of displacement, participation and taker
skew fire together in real cascades; the proxy uses the first two, taker
skew is retained as context).

Event study (`docs/liquidation-intelligence.json`), every EXTREME cascade
day → engine-geometry hypothetical LONG and SHORT trades from the next open:

**TRAIN (2021-01..2024-12, 140 cascade days):**

| Segment | LONG PF | LONG avg | SHORT PF | SHORT avg | Reading |
|---------|---------|----------|----------|-----------|---------|
| LONG_FLUSH (dump) | 0.75 | -1.73% | 0.78 | -1.45% | **both directions lose → NO TRADE** |
| SHORT_FLUSH (squeeze) | 3.60 | +13.80% | 0.46 | -4.68% | LONG continuation in bull years |
| SHORT_FLUSH & trend UP | 4.94 | +19.02% | 0.15 | -7.83% | strongest bucket (train only) |

**VALIDATION (2024-12..2025-10, 19 cascade days):**

| Segment | LONG PF | SHORT PF | Reading |
|---------|---------|----------|---------|
| LONG_FLUSH (dump) | 0.29 | 0.66 | both still lose → NO TRADE holds |
| SHORT_FLUSH (squeeze) | 0.45 | 1.51 | **sign flipped vs train** |

Conclusions (this is exactly why simple rules were forbidden):
1. **After dumps (longs flushed): no trade.** Both directions negative in
   train AND validation. This is the only liquidation rule that survived
   both windows and it is encoded as FLAT rules in the policy
   (`momentum_state=EXPANSION_DOWN → FLAT`, `dist_range=NEAR_LOW → FLAT`).
2. **After squeezes (shorts flushed): no stable rule.** Train says LONG
   continuation (PF 3.60), validation says SHORT reversal (PF 1.51). With
   contradictory evidence across regimes the honest action is no rule —
   "shorts liquidated → always long" is precisely the naive rule the data
   rejects.

---

## 4. The direction policy

`stonkfly/direction_intel.py` implements the machinery; the selected policy
lives in `models/direction_policy.json` (12 single-condition rules, selected
on TRAIN discovery + VALIDATION confirmation with pre-registered
guard-rails: ≥15 train / ≥5 val trades per bucket, train PF ≥ 1.10, val
PF ≥ 1.05, positive val expectancy, Wilson-bounded win rates, 12-rule
complexity budget).

The policy is **veto-only**: it can block a proposed direction; it never
creates trades. Intersection semantics: a direction is allowed only if every
matching rule permits it (a single matching FLAT rule vetoes).

**Path-dependent VALIDATION (real engine, 2024-12..2025-10, same locked
config, `docs/direction-policy-validation.json`):**

| Symbol | Base PF | Gated PF | Base net | Gated net |
|--------|---------|----------|----------|-----------|
| BTCUSDT | 0.95 | 2.12 | -50 | +410 |
| ETHUSDT | 2.12 | 3.54 | +785 | +810 |
| SOLUSDT | 0.98 | 1.95 | -26 | +440 |
| XRPUSDT | 4.53 | 10.93 | +2,273 | +2,693 |
| **Pooled** | | | **+2,982** | **+4,353 (+46%)** |

The improvement came from vetoing SHORT entries (all 35 SHORT entries were
policy-rejected in that window; SHORT PF was 0.00-0.94 per symbol).

---

## 5. Final holdout verdict (single pass, spec J/K)

`docs/final-validation-phase2.json` — holdout 2025-10-25..2026-09-01,
identical locked configs, base vs gated, single pass, no tuning after:

| Config | n | WR | PF | Net | LONG | SHORT |
|--------|---|----|----|-----|------|-------|
| **base** (locked trend engine) | 40 | 47.5% | **1.283** | **+639.71** | 22 trades, WR 32%, net -699 | 18 trades, WR 67%, net +1,339 |
| gated (+ direction policy) | 23 | 34.8% | 0.799 | -299.23 | 23 trades, net -299 | 0 trades (all vetoed) |
| base @ 1.5x fees | 40 | 47.5% | 1.276 | +624.95 | | |
| gated @ 1.5x fees | 23 | 34.8% | 0.793 | -308.13 | | |

**The policy failed out-of-sample.** Its one-sided "LONG-only" rules —
learned from 2021-2025 data where SHORT breakouts on majors consistently
lost — vetoed every SHORT entry in a holdout that turned out to be the first
sustained bear market in the sample, exactly when SHORT breakouts finally
worked (WR 67%, net +1,339). The FLAT rules (no trade after down-cascades /
near range lows) did help (XRP: -558 → -47).

**Shipping decision (documented, conservative):**
- The direction-intelligence MACHINERY ships fully (module, tests, dashboard
  panel, live integration) — it is correct and it makes direction behaviour
  measurable instead of invisible.
- The policy FILE ships as a research artifact.
- The live gate defaults **OFF** (`STONKFLY_DIRECTION_POLICY=on` to enable).
  Rationale: the strongest evidence class available (untouched holdout)
  shows the one-sided rules hurt under regime shift; the default keeps the
  engine identical to the phase-1 validated configuration, whose holdout
  performance (PF 1.28) is the best out-of-sample result in the project.

### Performance targets (honest report)

Targets were ≥80% win rate and PF ≥ 1.40. **Not met.** The best honest
out-of-sample numbers are the base engine's holdout: **WR 47.5%, PF 1.28,
net +1.60% ROI over 10 months, max DD 6.15%** (per-symbol DD range
0.8-6.2%). No configuration that reached the targets did so without
look-ahead or selection bias, and none is reported as if it did. The
validation-window gated numbers (WR 62-71%, PF up to 10.9) are reported for
what they are: in-sample-to-validation selection, overturned by the holdout.

---

## 6. Dashboard (single source of truth)

- Backend: `dashboard/server.py` serves `direction_stats`,
  `direction_diagnostics` and `direction_policy` straight from the run
  loop's performance block, which is computed by the single authoritative
  metric layer (`stonkfly.metrics.direction_stats`) — the same function used
  by both backtesters and the live risk engine. No financial metric is
  computed in the browser; the frontend renders server values only.
- Frontend: new "🧭 Direction Intelligence — LONG vs SHORT" panel:
  per-side trades / WR / PF / expectancy / net P&L / win-loss counts /
  LONG-SHORT share, the direction-policy verdict (applied, current bias,
  reason), and the signal-routing panel (proposed → executed → rejected with
  per-reason counts, per side) that makes a missing side explainable.
- Empty states render explicit placeholders (no fabricated zeros).

---

## 7. Rejection-reason diagnostics (spec G)

Both engines count, per side, every reason a signal did not become a trade:

- Trend engine: `REENTRY_COOLDOWN`, `DIRECTION_DISABLED`,
  `DIRECTION_POLICY`, `END_OF_DATA`, `INVALID_STOP_FRAC`, `INVALID_PRICE`.
- 1m engine: `DIRECTION_DISABLED`, `CORTEX_VETO`, `COOLDOWN`,
  `COST_HURDLE`, `CHOP_REGIME`, `EXHAUSTION`, `COUNTER_TREND`,
  `VOL_ALIGNMENT`, `DAILY_HALT`, `NO_FEATURES`, `ENGINE_VETO`,
  `MIN_NOTIONAL`.
- Zero-trade or one-sided runs are therefore always explainable from the
  counters (e.g. §1's table: the 1m engine's dominant rejection is COOLDOWN,
  symmetric across sides).

Engineering notes documented for posterity:
- The trend engine's cooldown clause blocks an entry DECIDED on the exit day
  itself even at cooldown=0 (`(d - exit_day) <= cooldown`, so the flip-day
  reversal enters at earliest on exit_day+2's open at cooldown 0, and
  exit_day+4 at the locked cooldown=3). Identical for both sides; matches
  the locked configuration all reported results were measured under (full
  semantics documented in `TrendBacktestConfig`).
- SIGNAL_FLIP exits never occur organically with Donchian-20d / 3×ATR / 14d
  geometry (0 of 168 real trades): the stop always sits between entry and
  the opposite breakout level. The mechanism is verified by a constructed
  conflict scenario (`tests/test_signal_conflict.py`).

---

## 8. Test and stress coverage added this phase

- `tests/test_direction_intel.py` (20 tests): policy decide/preferred/save/
  load semantics, intersection + FLAT veto, selection verdicts
  (ENABLE/DISABLE/MIXED/INSUFFICIENT), Wilson bounds, no-look-ahead
  conditions (future-appended data cannot change past labels), tercile
  causality, matrix bucketing, shipped-policy smoke.
- `tests/test_direction_symmetry.py` (12 tests): reflection symmetry
  (signals + trades), LONG/SHORT P&L sign checks, direction restrictions
  with recorded rejections, policy-veto recording, rejection conservation,
  proposal conservation, direction-stats consistency.
- `tests/test_signal_conflict.py` (3 tests): constructed opposite-breakout
  conflict → flip exit + reversal entry, cooldown-clause semantics,
  direction-restricted conflict.
- Stress suite (`scripts/stress_direction_modes.py`, all checks pass):
  mode matrix (both/long_only/short_only on real data with count
  invariants), regime matrix (bull / bear / chop / high-vol / low-vol /
  cascade-dense slices), conflict scenario, portfolio risk cap.
- Full suite: **145 passed, 4 skipped** (skips = optional coinbase SDK /
  data-dependent).
- API-interruption / stale-feed / restart-recovery / dedupe / extreme-price
  behaviours remain covered by `tests/test_failure_modes.py` (10 tests) from
  phase 1 and still pass.

---

## 9. Before / after (same conditions)

| Measurement | Before phase 2 | After phase 2 |
|-------------|----------------|---------------|
| LONG/SHORT visibility (dashboard) | none | per-side panel + policy verdict + routing |
| Per-side metrics | not computed by one source | `metrics.direction_stats` everywhere |
| Signal loss | invisible | per-side rejection counters, both engines |
| Direction choice | symmetric by default (both sides always allowed) | measured per condition; veto-only policy; LIVE default OFF per holdout evidence |
| Validation window net (trend engine) | +2,982 | +4,353 with policy (+46%) |
| Holdout net (trend engine) | +639.71 (base; PF 1.28) | base unchanged; policy -299 → NOT shipped as default |
| LONG-only / SHORT-only modes | trend engine only | both engines + tested invariants |
| Liquidation data use | none | cascade proxy + event study + FLAT-after-dump rules |
| Tests | 110 | 145 |

---

## Appendix: reproduction

| Artifact | Script |
|----------|--------|
| Direction bias diagnosis (both engines, per-side) | `scripts/diagnose_direction_bias.py`, `scripts/diag_1m_holdout_sides.py` |
| Directional matrix + policy selection | `scripts/research_direction_policy.py` |
| Path-dependent validation | `scripts/validate_direction_policy.py` |
| Liquidation event study | `scripts/liquidation_event_study.py` |
| Phase-2 holdout (single pass) | `scripts/final_holdout_phase2.py` |
| Stress suite | `scripts/stress_direction_modes.py` |

(Research scripts live outside the shipped ZIP by design — the ZIP contains
the engine, tests, models and docs; data is regenerable via
`stonkfly.historical_data`.)
