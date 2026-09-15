# Phase-2 Re-validation on the Merged Tree (2026-09-15)

This file records the integration and verification of the phase-2 LONG/SHORT
direction-intelligence work onto the user's fork of the project (which added
dynamic capital sizing: `--profile`, `--sizing-mode`, `--allocation-pct`,
`--risk-pct` / `STONKFLY_PROFILE`, `STONKFLY_SIZING_MODE`,
`STONKFLY_ALLOCATION_PCT`, `STONKFLY_RISK_PCT`, plus defensive dashboard
number formatting and new sizing tests).

## What was merged

The user's fork was based on the phase-1 deliverable. The complete phase-2
change-set was ported on top WITHOUT losing any user modification:

* `stonkfly/direction_intel.py` (new) — condition matrix, event study,
  policy selection, veto-only DirectionPolicy
* `stonkfly/backtest.py`, `stonkfly/trend_backtest.py` — per-direction
  proposal/execution/rejection diagnostics, `allowed_directions` modes
* `stonkfly/metrics.py` — `direction_stats()` (single authoritative
  per-side computation)
* `stonkfly/trend_live.py`, `stonkfly/bybit_client.py` — live condition
  context + policy gate + funding-rate API
* `stonkfly/risk_engine_100x.py` — per-direction entry diagnostics
  (3-way merged with the user's `sizing_mode` changes; both kept)
* `stonkfly/cli.py` — direction-policy switch (default OFF) + diagnostics
  plumbing (3-way merged with the user's sizing CLI; both kept)
* `dashboard/index.html` — "Direction Intelligence — LONG vs SHORT" panel
* `dashboard/server.py` — direction fields in `/state.json`, new
  `/trades.json` endpoint (3-way merged with the user's defensive
  formatting; both kept)
* tests: `test_direction_intel.py` (20), `test_direction_symmetry.py` (12),
  `test_signal_conflict.py` (3)
* `models/direction_policy.json` + docs (`direction-intelligence.md`,
  `direction-matrix.json`, `direction-policy-validation.json`,
  `liquidation-intelligence.json`, `final-validation-phase2.json`)
* `scripts/stress_direction_modes.py` (recreated this session; see below)

## Fixes made during this re-validation

1. `dashboard/server.py` — **fresh-unpack crash fixed**: `build_static()`
   required the ~1.1 GB fly-connectome dataset (`data/graph.npz`,
   `annotations.feather`) which is never shipped; the server crashed at
   import time on every fresh unpack. It now degrades gracefully: the brain
   visualization serves empty placeholders (`meta.available == false`) and
   all trading/telemetry panels (including Direction Intelligence) work.
   Verified end-to-end: server boots without the dataset, `/state.json`
   serves direction fields, `/trades.json` recomputes the summary
   server-side from `stonkfly.metrics`, totals cross-check exactly.
2. `scripts/stress_direction_modes.py` — the stress suite referenced in the
   phase-2 log was missing from the phase-2 archive; recreated and extended
   (mode matrix on both engines, regime matrix incl. real bull/bear/cascade
   slices, signal-conflict scenario, portfolio-cap bounds, 3-day data-gap
   survival, rerun determinism). Result: **70/70 checks PASS**.

## Verification results on the merged tree

| Check | Result |
| --- | --- |
| Full pytest suite | **144 passed, 8 skipped** (141 phase-2 + 3 new user sizing tests) |
| Stress suite (`scripts/stress_direction_modes.py`) | **70/70 PASS** |
| FINAL HOLDOUT reproduction (window 2025-10-25..2026-09-01, warmup from 2025-08-16, locked config flip_exit + cooldown=3) | **EXACT match** for all 4 configurations (base / gated / base_fee_stress / gated_fee_stress), all 4 symbols, per-symbol AND pooled, including per-side trade counts, win counts, net P&L, signal counts and rejection counters |
| Dashboard end-to-end (synthetic run dir) | **11/11 PASS** |

Headline holdout numbers (unchanged from the recorded artifact, now
reproven on the merged tree): base pooled **40 trades, WR 47.5%,
PF 1.283, net +639.71** (LONG 22 trades net -699.31 / SHORT 18 trades net
+1339.02); gated pooled 23 trades, PF 0.799, net -299.23 — the policy's
one-sided rules failed out-of-sample, which is why it ships OFF by default
(`STONKFLY_DIRECTION_POLICY`).

## Reproduction driver

`docs/final-validation-phase2.json` is reproduced bit-for-bit by: slice 1m
archives to `[2025-08-16, 2026-09-01)` (70-day warmup), run
`TrendBacktester` with `flip_exit=True, reentry_cooldown_days=3`
(`taker_fee=0.00055` or `x1.5` for fee stress; optional direction policy
built from causally-computed daily conditions with funding=0 and BTC daily
aligned from the end), then summarize engine trades with
`entry_time >= 2025-10-25` (the holdout window). The user's sizing changes
do not touch this path — confirmed by the exact reproduction.
