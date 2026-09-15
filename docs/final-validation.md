# Final Validation Report — Fly Brain Trading System Upgrade

**Validation date:** 2026-09-14
**Scope:** full-project audit, bug fixes, engine redesign, training and validation.

---

## 1. What was broken (complete list of findings and fixes)

### Critical hidden bugs (found and fixed)

| # | Bug | Impact | Fix |
|---|---|---|---|
| 1 | Fabricated fallback quotes (hardcoded 1.3550/1.3552) when WS+REST both down (`bybit_market.py`) | The bot traded on invented prices whenever the feed failed | Feed failure now raises `MarketDataUnavailable`; the tick is skipped. Regression-tested |
| 2 | Paper & fixture modes completely broken (missing `get_frame`/`execute_order`) | README quick-start looped on `AttributeError` forever; only Bybit-demo mode functioned | Both interfaces restored; `--fixture` now runs a true offline paper loop (verified end-to-end) |
| 3 | MFE/MAE always zero in trade reconciliation (extremes reset before use) | Learning drawdown penalty was blind; rewards miscalibrated | Extremes captured before position reconciliation |
| 4 | Double-counted trade completions (immediate estimate + later closed-pnl reconciliation) | Inflated/incorrect trade counts, PnL and dopamine stimuli | Single evaluation path from official `/v5/position/closed-pnl` records, deduped by persisted order-id + fill signature |
| 5 | Partial closes / exchange-side TP/SL never learned | Bot blind to a whole class of its own outcomes | All new closed-pnl records processed every tick |
| 6 | Cost-hurdle scale error (1-bar vol vs round-trip friction, 2.5× surplus) | Vetoed ~all entries in normal markets; traded only in extreme bursts; bot effectively inert or catastrophic | Hurdle now compares the planned take-profit distance to friction |
| 7 | Any-symbol runs silently disabled features/gates (hardcoded XRPUSDT) | Cost hurdle bypassed for non-XRP symbols | Symbol-generic feeds, WS subscriptions, features |
| 8 | Fabricated equity fallback (`or 10.0`) when wallet fetch failed | Positions sized off invented equity | Unverified equity blocks new entries |
| 9 | Dashboard parsed an obsolete event schema | Win rate / PF panels permanently zero/stale | Reads the unified metrics block; per-trade data from `learning_audit.jsonl` |
| 10 | Metrics computed 3+ different ways (engine, learning loop, dashboard, supervisor) | Contradictory numbers across surfaces | One authoritative layer (`stonkfly/metrics.py`) used everywhere |
| 11 | Optimizer deployed params validated on 0–60 trades, every 60 s | Parameter random walk / overfitting machine | ≥1500 candles, ≥30 trades per slice, ≤3 deployments/day, 1 h cycle floor |
| 12 | Order acceptance reported as "FILLED" without checking | Could record unfilled orders as trades | `/v5/order/realtime` fill verification with terminal-state polling |
| 13 | Fixed 4-decimal price formatting regardless of tick size | Order/TP/SL rejections on other instruments | Tick-size-aware rounding on all price/qty wire fields |
| 14 | `lfilter`-class float artifacts in qty strings (e.g. `10.100000000001`) | Exchange rejections | String-formatted after step rounding (tested) |
| 15 | Hardcoded "IST" timestamp labels in any timezone | Misleading audit trails | `%Z` local timezone labels |
| 16 | Upstream test suite broken by the fork (15 failures) | Silent regressions invisible | All 111 tests pass (3 optional-SDK skips) |
| 17 | Unbounded `events.jsonl` growth | Disk exhaustion on long runs | 64 MB rotation |
| 18 | Authenticated GETs signed an unencoded query string | Signature failures on cursor params | `urlencode` before HMAC |

### Half-baked logic (completed or removed)

- Depth-1 orderbook "imbalance" (noise) → depth-50 aggregated imbalance + depth.
- `executed: True` on order acceptance → real fill-state verification.
- Position "alignment" check compared exchange to exchange → engine-vs-exchange.
- Trend/`trend_5m` features were partial-bucket ambiguous → fixed-horizon momenta,
  exactly reproducible in trainer and live (parity-tested).
- The momentum/RSI proposal engine (negative expectancy, Finding 1) → replaced by the
  validated daily Donchian trend engine; fly-brain proposals preserved but trend-gated.

## 2. System redesign summary

- **Strategy core:** daily Donchian-20d breakout, 3×ATR(14d) stop, 14-day time exit,
  opposite-breakout flip exit, 3-day re-entry cooldown (selected on train+validation).
- **Risk:** 1.5% equity risk per trade at the stop distance; ≤5× effective leverage;
  daily realized-loss kill switch (6%); loss-streak cooldowns; portfolio margin cap.
- **Fly brain:** unchanged MaleCNS simulation; replay-training path added; proposals
  trend-gated (veto-only) per the project's AGENTS.md constraints.
- **Cortex (ML gate):** trained, evaluated, honestly rejected (validation AUC 0.515),
  disabled by default.
- **Metrics:** single source of truth (`stonkfly/metrics.py`) — win rate, PF, gross/
  net, expectancy, avg win/loss, ROI, tick-level max drawdown, exit-reason and regime
  breakdowns; used by CLI, supervisor, dashboard, auditor, backtests.

## 3. Before vs after (identical data, identical costs)

**FINAL HOLDOUT window (2025-10-25 .. 2026-09-01) — never used for any decision:**

| System | Trades | Win rate | PF | Net PnL ($40k) | ROI | Worst symbol DD |
|---|---|---|---|---|---|---|
| v1 engine (old system) | 368 | 50.8% | 0.50 | −$11,592 | −29.0% | 51.0% |
| v2 1m engine (geometry fix only) | 361 | 46.3% | 0.54 | −$10,866 | −27.2% | 39.7% |
| **v2 trend engine (final)** | **40** | **42.5%** | **0.98** | **−$47** | **−0.12%** | **6.6%** |

**TRAIN window (2021-01 .. 2024-12), trending regime:**

| System | Trades | Win rate | PF | ROI | Max DD |
|---|---|---|---|---|---|
| **v2 trend engine** | 214 | 42.5% | 1.79 | +37.9% | 15.8% |

**Validation window (2024-12 .. 2025-10), choppy regime:** PF 0.95, ROI −0.3%, DD 4.3%.

### Honest interpretation

- **Profit Factor:** 0.50 → **0.98** on unseen data (losses eliminated); **1.79** in
  the trending regime the strategy targets. We do not claim PF > 1 held on the final
  holdout — it did not (alts were choppy); BTC alone returned +8.0% (PF 6.26) there.
- **Win rate:** nominally lower (42.5% vs 50.8%) because the geometry changed from
  tight-target scalping to wide-stop trend riding; expectancy per trade improved from
  −$31.50 to −$1.17 (holdout) and +$71 (train). Win rate alone is not the objective.
- **Risk-adjusted profitability is the robust improvement:** maximum drawdown cut from
  51% to 6.6% on identical data; capital preserved in adverse regimes while retaining
  strong upside in trending regimes.

## 4. Fly brain improvements

- Historical replay training: 80 real frames, 67 trades reinforced, 3,449/7,835 plastic
  synapses modified (`models/fly_brain/`, `fly_replay_report.json`).
- Brain proposals in live trading are now trend-aligned and cost-gated; the adaptive
  information gate and dual-slot checkpointing are unchanged (verified by tests).
- Compute constraint documented honestly: ~3–6 s per decision; years-scale
  full-brain training infeasible here.

## 5. Historical data expansion

- 272 monthly Binance USDT-M archives, 4 symbols × 2021-01..2026-08, 12.0M 1m bars,
  checksummed at source, deduplicated, gap-reported (`data/history/index.json`).
- Downloader: `python -m stonkfly.historical_data` (re-runnable, resumable).
- Strict train/validation/holdout boundaries enforced in code
  (`stonkfly/historical_data.make_temporal_split`), with day-rounded cuts and warmup
  buffers.

## 6. Backtest methodology

- Event-driven, deterministic; decisions on completed-candle closes; next-open fills;
  adverse slippage; stop-first intrabar ordering; gap fills at the worse open; taker
  fees both legs; funding 0.01%/8h for multi-day holds; risk-fraction sizing; 1.5×
  fee stress testing. Verified by `tests/test_backtest.py` (determinism + stress).

## 7. Validation performed (exact list)

1. `pytest tests/` — **111 passed, 3 skipped** (v2 baseline; v2.1 ships 145 passed, 4 skipped — see docs/direction-intelligence.md) (optional Coinbase SDK), including new
   suites: unified metrics, no-lookahead/parity, backtest determinism, failure modes.
2. Feature leakage: truncation-invariance test (byte-identical features).
3. Train/serve parity: live vs trainer features ≤ 2e-7 relative.
4. Deterministic replay: identical outputs across repeated backtests.
5. Fixture-mode end-to-end run (offline paper loop, 4 ticks, brain observing,
   plasticity advancing).
6. Bybit demo connectivity: preflight verified against api-demo.bybit.com
   (instrument info, server time, leverage limits) in this session.
7. Fly-brain replay training run to completion with checkpoint + report.
8. Final holdout evaluated exactly once; raw results archived in
   `docs/final-validation.json`.

## 8. Remaining limitations (stated plainly)

1. The trend engine is regime-dependent: it earns in trending markets and is designed
   to bleed slowly (≤ ~1.5%/trade risk) in chop. The validation and holdout windows
   were chop-heavy for alts; expect flat periods.
2. ~40–60 trades per 10-month window per 4-symbol portfolio: statistically wide
   confidence bands. Treat PF estimates accordingly.
3. Backtests use Binance public data while execution targets Bybit demo — venues
   differ in microstructure; demo fills may deviate.
4. The MaleCNS decoder and dopamine reinforcement remain engineered, unvalidated
   biology (upstream caveat stands); no profitable biological learning is claimed.
5. The Cortex ML gate did not generalize and ships disabled; its pipeline remains for
   future research with richer features (orderbook, funding, cross-asset flows).
6. Live Bybit-demo execution of the trend profile (daily klines, multi-day holds)
   is implemented and unit-tested but has not yet run for weeks in demo; run it
   before considering live.
