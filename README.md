# Stonkfly Fly Brain Trading — Upgraded (v2.2, LONG/SHORT direction intelligence)

A fruit-fly-brain crypto trading system: the complete **MaleCNS v1.0 connectome
(166,700 neurons, 25.6M synapses)** watches a live market chart and proposes
buy/sell/hold, wrapped in a professionally risk-managed execution engine for
**Bybit Demo Trading**.

> **Honest summary of the v2 upgrade** (details: [docs/research-findings.md](docs/research-findings.md),
> [docs/final-validation.md](docs/final-validation.md)):
> The original 100× scalping engine had negative expectancy after fees on 4 symbols ×
> 5.7 years of data and could lose 51% of capital in ten months (measured on the
> untouched final holdout). The upgraded system's core is a validated daily
> **Donchian-20d trend engine** with strict risk caps: on the same holdout it lost
> **nothing meaningful** (−0.1%, max drawdown 6.6%) and in trending regimes
> (2021–2024) it returned **+38% with PF 1.79**. The fly brain remains the live
> proposal source (now trend-gated), gained a historical replay-training path, and
> every metric now comes from one authoritative layer. Paper trading by default.
> Not financial advice.

> **v2.2 — user fork merged + re-validated** (details:
> [docs/phase2-revalidation.md](docs/phase2-revalidation.md)):
> The complete v2.1 direction-intelligence change-set is integrated with the
> user's dynamic capital sizing controls (`--profile`, `--sizing-mode`,
> `--allocation-pct`, `--risk-pct` / `STONKFLY_*` env equivalents) — both
> feature sets fully preserved (144 tests pass). The dashboard no longer
> crashes on a fresh unpack without the connectome dataset (brain view
> degrades gracefully, trading panels unaffected). The recorded phase-2
> holdout was **reproduced exactly** on the merged tree (all four
> configurations, all symbols, pooled), the stress suite passes 70/70, and
> the dashboard direction panels verify end-to-end.

> **v2.1 — LONG/SHORT direction intelligence** (details:
> [docs/direction-intelligence.md](docs/direction-intelligence.md)):
> The reported "almost exclusively SHORT trades" behaviour was diagnosed as the
> bear-market signal distribution of 2025-10..2026-08, not a code bug — the LONG
> pipeline is verified end-to-end by reflection-symmetry tests on both engines.
> LONG and SHORT are now measured independently per market condition
> (trend/BTC regime, momentum, funding, volatility/volume terciles, cascade
> proxy, range position), with per-side signal-routing and rejection counters
> on the engine and the dashboard. A statistically-guard-railed direction
> policy (train discovery → validation confirmation) improved the validation
> window +46% but failed the untouched holdout under regime shift (PF 1.28 →
> 0.80), so the live gate ships **off by default**
> (`STONKFLY_DIRECTION_POLICY=on` to enable) — the honest reading of the
> evidence. Holdout, base engine: **PF 1.28, WR 47.5%, +1.6% ROI, max DD 6.2%**.

---

## Quick start

```sh
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e '.[test]'

# 1. One-time: download + verify the ~1.1 GB connectome (needs ~5 GB disk)
python -m stonkfly prepare

# 2a. Offline demo (no network, no keys): synthetic market + paper account
python -m stonkfly run --fixture --fast --steps 10 --out runs/fixture

# 2b. Bybit Demo Trading (api-demo.bybit.com): set keys in .env first
#     (BYBIT_DEMO_API_KEY / BYBIT_DEMO_API_SECRET, see .env.example)
python -m stonkfly run                  # writes runs/bybit_demo/, Ctrl-C to stop

# 3. Tests (149 passed from a fresh unpack, 8 guarded skips;
#    153 passed once history data/ is downloaded)
python -m pytest tests/ -q
```

## What runs in production mode

```
Bybit demo WS/REST ──► 1m candles ──► features (ATR/RSI/ADX/momentum/regime)
                                        │
      Daily klines ──► Donchian-20d trend state (stonkfly/trend.py)
                                        │
        Fly brain (MaleCNS) proposals ──┤  trend-gated (veto-only)
                                        ▼
             Cost hurdle ──► Risk engine (profile="trend"):
             1.5% risk/trade, 3×ATR(14d) stop, ≤5× leverage,
             14d max hold, daily loss kill switch, loss-streak cooldowns
                                        │
                        Bybit Demo market orders (fill-verified,
                        tick/step-rounded, SL attached post-fill)
                                        │
       /v5/position/closed-pnl ──► exact-once trade accounting ──►
       unified metrics (stonkfly/metrics.py) ──► learning loop:
       PnL → PAM11/PPL101 dopamine → KC→MBON plasticity → checkpoint
```

## Architecture (what changed in v2)

| Component | File | Role |
|---|---|---|
| **Trend engine** | `stonkfly/trend.py` | Daily Donchian-20d state — the validated strategy core (single shared implementation for live, backtest, trainer) |
| **Risk engine** | `stonkfly/risk_engine_100x.py` | ATR-adaptive geometry, trend/scalp profiles, risk-fraction sizing, kill switches |
| **Cost engine** | `stonkfly/cost_engine.py` | Friction hurdle on the planned target distance (scale-corrected) |
| **Metrics** | `stonkfly/metrics.py` | THE single authoritative metric layer (win rate, PF, expectancy, DD, …) |
| **Market feeds** | `stonkfly/bybit_market.py`, `bybit_ws.py` | Symbol-generic, depth-50 book, never fabricates prices |
| **Historical data** | `stonkfly/historical_data.py` | Binance public archives; dedupe/gap checks; strict temporal splits |
| **Backtesting** | `stonkfly/backtest.py`, `trend_backtest.py` | Deterministic, next-open fills, fees+slippage+funding |
| **Trainers** | `stonkfly/train_brain.py`, `scripts/train_fly_replay.py` | Cortex ML pipeline (honestly disabled: no OOS edge) + fly-brain replay training |
| **Fly brain** | `stonkfly/neural/` | Unchanged MaleCNS simulation + plasticity (see `docs/model.md`) |
| **Run loop** | `stonkfly/cli.py` | Exact-once closed-pnl accounting, paper/fixture/bybit modes |
| **Supervision** | `supervisor.py`, `pipeline_monitor.py`, `forensic_auditor.py` | Health, 12-stage tracing, exchange-vs-local reconciliation |

## Research & training workflow

```sh
# Download history (resumable; ~580 MB parquet for 4 symbols × 5.7 years)
python -m stonkfly.historical_data --symbols BTCUSDT ETHUSDT SOLUSDT XRPUSDT \
    --start 2021-01 --end 2026-08 --dir data/history

# Fly-brain replay training on real history (dopamine reinforcement)
python scripts/train_fly_replay.py --symbol BTCUSDT --months 2023-06,2024-12 \
    --max-decisions 80 --stride-bars 150

# Cortex ML training pipeline (train/val/holdout; currently yields no OOS edge —
# see docs/research-findings.md Finding 2 before relying on it)
python -m stonkfly.train_brain --history-dir data/history --out models --stride 2
```

## Dashboard

```sh
python dashboard/server.py runs/bybit_demo    # http://127.0.0.1:8765
```

Read-only, serves the unified metrics, brain activity replay, trade history and
ledger state. See `docs/operations.md` for the systemd units and watchdog.

## Safety model

- Demo-only by default: the Bybit client **hard-refuses** any non-demo domain.
- Live Coinbase path requires `STONKFLY_LIVE=I_ACCEPT_REAL_TRADES` **and** `--live`
  (upstream guard, unchanged).
- Never commit `.env`, keys, or run directories (already gitignored).
- API secrets stay outside the project archive.

## Disclaimer

This is a research experiment, not investment advice. Crypto trading can lose
all allocated capital. The MaleCNS decoding rule and dopamine reinforcement are
engineered interfaces, not validated biology; upstream authors state profitable
learning has not been demonstrated — this upgrade does not change that claim for
the biological layer. The engine-level results above are honest backtests on
public data with costs included; future performance is not guaranteed.
