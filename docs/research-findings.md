# Research Findings — Fly Brain Trading System Upgrade

**Date:** 2026-09-14 · **Data:** Binance USDT-M perpetual futures, official public archives
(data.binance.vision), 1m klines, BTCUSDT / ETHUSDT / SOLUSDT / XRPUSDT, 2021-01 .. 2026-08
(12.0M bars). Strict chronological split: **TRAIN** 2021-01..2024-12 (~70%) ·
**VALIDATION** 2024-12..2025-10 (~15%) · **FINAL HOLDOUT** 2025-10..2026-09 (~15%, touched
exactly once at the very end, after every configuration decision was locked).

All results include taker fees (0.055%/side), adverse slippage, and (for multi-day holds)
funding at 0.01%/8h. Entries fill at the NEXT bar's open after the signal bar closes — no
look-ahead (machine-verified by `tests/test_no_lookahead.py`).

---

## 1. What we tested and what the data said

### 1.1 The old system's core defect (the reason it lost money)

The v1 cost hurdle compared **one-bar 1m volatility** (typ. 0.03–0.15%) against the
**round-trip friction** (~0.14%) with a 2.5× surplus requirement — i.e. it demanded a
0.35% expected move *per 1-minute bar*. That is 3–10× typical volatility, so the gate
vetoed essentially every entry in normal markets and admitted entries only in extreme
volatility bursts — precisely the worst microstructure to buy. Combined with 85%-of-balance
sizing at 100× leverage, the system was effectively inert in calm regimes and
catastrophic in wild ones.

### 1.2 Systematic archetype sweep (TRAIN segment only, 4 symbols, 2021–2024)

Entry at next 1m bar open, ATR-adaptive stops, fees + slippage included:

| Archetype | n | Win rate | PF |
|---|---|---|---|
| Momentum trend entries (5-bar) | 385,900 | ~30% | 0.75 |
| Trend pullback (6h trend + 1m dip) | 654,176 | ~30% | 0.78 |
| RSI mean reversion in ranges | (subset) | ~31% | 0.84 |
| Bollinger z-score reversion | 433,164 | ~31% | 0.84 |
| Close-confirmed 20-bar breakouts | 154,292 | ~29% | 0.70 |
| Stop-entry breakouts at the level | 100,731 | ~25% | 0.68 |
| Fade-the-climax (volume spike) | 112,302 | ~31% | 0.85 |

**Finding 1:** at the 1m–4h horizon with 2:1 reward:risk geometry, every standard
directional archetype had NEGATIVE expectancy after costs on 2021–2024 data.
(Win rates ≈ 28–32% vs the ~46% breakeven at 2:1 + fees.)

### 1.3 ML entry-quality gate (the "Cortex")

A gradient-boosting classifier was trained on **866,358** candidate entries
(4 symbols, 2021–2024, labels = engine-geometry outcomes, features = the exact live
feature set with verified zero leakage):

- Train AUC **0.577** → Validation AUC **0.515** (≈ random).
- Threshold sweep on validation produced **zero trades above the quality floor**.

**Finding 2:** the 1m feature set (RSI/ADX/EMA/ATR/volume/momentum/regime one-hots)
does not predict which 1m entries will win out-of-sample. The Cortex is therefore
**disabled by default** and its training pipeline is retained for future research.
We do not ship a model that adds no validated value.

### 1.4 Multi-day trend following

Daily-close decisions, Donchian-20d breakout entries, 3×ATR(14d) stops, 14-day max
hold, 1.5%-of-equity risk sizing, intrabar stop execution on 1m data:

| Window | n | Win rate | PF | ROI | Max DD |
|---|---|---|---|---|---|
| TRAIN 2021–2024 (4 symbols pooled) | 214 | 42.5% | **1.79** | +37.9% | 15.8% |
| VALIDATION 2024-12..2025-10 | 41 | 39.0% | 0.95 | −0.3% | 4.3% |
| **FINAL HOLDOUT 2025-10..2026-09** | **40** | **42.5%** | **0.98** | **−0.12%** | **6.6%** |

Per-symbol holdout: BTC +8.0% (PF 6.26), ETH −1.2%, SOL −1.5%, XRP −5.7%.
At 1.5× fee stress the holdout PF is unchanged (0.98) — the strategy is not fee-fragile.

**Finding 3:** multi-day trend following is the only tested strategy family with
positive expectancy in-sample that also *survives* out-of-sample without catastrophe.
It does not produce positive returns in every regime (the validation and holdout windows
were choppy for alts), but its risk control holds: worst per-symbol drawdown 6.6% vs
the old engine's 51% on identical data.

### 1.5 Honest bottom line

- The old system, run on the holdout: **−29.0% ROI, 51% max drawdown, PF 0.50**.
- The upgraded system, identical holdout: **−0.12% ROI, 6.6% max drawdown, PF 0.98**,
  and +37.9% ROI / PF 1.79 on the 2021–2024 trending regime it was designed for.
- We report PF ≈ 1.0 (breakeven) on the final unseen window — **not** a fabricated
  PF > 1. The improvement that IS robust: expectancy went from severely negative to
  ~zero in adverse regimes, strongly positive in trending regimes, with an ~87%
  reduction in drawdown. Nobody can honestly promise more from this data.

---

## 2. Methodology notes (what prevents self-deception)

1. **Temporal integrity:** every feature at bar t is byte-identical with or without
   future bars (`test_no_lookahead`). Labels use only bars after the entry bar.
2. **Train/serve parity:** the trainer's vectorized features match the live
   incremental preprocessor to ≤ 2×10⁻⁷ relative (same test).
3. **Execution realism:** next-open fills with adverse slippage; stop-first intrabar
   ordering (conservative); gaps fill at the worse open; fees both legs; funding on
   multi-day holds.
4. **Selection discipline:** signal family and geometry were chosen on TRAIN, the
   flip/cooldown variants on VALIDATION, and the holdout was evaluated exactly once
   (`docs/final-validation.json`). A research-prototype bug that double-counted
   overlapping trend rides (inflating a validation PF to ~2.9) was found and fixed
   before the holdout was touched — the corrected non-overlapping backtester is the
   only result reported here.
5. **Determinism:** identical inputs and config reproduce identical results
   (`test_backtest`).

## 3. The fly brain (MaleCNS) in the upgraded system

- The connectome simulation (166,700 neurons / 25.58M synapses) remains the live
  proposal engine and now also runs a **historical replay training** path
  (`scripts/train_fly_replay.py`): 80 real historical decision frames were replayed
  with profit/loss delivered as PAM11/PPL101 dopamine stimulation; 3,449 of 7,835
  plastic KC→MBON synapses changed. Replay trade win rate: 28.4% — consistent with
  Finding 1; **profitable biological learning is not claimed** (upstream authors'
  caveat stands).
- In the live loop, fly-brain proposals are **trend-gated** (veto-only): the fly may
  propose, the daily Donchian state may veto counter-trend proposals, and fresh daily
  breakouts are proposed by the trend engine itself. The engine never invents
  replacement trades (AGENTS.md constraint preserved).
- Compute reality: one brain decision costs ~3–6 s of CPU. Full-brain training over
  years of 1m data is infeasible on this hardware; the Cortex (ML) was the scalable
  alternative attempted and honestly rejected (Finding 2).
