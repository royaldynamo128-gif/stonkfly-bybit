# Trained Artifacts

## fly_brain/ — MaleCNS replay-trained checkpoints

- `fly_brain_replay_BTCUSDT_*.npz` — brain state after historical replay training
  (80 real decision frames, 67 trades reinforced via PAM11/PPL101 dopamine,
  3,449 of 7,835 plastic KC→MBON synapses modified).
- `fly_replay_report.json` — full replay statistics.

Honest labeling: profitable biological learning is NOT claimed (replay win rate
28.4%, consistent with the 1m no-edge finding). The checkpoint advances the
documented plasticity state; restore it into a run directory to continue from it.

## cortex_model.joblib / cortex_meta.json — DISABLED research artifact

Gradient-boosting entry-quality gate trained on 866k 1m candidates
(4 symbols, 2021–2024). **Validation AUC 0.515 (≈ random): the model did not
generalize and is NOT active** — the run loop only loads a cortex from the RUN
directory (`runs/<name>/cortex_model.joblib`), never from `models/`.
Kept for reproducibility of the research finding; see
docs/research-findings.md §1.3.

## training_report.json

Raw output of the final `python -m stonkfly.train_brain` run (threshold
calibration found no threshold meeting the trade floor — the honest result
that led to disabling the cortex).
