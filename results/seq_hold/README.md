# Ablation: held last-known-H input (2026-12-08, MPS, seed 1)

Same as `results/seq_AtoE/` (RESEARCH_LOG 5.8), with one change: after the warm-up the H input
channel holds the last known value instead of 0 (`--h-input hold`, `src/models/s4d_seq.py`).
Same parameter count, same data, recipe, selection and seed. A, B, D, E only: for C (1-step
warm-up, H(1) = 0) both inputs are all-zero, so the model function is identical. Launch script:
`scripts/runs/seq_hold.sh`. Runs 15:47 → 17:24; medium B and D took ~25 min instead of ~10
because the RQ2 run shared the GPU.

**Motivation:** the whole-sequence S4D's weak point is the handover from the known H to the
prediction (step-1 error 41 % vs 16 % for the step model, `results/drift/`). The hypothesis was
that the SSM state carries the last known H across the boundary poorly, so feeding it directly
would help.

## Official sequence error (%), seed 1

| model | A | B | D | E | mean | Δ vs masked | energy mean |
|---|---|---|---|---|---|---|---|
| S4D-seq-205, masked (5.8) | 45.05 | 29.16 | 42.32 | 34.18 | 37.68 | | 10.70 |
| S4D-seq-205, **hold** | 46.78 | 29.52 | 44.99 | 39.53 | 40.20 | **+2.53** | 8.86 |
| S4D-seq-1,017, masked (5.8) | 31.59 | 18.95 | 23.59 | 23.80 | 24.48 | | 4.17 |
| S4D-seq-1,017, **hold** | 34.47 | 22.65 | 26.67 | 25.62 | 27.35 | **+2.87** | 5.50 |

Hold is worse on all 8 material–size pairs (exact two-sided sign test p = 0.008). For the
1,017-param model the +2.9 pts is about 10× the 3-seed sd of 5.8 (0.3). For the 205-param model
(sd 3.2) it is within seed noise.

## Along the forecast (w100 block, A/B/D/E, p95 %, seed 1)

| model | step 1 | steps 1–10 | 51–100 | 801–900 |
|---|---|---|---|---|
| S4D-seq-205, masked | 56.1 | 49.2 | 45.0 | 42.1 |
| S4D-seq-205, hold | 58.8 | 55.6 | 49.5 | 46.6 |
| S4D-seq-1,017, masked | 39.2 | 33.0 | 25.6 | 29.6 |
| S4D-seq-1,017, hold | 42.3 | 34.9 | 29.4 | 36.0 |

Hold does not fix the handover (step 1 is worse), and it hurts most late in the forecast.

## Why: how much of a warm-up offset reaches the prediction

Diagnostic on the saved checkpoints. Add ε = 0.2 sd to the whole known H prefix (w100, 200
segments per material) and measure the median change in the prediction k steps after the
boundary, divided by ε. 1 means the offset is fully carried, 0 means it is ignored.

| model | step 1 | 10 | 100 | 500 | 900 |
|---|---|---|---|---|---|
| S4D-seq-205, masked | 0.33 | 0.37 | 0.18 | 0.05 | 0.01 |
| S4D-seq-205, hold | 0.14 | 0.17 | 0.17 | 0.13 | 0.14 |
| S4D-seq-1,017, masked | 0.49 | 0.60 | 0.44 | 0.15 | 0.08 |
| S4D-seq-1,017, hold | 0.33 | 0.41 | 0.36 | 0.19 | 0.15 |

- **Both models under-use the known H at the boundary.** H is continuous, so the prediction at
  step 1 should move almost one-for-one with the last known value. The masked models carry
  only 0.33–0.49 of it. This is the measured form of the handover weakness.
- **Holding the value makes this worse at the boundary and worse at the end.** The hold models
  carry less of the offset at step 1 (0.14–0.33) and keep a constant fraction to step 900
  (0.14–0.15). The masked models let it decay (0.01–0.08), as a physical memory of the initial
  state should. A held input is a stale value that never expires, and the model learns to
  down-weight it everywhere.
- Contrast with the step models (RESEARCH_LOG 5.7): there, the fed-back H carried 0.93 of an
  offset and errors compounded. The whole-sequence model sits at the other extreme, using too
  little of the anchor. The right input is the anchor at the boundary, with a decay the model
  controls [inferred]. Offset calibration of the prediction to the last known H (Southeast1), or
  a loss term on the first steps, are the direct fixes (LITERATURE_REVIEW §9 item 6).

Decision: keep `h_input = "masked"` (RESEARCH_LOG §6).
