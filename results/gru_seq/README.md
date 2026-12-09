# Size-matched GRU-P baseline in the whole-sequence harness (2026-12-08, CPU) **[preliminary, 1 seed]**

The Performance-Track winner's model family (SiegenPaderborn's RHINO-MAG GRU-P,
LITERATURE_REVIEW §9 item 8), re-implemented in our harness (`src/models/gru_seq.py`) and trained
**exactly like the whole-sequence S4D of `results/seq_AtoE/`**. It uses the same driver
(`seq_eval --arch gru_seq`), the same random 1,000-step segments with the test's warm-ups (C:
zero-crossing segments), the same loss (official per-sequence metric, squared), the same budget
(200 epochs × 8,192 segments), the same selection (official metric on 500 validation segments)
and the same split. The two models differ only in the sequence model:

| | whole-sequence S4D (`s4d_seq_m`) | GRU-P (`gru_seq_m`) |
|---|---|---|
| params | 1,017 | 1,056 (hidden 16) |
| inputs | B, ΔB, Δ²B, H·mask, mask, T | B, ΔB, Δ²B, T (H never an input) |
| known H | an input channel, read through the causal SSM | injected into hidden unit 0 at every known step |
| output | MLP head on the last layer | hidden unit 0 directly, × max\|H_train\| |
| compute | FFT convolution, MPS | one GRUCell step at a time, CPU, 2 threads |

Launch scripts `scripts/runs/gru_seq.sh` (seed 1) and `scripts/runs/gru_seq_more.sh` (seeds 2–3,
size l). Seed 1 ran 19:11 → 22:02. **Seeds 2 and 3 are running.**

A first version that carried H in sd units saturated at |H| = 1 sd, because a GRU state is
bounded by 1. Its partial A/B results are kept in `results/gru_seq_zscore/` and are not a fair
baseline (RESEARCH_LOG 5.11). This README covers v2, with H carried as H / max|H_train|.

## Official sequence error (%), seed 1

| model | params | A | B | C | D | E | **mean** | energy | train min |
|---|---|---|---|---|---|---|---|---|---|
| **GRU-P (v2)** | 1,056 | 26.57 | 17.51 | 17.12 | 15.36 | 17.92 | **18.90** | 3.69 | 170 (CPU) |
| whole-seq. S4D, seed 1 | 1,017 | 31.59 | 18.95 | 18.01 | 23.59 | 23.80 | **23.19** | 4.98 | 44 (MPS) |
| whole-seq. S4D, 3-seed mean | 1,017 | 32.0 | 19.2 | 17.6 | 25.4 | 23.2 | 23.49 ± 0.27 | 5.13 | |
| SiegenPaderborn (their pipeline) | 325 | 23.3 | 17.3 | 27.0 | 16.2 | 18.4 | 20.43 | 3.41 | |

Minutes per material, GRU: A 29.8, B 31.9, C 33.3, D 36.7, E 38.6, with two other GRU runs and an
S4D run sharing the machine from 20:49.

Paired, GRU − S4D (seed 1 S4D, plus seeds 2–3 for the GRU's finished A): **−5.1 pts, better on
9 / 9 material–seed pairs** (A −7.8, B −2.3, C −0.9, D −8.2, E −5.9). The 3-seed S4D sd is 0.3 pts,
so a 4.3-pt gap on the seed-1 means is far outside S4D seed noise. GRU seed noise is not yet
measured.

## Along the forecast (w100 block, A/B/D/E, p95 %, seed 1)

| model | step 1 | steps 1–10 | 1–100 | 801–900 |
|---|---|---|---|---|
| GRU-P 1,056 | **12.6** | **15.5** | **15.6** | **21.5** |
| whole-seq. S4D 1,017 | 39.2 | 33.0 | 27.0 | 29.6 |

Offset diagnostic (as in RESEARCH_LOG 5.9: add 0.2 sd to the whole known prefix, median response
/ ε at k steps after the boundary, mean over A/B/D/E):

| model | step 1 | 10 | 100 | 500 | 900 |
|---|---|---|---|---|---|
| GRU-P 1,056 | **0.95** | 0.90 | 0.68 | 0.30 | 0.17 |
| whole-seq. S4D 1,017 | 0.49 | 0.60 | 0.44 | 0.15 | 0.08 |

## Reading (1 seed)

- **At ~1k parameters the GRU-P beats our whole-sequence S4D** on every material, by 4.3 pts on
  the A–E mean (18.9 vs 23.2 %), under the identical recipe. It is also below SiegenPaderborn's
  own submission (20.4 % with 325 params, a different pipeline), so our training recipe is not
  what limits the GRU.
- **Its advantage is the handover.** State injection makes the last known H the starting value
  of the output unit, so the first prediction carries 0.95 of a prefix offset (S4D: 0.49), and
  the first-step error is 12.6 vs 39.2 %. The GRU's advantage is still there at the end of the
  forecast (21.5 vs 29.6 %), so it is not only the boundary.
- **What this does to the paper's claims:** the large gain in 5.8 comes from training and
  inferring on whole sequences with no fed-back predictions. It is not specific to the S4D. At
  matched size, a recurrent model with state injection, trained the same way, is better. The
  S4D's advantages are compute (one FFT pass; 44 vs 170 training minutes for seed 1, though on
  different hardware) and that it scales: S4D-seq-l (3,649 params) is at 15.7 % on seed 1. The
  matched GRU at 3,648 params is running (`gru_seq_l`).
- An S4D with an injected or explicit anchor at the boundary (the GRU's mechanism) is the
  obvious next experiment [inferred, not run].
