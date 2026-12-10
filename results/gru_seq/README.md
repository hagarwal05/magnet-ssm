# Size-matched GRU-P baseline in the whole-sequence harness (2026-12-08/10, CPU), 3 seeds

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
size l). All runs finished 2026-12-10 02:57; see the 3-seed section at the end.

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

## Reading (1 seed; superseded where noted by the 3-seed section below)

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
  matched GRU at 3,648 params is running (`gru_seq_l`). *Done since: 14.65 % vs 16.31 %, below.*
- An S4D with an injected or explicit anchor at the boundary (the GRU's mechanism) is the
  obvious next experiment [inferred, not run]. *Run since, no effect: `results/seq_anchor/`.*

## 3-seed results at both sizes (2026-12-10)

GRU-P m (hidden 16, 1,056 params) seeds 2–3 ran 20:49 → 00:09; GRU-P l (hidden 32, 3,648 params)
seed 1 ran 22:02 → 01:46 and seeds 2–3 ran 23:40 → 02:57, all on CPU with 2 threads, sharing the
machine (`scripts/runs/gru_seq_more.sh`). Large GRU, minutes per material: A 42, B 50, C 39,
D 38, E 36.

| model | params | seeds 1 / 2 / 3 | **mean ± sd** | energy | A | B | C | D | E |
|---|---|---|---|---|---|---|---|---|---|
| GRU-P l | 3,648 | 14.66 / 14.70 / 14.59 | **14.65 ± 0.06** | 3.36 ± 0.26 | 18.6 | 12.5 | 16.0 | 11.8 | 14.3 |
| S4D-seq l | 3,649 | 15.74 / 16.62 / 16.57 | 16.31 ± 0.49 | 3.66 ± 0.10 | 20.7 | 12.7 | 15.9 | 16.8 | 15.5 |
| GRU-P m | 1,056 | 18.90 / 18.19 / 18.67 | **18.58 ± 0.36** | 4.93 ± 1.21 | 24.2 | 16.9 | 17.9 | 15.9 | 18.0 |
| S4D-seq m | 1,017 | 23.19 / 23.68 / 23.61 | 23.49 ± 0.27 | 5.13 ± 0.19 | 32.0 | 19.2 | 17.6 | 25.4 | 23.2 |

Paired over 15 material–seed pairs (exact sign-flip): GRU-P − S4D-seq at ~1k **−4.9 pts, 13 / 15,
p = 4e-4**; at ~3.6k **−1.7 pts, 11 / 15, p = 0.006** (A −2.1, B −0.1, C +0.2, D −5.1, E −1.2).
GRU-P l − GRU-P m −3.9 pts, 15 / 15.

- **The GRU-P is better than the S4D at both sizes**, and the gap shrinks from 4.9 to 1.7 pts as
  both grow. At ~3.6k it comes mostly from Material D; on B and C the two are level.
- The GRU-P large (14.65 %) would place 4th among the 32 teams, just behind Southeast1 (14.51 %,
  22,197 params). The S4D large (16.31 %) would also place 4th.
- The large GRU is the most seed-stable model we trained (sd 0.06 pts).
