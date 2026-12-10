# Whole-sequence S4D, three seeds (2026-12-08, MPS)

Official A–E protocol (as in `results/seeds3/`: one model per material, 90 / 10 split by
sequence with split seed 1, official test and scorer), with the non-autoregressive
whole-sequence S4D (`src/models/s4d_seq.py`, trained by `src/experiments/seq_eval.py`). One
forward pass over each 1,000-step segment, with B everywhere and H only in the warm-up. No
rollout, no feedback of predicted H, no H noise. Trained on random segments with the test's
own warm-ups (C: segments starting at an H zero crossing, 1-step warm-up). Loss: the
per-sequence official metric, squared. Selection: official metric on 500 validation segments.
30 runs, 11:25 → 15:34, 4.1 h of training in total. Launch script: `scripts/runs/seq3.sh`.
`summary.csv` and the plot include the `results/seeds3/` step models for comparison.

## Official sequence error (%, lower is better)

| model | params | seed 1 | seed 2 | seed 3 | **mean ± sd** | energy mean ± sd | rank / 37 |
|---|---|---|---|---|---|---|---|
| **Whole-sequence S4D medium** | 1,017 | 23.2 | 23.7 | 23.6 | **23.5 ± 0.3** | 5.1 ± 0.2 | **8** |
| Whole-sequence S4D small | 205 | 41.8 | 35.5 | 37.8 | **38.4 ± 3.2** | 10.1 ± 0.6 | 16 |
| S4D medium, step-by-step (5.5) | 1,001 | 49.0 | 46.8 | 56.6 | 50.8 ± 5.1 | 16.0 ± 0.8 | 21 |
| S4D small, step-by-step (5.5) | 205 | 48.8 | 53.2 | 55.2 | 52.4 ± 3.3 | 19.6 ± 6.6 | 23 |
| Dual-LSTM 771, step-by-step (5.5) | 771 | 69.4 | 57.7 | 64.8 | 64.0 ± 5.9 | 14.9 ± 2.5 | 26 |

Rank: among the 32 teams plus our five models, by seed-mean sequence error.

Per material, mean ± sd over seeds:

| model | A | B | C | D | E |
|---|---|---|---|---|---|
| Whole-seq. S4D medium | 32.0 ± 2.5 | 19.2 ± 1.8 | 17.6 ± 0.3 | 25.4 ± 1.7 | 23.2 ± 1.2 |
| Whole-seq. S4D small | 45.8 ± 1.0 | 29.1 ± 0.8 | 35.9 ± 19.7 | 41.3 ± 1.1 | 39.9 ± 5.6 |
| S4D medium, step | 99.0 ± 11.3 | 31.6 ± 16.5 | 47.2 ± 3.7 | 30.6 ± 1.5 | 45.7 ± 2.0 |
| S4D small, step | 91.6 ± 8.6 | 24.4 ± 2.5 | 57.3 ± 5.5 | 35.6 ± 2.5 | 53.3 ± 6.3 |

Energy error per material (seed mean): medium 2.5 / 4.9 / 7.3 / 8.5 / 2.4, small
5.9 / 6.2 / 12.5 / 21.2 / 4.6.

![error vs params](error_vs_params.png)

## Paired comparisons (same split; pairs = 5 materials × 3 seeds)

| comparison | seed-mean difference | better on | exact sign-flip p |
|---|---|---|---|
| Whole-seq. medium − step medium | −27.3 pts (−25.8, −23.2, −33.0) | 15 / 15 | 0.0001 |
| Whole-seq. small − step small | −14.0 pts (−6.9, −17.7, −17.5) | 8 / 15 | 0.030 |
| Whole-seq. medium − whole-seq. small | −14.9 pts (−18.7, −11.9, −14.2) | 15 / 15 | 0.0001 |
| Whole-seq. small − Dual-LSTM 771 | −25.6 pts (−27.6, −22.2, −27.0) | 12 / 15 | 0.0014 |
| energy: whole-seq. medium − step medium | −10.8 pts | 15 / 15 | 0.0001 |
| energy: whole-seq. small − step small | −9.5 pts | 12 / 15 | 0.0048 |

Same test as `results/seeds3/README.md` (exact two-sided paired permutation over all 2^15
sign flips). The pairs are not fully independent, so treat p as indicative.

## Reading

- **Removing the feedback path halves the error at ~1k parameters**: 50.8 → 23.5 % (−27.3
  pts, better on all 15 material–seed pairs). Energy error falls from 16.0 to 5.1 %. The
  seed spread drops from 5.1 to 0.3 pts.
- **Position:** 23.5 % ranks 8 / 37, between XJTU1 (22.5 %, 1.35 M params) and Sydney
  (24.6 %, 4,777). Among teams under 10k params, only Hefei (9.2 %, 6,564) and
  SiegenPaderborn (20.4 %, 325) are ahead. The model is not ahead of the small-model frontier:
  SiegenPaderborn reaches 20.4 % with 325 params.
- **Size now matters.** In the step-by-step setting the two S4D sizes were indistinguishable
  (−1.6 pts, p = 0.61). Here the 1,017-param model beats the 205-param one on every pair
  (−14.9 pts). This is the RQ1 trend the step models could not show.
- **Material A (98 training sequences) is no longer the outlier:** 99.0 → 32.0 % for the
  medium model, the largest single gain.
- **Small model on C is seed-unstable:** 58.5 / 22.6 / 26.5 %. In seed 1 the validation error
  stalled near 50 % and never made the drop to about 25 % that seeds 2 and 3 made around
  epoch 70 (`models/s4d_seq_s_s*_C/history.csv`). The medium model is stable on C
  (17.4–18.0 %).

## Error along the forecast (`results/drift/`, w100 block of A/B/D/E, p95, seed means)

| | step 1 | steps 1–10 | 1–100 | 401–500 | 801–900 | 801–900 / 1–100 |
|---|---|---|---|---|---|---|
| Whole-seq. S4D medium | 41.2 | 31.9 | 26.3 | 28.3 | 30.2 | 1.15 |
| Whole-seq. S4D small | 53.3 | 50.3 | 44.4 | 43.3 | 42.0 | 0.95 |
| S4D medium, step | 15.7 | 31.1 | 34.0 | 54.0 | 72.4 | 2.13 |
| S4D small, step | 17.8 | 31.8 | 37.7 | 55.2 | 61.2 | 1.62 |
| Hefei | 6.8 | 5.9 | 6.8 | 10.4 | 11.2 | 1.64 |
| SiegenPaderborn | 4.6 | 8.4 | 10.5 | 19.2 | 24.6 | 2.33 |

- **The compounding is gone.** Error is flat along the forecast (ratio 0.95–1.15, against
  1.6–2.1 for the step models and 1.15–3.7 for the teams).
- **The new weak point is the start of the forecast.** Step-1 error is 41 % against 16 %
  for the step model, because the S4D state has to carry the last known H across the
  boundary and is not fed it directly. The error then settles by about step 25. An ablation
  that feeds the held last-known H as an input is in `results/seq_hold/` (RESEARCH_LOG 5.9).

## Addendum 2026-12-09: third size (3,649 params) and the GRU-P baseline

Size l = d_model 16, 3 layers, state 16, **3,649 params**, exactly the recipe above, 3 seeds
(`scripts/runs/seq3_l.sh`, 19:51 → 23:30, about 14 min per material on MPS). The GRU-P rows are
the matched re-implementation of SiegenPaderborn's model in this harness (`results/gru_seq/`).
`summary.csv` and the plot now include them. The plot shows three of our families: the palette
validates for three series in a scatter, so the Dual-LSTM is left out of the figure but stays in
`summary.csv`.

| model | params | seeds 1 / 2 / 3 | **mean ± sd** | energy | rank / 40 |
|---|---|---|---|---|---|
| GRU-P (same recipe), large | 3,648 | 14.66 / 14.70 / 14.59 | 14.65 ± 0.06 | 3.36 ± 0.26 | 4 |
| **Whole-seq. S4D, large** | 3,649 | 15.74 / 16.62 / 16.57 | **16.31 ± 0.49** | 3.66 ± 0.10 | 5 |
| GRU-P (same recipe) | 1,056 | 18.90 / 18.19 / 18.67 | 18.58 ± 0.36 | 4.93 ± 1.21 | 7 |
| Whole-seq. S4D | 1,017 | 23.19 / 23.68 / 23.61 | 23.49 ± 0.27 | 5.13 ± 0.19 | 11 |
| Whole-seq. S4D | 205 | 41.84 / 35.54 / 37.78 | 38.39 ± 3.20 | 10.06 ± 0.58 | 19 |

Rank among the 32 teams plus our eight model rows. Among the teams alone, 16.31 % would place
4th, behind Hefei (9.17 %, 6,564 params), Fuzhou (12.42 %, 63,022) and Southeast1 (14.51 %,
22,197), and ahead of Eindhoven (17.71 %, 81,893), Tsinghua (19.93 %, 2.18 M) and SiegenPaderborn
(20.43 %, 325).

Per material, large S4D (mean ± sd): A 20.7 ± 1.0, B 12.7 ± 0.4, C 15.9 ± 0.6, D 16.8 ± 0.8,
E 15.5 ± 0.4.

Paired (exact sign-flip, material–seed pairs):

| comparison | difference | better on | p |
|---|---|---|---|
| S4D large − S4D 1,017 | −7.2 pts | 15 / 15 | 6e-5 |
| S4D 1,017 − S4D 205 | −14.9 pts | 15 / 15 | 6e-5 |
| GRU-P 1,056 − S4D 1,017 | −4.9 pts | 13 / 15 | 4e-4 |
| GRU-P large − S4D large | −1.7 pts | 11 / 15 | 0.006 |
| GRU-P large − GRU-P 1,056 | −3.9 pts | 15 / 15 | 6e-5 |

- **The size curve keeps going down:** 38.4 → 23.5 → 16.3 % for 205 → 1,017 → 3,649 params,
  every step better on every pair. No sign of saturation yet.
- **The GRU-P is better at both sizes, by less at the larger one:** −4.9 pts at ~1k (13 / 15
  pairs) and −1.7 pts at ~3.6k (11 / 15, p = 0.006). At ~3.6k the gap is mostly D (−5.1); on B and
  C the two are level (−0.1, +0.2). Both families improve with size on every pair.
