# RQ2: transfer to unseen materials, whole-sequence S4D (2026-12-08, MPS), 3 seeds

The challenge's own setting: ten known ferrites for training, five new materials (A–E) for
testing. One whole-sequence S4D-1,017 (`src/models/s4d_seq.py`) is trained on the ten known
materials pooled, then scored on the official A–E test with the leaderboard scorer under four
conditions. Driver `src/experiments/rq2_seq.py`, launch `scripts/runs/rq2_seq.sh`.

Seeds 1, 2, 3 vary the pooled model's init and batch order, the fine-tuning batches, and which
10 target sequences are drawn. The data split is fixed (split seed 1). The run took 16:06 → 19:29
on the GPU, partly shared with other jobs. Pooled-model validation by seed: 53.6 / 54.8 / 53.2 %
(best epochs 240 / 250 / 270).

## Setup

- **Pooled model:** 3C90, 3C94, 3E6, 3F4, 77, 78, N27, N30, N49, N87. Training split of each (90 %
  by sequence, split seed 1), at most 300 sequences per frequency bucket: 20,037 sequences in
  all. 25 % of each batch is Material C-style segments (start at an H zero crossing, 1-step
  warm-up with H(1) = 0), so one model covers every target's test condition; the rest use
  warm-ups 100 / 500 / 900. One shared normalization from the pooled data. 300 epochs; selection
  by the official metric on 700 validation segments from the sources' held-out sequences (60
  standard + 10 C-style per material). 45 min for seed 1 with the GPU shared, 15–18 min for
  seeds 2–3.
- **Conditions per target** (target splits and validation sets are exactly those of 5.8):

| condition | starts from | target data | epochs | selection |
|---|---|---|---|---|
| `zero_shot` | pooled | none (only the test segment's own warm-up) | 0 | — |
| `scratch_10` | random init | 10 training sequences, spread over frequency buckets | 50 | none: final weights |
| `finetune_10` | pooled | the same 10 sequences | 50 (lr 1e-3) | none: final weights |
| `finetune_all` | pooled | the whole target training split | 100 (lr 1e-3) | target validation, as 5.8 |
| in-domain (5.8) | random init | the whole target training split | 200 (lr 3e-3) | target validation |

With 10 sequences there is no validation set to select on, so both 10-sequence conditions get
the same fixed budget and keep their final weights. Pooled normalization is kept when
fine-tuning; `scratch_10` fits its own on its 10 sequences.

## Official sequence error (%), mean ± sd over 3 seeds

| condition | A | B | C | D | E | **mean** | would rank / 33 |
|---|---|---|---|---|---|---|---|
| zero-shot | 102.8 ± 22.6 | 35.8 ± 2.1 | 66.2 ± 3.6 | 61.8 ± 2.7 | 49.5 ± 4.0 | **63.2 ± 5.3** | 22 |
| scratch, 10 sequences | 64.0 ± 4.8 | 33.6 ± 4.6 | 57.8 ± 1.4 | 50.7 ± 9.0 | 48.1 ± 8.2 | **50.8 ± 3.9** | 19 |
| fine-tune, 10 sequences | 42.4 ± 2.7 | 19.6 ± 0.6 | 31.8 ± 7.2 | 34.1 ± 4.1 | 32.5 ± 5.1 | **32.1 ± 1.4** | 11 |
| fine-tune, all target data | 32.7 ± 0.8 | 17.9 ± 0.5 | 18.6 ± 0.9 | 27.7 ± 0.5 | 24.4 ± 0.8 | **24.3 ± 0.6** | 8 |
| in-domain (5.8) | 32.0 ± 2.5 | 19.2 ± 1.8 | 17.6 ± 0.3 | 25.4 ± 1.7 | 23.2 ± 1.2 | **23.5 ± 0.3** | 8 |

Per-seed means: zero-shot 62.9 / 68.7 / 58.1; scratch-10 49.3 / 47.9 / 55.3; fine-tune-10
33.6 / 31.8 / 30.8; fine-tune-all 24.7 / 23.6 / 24.4; in-domain 23.2 / 23.7 / 23.6. Zero-shot on
A is seed-unstable: 92.4 / 128.7 / 87.4 %.

Energy error (%, mean ± sd over seeds of the A–E mean): zero-shot 24.1 ± 4.5, scratch-10
16.4 ± 3.1, fine-tune-10 10.0 ± 1.4, fine-tune-all 6.8 ± 0.7, in-domain 5.1 ± 0.2. "Would rank"
places the seed-mean among the 32 teams' A–E means, for scale only.

## Paired comparisons (15 material–seed pairs, exact two-sided sign-flip test)

| comparison | mean difference | better on | p | per material (A / B / C / D / E) |
|---|---|---|---|---|
| fine-tune-10 − scratch-10 | **−18.8 pts** | 15 / 15 | 6e-5 | −21.6 / −14.0 / −25.9 / −16.6 / −15.7 |
| fine-tune-all − in-domain | +0.8 pts | 4 / 15 | 0.14 | +0.7 / −1.4 / +1.0 / +2.3 / +1.3 |
| fine-tune-10 − in-domain | +8.6 pts | 1 / 15 | 2e-4 | |
| zero-shot − scratch-10 | +12.4 pts | 2 / 15 | 0.004 | |

The pairs are not fully independent (materials share the pooled model of a seed), so treat p as
indicative, as in the other READMEs.

## Reading

- **Zero-shot transfer is poor: 63.2 ± 5.3 %**, near rank 22, and worse than 10 target
  sequences from scratch (+12.4 pts, 13 / 15 pairs). B transfers best (35.8 %), A worst
  (102.8 %) and least stably across seeds (87–129 %). Sharing a family with known materials is
  not enough: A (3C92) is a Ferroxcube 3C ferrite like 3C90 and 3C94. This is consistent with
  MIST's MC1 finding that pooling materials without a material identity is weak
  (LITERATURE_REVIEW §7): one model has to average over ten different B–H laws.
- **The pooled model is a strong few-shot prior.** With the same 10 target sequences and
  budget, starting from the pooled weights beats training from scratch on all 15 material–seed
  pairs, by 18.8 pts on average (14.0–25.9 per material). It closes 59–98 % of the gap between
  scratch-10 and the in-domain model (B 98 %, A 68 %, C and D 64 %, E 59 %). On B the 10-sequence
  fine-tune (19.6 %) is within 0.4 pts of the in-domain model trained on its 6,002 training
  sequences (19.2 %), and beats it on one seed.
- **With all target data, pretraining does not help:** fine-tune-all 24.3 vs in-domain 23.5 %
  (+0.8 pts, better on 4 / 15, p = 0.14). The only material where it is better on every seed is B
  (−1.4 pts). Material A, the data-poor one, does not benefit (+0.7).
- **Seed stability:** fine-tune-all is as stable as in-domain (sd 0.6 vs 0.3). The 10-sequence
  conditions vary more by material (C 7.2, E 5.1) because each seed draws different sequences.
- Ranking for context only: the 10-sequence fine-tune (32.1 %; 10 sequences is 0.1–0.2 % of
  B–E's training splits and 10 % of A's 98) would rank 11th, just ahead of Tianjin (32.6 %).

Not established: whether a material identity or conditioning input (MIST) would make
zero-shot work; other k (we ran k = 10 only); a tuned fine-tuning recipe.
