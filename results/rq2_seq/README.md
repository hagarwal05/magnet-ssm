# RQ2: transfer to unseen materials, whole-sequence S4D (2026-12-08, MPS) **[preliminary, 1 seed]**

The challenge's own setting: ten known ferrites for training, five new materials (A–E) for
testing. One whole-sequence S4D-1,017 (`src/models/s4d_seq.py`) is trained on the ten known
materials pooled, then scored on the official A–E test with the leaderboard scorer under four
conditions. Driver `src/experiments/rq2_seq.py`, launch `scripts/runs/rq2_seq.sh`.

**Seeds 2 and 3 are running.** Everything below is seed 1 only. The in-domain reference has a
3-seed sd of 0.3 pts, but the transfer conditions' seed spread is not yet measured.

## Setup

- **Pooled model:** 3C90, 3C94, 3E6, 3F4, 77, 78, N27, N30, N49, N87. Training split of each (90 %
  by sequence, split seed 1), at most 300 sequences per frequency bucket: 20,037 sequences in
  all. 25 % of each batch is Material C-style segments (start at an H zero crossing, 1-step
  warm-up with H(1) = 0), so one model covers every target's test condition; the rest use
  warm-ups 100 / 500 / 900. One shared normalization from the pooled data. 300 epochs; selection
  by the official metric on 700 validation segments from the sources' held-out sequences (60
  standard + 10 C-style per material). Best epoch 240, validation 53.6 %. 44.8 min.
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

## Official sequence error (%), seed 1

| condition | A | B | C | D | E | **mean** | would rank / 33 |
|---|---|---|---|---|---|---|---|
| zero-shot | 92.4 | 37.9 | 66.4 | 64.6 | 53.0 | **62.9** | 22 |
| scratch, 10 sequences | 58.7 | 39.0 | 56.4 | 47.3 | 45.2 | **49.3** | 18 |
| fine-tune, 10 sequences | 41.8 | 19.1 | 30.0 | 38.7 | 38.3 | **33.6** | 12 |
| fine-tune, all target data | 33.6 | 17.9 | 18.7 | 28.3 | 25.2 | **24.7** | 9 |
| in-domain (5.8, seed 1) | 31.6 | 19.0 | 18.0 | 23.6 | 23.8 | **23.2** | 8 |
| in-domain (5.8, 3-seed mean) | 32.0 | 19.2 | 17.6 | 25.4 | 23.2 | 23.5 | 8 |

Energy error (%): zero-shot 20.3 / 17.3 / 37.9 / 59.4 / 7.8 (mean 28.6); scratch-10 mean 13.4;
fine-tune-10 5.5 / 5.6 / 14.5 / 11.9 / 5.0 (mean 8.5); fine-tune-all mean 6.3; in-domain seed 1
mean 5.0. "Would rank" places the mean among the 32 teams' A–E means, for scale only.

## Reading (1 seed)

- **Zero-shot transfer is poor: 62.9 %**, near rank 22. The best zero-shot material is B
  (37.9 %), the worst A (92.4 %), then the two FEC materials C (66.4 %) and D (64.6 %). Sharing
  a family with known materials is not enough: A (3C92) is a Ferroxcube 3C ferrite like 3C90 and
  3C94, yet transfers worst. This is consistent with MIST's MC1 finding that pooling materials
  without a material identity is weak (LITERATURE_REVIEW §7): one model has to average over ten
  different B–H laws.
- **The pooled model is a strong prior for few-shot learning.** With the same 10 target
  sequences and the same budget, starting from the pooled weights beats training from scratch
  on every material, by 15.7 pts on average (A −16.9, B −19.8, C −26.5, D −8.6, E −6.8). On B
  the 10-sequence fine-tune (19.1 %) matches the in-domain model trained on its 6,002 training
  sequences (19.0 %). On C it closes 69 % of the gap from scratch-10 to in-domain.
- **Pretraining does not beat in-domain training when all target data is used**: fine-tune-all
  is 24.7 vs 23.2 % (+1.6 pts; better only on B, −1.0). With a full target split the pooled
  prior is not needed at this model size.
- **Material A (98 training sequences in our split)** is the material where transfer might have
  been expected to help most. It does not here: fine-tune-all 33.6 % vs in-domain 31.6 %.
  Fine-tuning on 10 of its sequences (41.8 %) is 10 pts behind using all 98.
- Ranking for context only: the 10-sequence fine-tune (33.6 %; 10 sequences is 0.1–0.2 % of
  B–E's training splits and 10 % of A's 98) would sit between Leuven (34.5 %) and Tianjin
  (32.6 %).

Not yet established: seed variance of each condition (seeds 2 and 3 running), and whether a
material identity or conditioning input (MIST) would improve zero-shot.
