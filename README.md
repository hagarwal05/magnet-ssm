# Transient magnetics modeling with state-space neural networks

CMSC798 independent research (UMD, Fall 2026). Harshil Agarwal, advised by Dr. Mohammad
Nayeem Teli. Built on MagNet Challenge 2 (MC2): given the past B(t) and H(t) of a magnetic
core, the upcoming B'(t) and the temperature T, predict the upcoming H'(t), sampled at
16 MHz. We train small S4D state-space models and a size-matched LSTM under the official
protocol, then score them on the official A–E test set with the organizers' metric, so every
number is directly comparable to the 32-team leaderboard.

- **RQ1, efficiency:** can an S4D model match competitive accuracy with few parameters
  (official error vs parameter count)? **Answered, 3 seeds:** yes once it is trained on whole
  sequences. 3,649 params gives 16.3 %, which would place 4th among the 32 teams. A matched GRU-P
  trained the same way is better at both sizes tested (by 4.9 pts at ~1k, 1.7 at ~3.6k).
- **RQ2, generalization:** how well does it transfer to materials it never trained on?
  **Done, 3 seeds** (train on the 10 known materials, test on A–E; `results/rq2_seq/`):
  zero-shot is poor (63.2 %), but the pooled model is a strong few-shot prior. Fine-tuned on 10
  target sequences it scores 32.1 %, against 50.8 % from scratch on the same 10 (better on
  15 / 15 material–seed pairs).

## Current results (3 seeds each, 2026-12-10)

Official A–E sequence error (p95 per warm-up block, averaged over blocks, then over A–E;
lower is better). Seeds vary init and batch order on a fixed split.

| model | params | sequence error (%) | energy error (%) | rank / 40 |
|---|---|---|---|---|
| GRU-P re-implementation, same recipe | 3,648 | 14.7 ± 0.1 | 3.4 ± 0.3 | 4 |
| **Whole-sequence S4D (ours)** | 3,649 | **16.3 ± 0.5** | 3.7 ± 0.1 | **5** |
| GRU-P re-implementation, same recipe | 1,056 | 18.6 ± 0.4 | 4.9 ± 1.2 | 7 |
| **Whole-sequence S4D (ours)** | 1,017 | **23.5 ± 0.3** | 5.1 ± 0.2 | 11 |
| **Whole-sequence S4D (ours)** | 205 | 38.4 ± 3.2 | 10.1 ± 0.6 | 19 |
| S4D medium, step-by-step (ours, §5.5) | 1,001 | 50.8 ± 5.1 | 16.0 ± 0.8 | 24 |
| Dual-LSTM, official arch., retrained by us | 771 | 64.0 ± 5.9 | 14.9 ± 2.5 | 29 |
| SiegenPaderborn (Performance Track winner) | 325 | 20.4 | 3.4 | 9 |
| Hefei (lowest error) | 6,564 | 9.2 | 1.6 | 1 |

Rank is among the 32 teams plus our eight models. The **whole-sequence S4D**
(`src/models/s4d_seq.py`) reads B over the whole 1,000-step segment and H only from the
warm-up, and predicts every step in one pass. Nothing is fed back, so there is no rollout and
no H noise. **Takeaways:**

- **Removing the feedback path halves the error at ~1k parameters:** 50.8 → 23.5 %, better on
  15 / 15 material–seed pairs (exact sign-flip p = 0.0001). Energy error goes from 16.0 to
  5.1 %, and the seed spread drops from 5.1 to 0.3 pts.
- **Model size now matters** (RQ1): the 1,017-param model beats the 205-param one on every
  pair (−14.9 pts). The step-by-step sizes were indistinguishable.
- **Error no longer grows along the forecast** (+3.9 pts over 900 steps, against +38.4 for the
  step model). The remaining weak point is the first steps after the warm-up (step-1 error
  41 % vs 16 %).
- **Bigger keeps helping:** 205 → 1,017 → 3,649 params gives 38.4 → 23.5 → 16.3 %, every
  step better on every material–seed pair. 16.3 % would place 4th among the 32 teams.
- **But the S4D layer is not the better sequence model here:** a re-implementation of the
  winning team's GRU-P, trained with exactly our recipe, is better at both sizes: 18.6 vs
  23.5 % at ~1k params (13 / 15 pairs) and 14.7 vs 16.3 % at ~3.6k (11 / 15, p = 0.006). The gap
  shrinks with size. Giving the S4D the GRU's anchored start did not help (`results/seq_anchor/`).
- **Material C fix:** C's test segments all start at a zero crossing of H, unlike random
  training segments. Training C on such segments took the small model's seed 1 from 83.0 to
  58.5 %. The medium model scores 17.6 % on C.

Per-material and per-seed tables, paired tests and the plot: `results/seq_AtoE/README.md`.
Step-by-step history (`docs/RESEARCH_LOG.md` §5.2–5.5): the S4D small mean went 257.7 %
(next-step only) → 61.0 % (H-history noise) → 52.4 % (multi-step stage, `results/seeds3/`).

## Diagnosis of the step-by-step models (what motivated the whole-sequence model)

**Symptom** (`results/drift/README.md`, `docs/RESEARCH_LOG.md` §5.6): our first-step error
(15.7–17.8 % p95) matches Tianjin's (16.7 %), the closest team to our one-step autoregressive
scheme, but ours doubles within ~10 fed-back steps (31–41 %) and keeps growing (+22 to +38
points over the forecast). This rests on one comparison team, which also differs in
architecture, loss and augmentation.

**Mechanism** (`results/diagnostics/README.md`, `docs/RESEARCH_LOG.md` §5.7, no new training):

- **Near-unit feedback gain:** shifting the fed-back H window by ε moves the next prediction by
  0.93 ε, so our models carry an early error forward instead of correcting it from B. Half of an
  offset is still there after 100 steps for the S4D models.
- **The multi-step stage barely changes steps 1–10** (≤ 1.3 pts), but it cuts late-window
  error by 22–30 points for the S4D. The keep-if-better-on-validation rule dropped it in 11 of
  45 runs, and in 7 of those it would have helped on test.
- **H-history noise trades one-step accuracy for stability:** step-1 error rises from 9.6–12.4 %
  without noise to 15.6–18.9 % with σ = 0.1.

## Next steps

Ranked and sourced in `docs/LITERATURE_REVIEW.md` §9.

1. ~~Diagnostics on the saved predictions~~ **done** (2026-11-09, `results/diagnostics/`).
2. ~~Train as we infer: whole-sequence S4D, plus the Material C fix~~ **done** (2026-12-08,
   `results/seq_AtoE/`, RESEARCH_LOG §5.8).
3. ~~The handover: feed the held last known H as an input~~ **done, worse on 8 / 8 pairs**
   (`results/seq_hold/`, §5.9). The model uses only 0.33–0.49 of the last known H at step 1,
   but an oracle test shows a perfect first 25 steps would gain only 1–2 pts: the remaining
   error is spread along the forecast, not at the boundary.
4. ~~**RQ2**~~ **done, 3 seeds** (`results/rq2_seq/`, §5.10): zero-shot 63.2 %; fine-tune on 10
   target sequences 32.1 % vs 50.8 % from scratch on the same 10; fine-tune on all target data
   24.3 % vs 23.5 % in-domain (no gain).
5. ~~Size-matched GRU-P baseline~~ **done, 3 seeds at both sizes** (`results/gru_seq/`, §5.11):
   GRU-P 18.6 vs S4D 23.5 % at ~1k, 14.7 vs 16.3 % at ~3.6k.
6. ~~Third S4D size~~ **done** (3,649 params, 16.3 ± 0.5 %, `results/seq_AtoE/`).
7. ~~S4D with the GRU's anchored start~~ **done, no effect** (`results/seq_anchor/`, §5.11).

## Documentation map

| file | what it is |
|---|---|
| `docs/RESEARCH_LOG.md` | **Master record:** methods, data, evaluation, every experiment with its numbers, decisions (§6), open caveats (§7) |
| `docs/LITERATURE_REVIEW.md` | Fact-checked literature review, 115 references; §1–8 for the paper, §9 internal implications. Generated: edit `docs/lit_notes/_source/LITERATURE_REVIEW.keyed.md`, then run `python docs/lit_notes/_source/writer_refs.py` |
| `docs/lit_notes/` | Researchers' notes files and `review_log.md`, the fact-check log |
| `docs/reference_audit.md` | What the upstream repo actually supports, including where it differs from `PROJECT_CONTEXT.md` |
| `data/README.md` | Data download, packing, Git LFS |
| `results/*/README.md` | Per-run setup and results (one folder per experiment) |
| `PROJECT_CONTEXT.md` | Original project framing |

## Setup

```bash
scripts/setup_env.sh                 # venv at ~/.venvs/magnet-ssm (outside OneDrive)
source ~/.venvs/magnet-ssm/bin/activate
scripts/fetch_reference.sh           # upstream repo -> third_party/ (pinned commit)
python -m pytest -q                  # 80 tests, about 1.5 min on an M3 Pro
```

## Data

Details in `data/README.md`.

- **Reference data in git (LFS, ~3.2 GB):** A–E ground truth, the organizers' scoring
  script, the leaderboard workbook and every team's submitted predictions. Install git-lfs
  and run `git lfs install` before cloning, or `git lfs pull` after. To skip the 2.9 GB of
  team submissions: `git config lfs.fetchexclude "data/Competition Result/**"`, then pull a
  team when needed: `git lfs pull --include="data/Competition Result/Hefei/Result/*"`.
- **Training database (not in git, 23 GB):** download the MagNetX Database from Dropbox on
  each machine and pack it losslessly into `data/packed/` (~5 GB, about 10 min):
  `python -m src.pack_data --src ~/magnet-data/"MagNetX Database" --out data/packed`.
- **Don't use the pretest sets as a test:** their segments are cut from the training
  sequences. We report only the A–E test.

## Correctness gate

```bash
python -m src.evaluate --reference tutorial3    # reproduction gate
python -m src.score_submission --team Hefei     # leaderboard scorer check
```

The gate reproduces the upstream tutorial-3 notebook exactly: seq NRMSE p95 33.27 %, mean
16.13 %, energy 39.78 %, and all five per-warm-up means (`GATE PASSED`, exit code 0). Weight
and normalization files are SHA-256 pinned, and the wrong normalization file makes the gate
fail (tested). That gate model has 2,399 parameters, not 771 (see the audit). The scorer
reproduces the published per-material scores of Hefei, Gatech, Cambridge and
SiegenPaderborn to 4 decimals (e.g. Hefei 9.1727 % / 1.5654 %).

## Layout

```
src/
  data.py              HDF5/CSV loaders (windowed training, raw sequences, test sets), splits
  pack_data.py         MagNetX Database zips -> data/packed/ (float32 HDF5 + manifest)
  normalize.py         Normalization_Params.json scheme; tied mode for our models
  metrics.py           tutorial-3 metrics + official grading metrics, drift curve
  rollout.py           variable-warm-up autoregressive rollout (mirrors the upstream loop)
  models/
    baseline_lstm.py   OfficialLSTM (771) and TutorialLSTM (2,399); load upstream .sd strictly
    ssm.py             S4D model (step-by-step, 80-step window); width/depth/state configurable
    s4d_seq.py         whole-sequence S4D: one pass over 1,000 steps, FFT convolution, no feedback
    gru_seq.py         GRU-P baseline (winner-style state injection) in the same interface
  train.py             next-step training, H-history noise, multi-step stage, rollout selection
  evaluate.py          metrics + param count for references, checkpoints, or bare .sd files
  score_submission.py  score any H_Material {A..E}.csv folder exactly as Evaluation_Read.m
  checkpoint.py        checkpoints embed their normalization
  reference.py         pinned upstream artifacts and published targets
  plots.py             histogram, drift, error-vs-params, cross-material figures
  experiments/
    seq_eval.py        official A–E protocol for the whole-sequence S4D (headline, §5.8)
    rq2_seq.py         RQ2: pooled on 10 known materials -> A–E zero-shot / fine-tune / scratch
    final_eval.py      official A–E protocol for the step-by-step models (§5.2–5.5)
    drift_analysis.py  within-sequence error vs forecast horizon, ours and 14 teams
    diagnostics.py     early-compounding diagnostics: stage 1 vs 2, noise, H sensitivity
    size_sweep.py      RQ1 sweep on known materials
    cross_material.py  RQ2: zero-shot, few-shot fine-tune, in-domain reference
tests/                 metrics vs upstream outputs, rollout vs the notebook, SSM kernel vs
                       recurrence, multi-step vs eval rollout, scorer vs leaderboard, pipeline
scripts/runs/          exact launch scripts of every real-data run
results/
  seq_AtoE/            current headline: whole-sequence S4D, 3 seeds (RESEARCH_LOG §5.8)
  seq_hold/ rq2_seq/ gru_seq/   held-H ablation (§5.9), RQ2 (§5.10), GRU-P baseline (§5.11)
  seeds3/ drift/ diagnostics/   step-by-step models and their diagnosis (§5.5–5.7)
  final_AtoE/ final_AtoE_hnoise/ sweep_noise/   earlier stages (§5.2–5.4)
  reference/           leaderboard tables (transcribed and from Result_Final.xlsx)
docs/                  research log, literature review, reference audit
paper/                 IEEE Transactions manuscript (main.tex, IEEEtran journal class) + figures/;
                       scripts/paper_figures.sh rebuilds the figures and the Overleaf zip
```

## Common commands

```bash
# Whole-sequence S4D on the official A-E protocol, 3 seeds (scripts/runs/seq3.sh, ~4 h on MPS)
python -m src.experiments.seq_eval --sizes s m --seeds 1 2 3 --device mps \
  --out results/seq_AtoE --runs ~/magnet-data/runs/seq_AtoE

# RQ2: pooled on the 10 known materials, scored on A-E (scripts/runs/rq2_seq.sh)
python -m src.experiments.rq2_seq --size m --seeds 1 2 3 --device mps

# Step-by-step models on the official A-E protocol, 3 seeds (exact flags: scripts/runs/seeds3.sh)
python -m src.experiments.final_eval --models ssm_s official_lstm ssm_m --seeds 1 2 3 \
  --tag _hn0.1_ms32 --epochs 80 --decay-epoch 25 --batch-size 2048 --max-windows 500000 \
  --rollout-val --rollout-val-every 5 --h-noise 0.1 \
  --ms-horizon 32 --ms-epochs 12 --ms-chunks 30000 --ms-warmup-epochs 4 \
  --device mps --out results/seeds3 --runs ~/magnet-data/runs/seeds3

# Within-sequence drift analysis (reads the --runs predictions above and the teams'
# submissions in data/Competition Result/, which must be pulled from LFS)
python -m src.experiments.drift_analysis --runs-root ~/magnet-data/runs --out results/drift

# Early-compounding diagnostics: stage 1 vs 2, noise levels, H sensitivity (no training)
python -m src.experiments.diagnostics --out results/diagnostics

# Score a team's submission, or our own predictions written by final_eval
python -m src.score_submission --team SiegenPaderborn
python -m src.score_submission --pred-dir ~/magnet-data/runs/seeds3/seed1/ssm_s_hn0.1_ms32/Result --name s4d_small_s1

# Evaluate a single checkpoint on A-E and write submission-style H_<M>.csv
python -m src.evaluate --checkpoint <model.pt> --test-dir "data/Evaluation Tools/Ground Truth Data" \
  --materials 3C92 3C95 FEC007 FEC014 T37 --save-pred

# Train one model on packed raw sequences (split by sequence)
python -m src.train --model ssm --d-model 8 --n-layers 2 --raw-dir data/packed --materials 3C90 --rollout-val

# RQ1 sweep on known materials (smoke runs only so far) / RQ2 driver (not yet run)
python -m src.experiments.size_sweep --raw-dir data/packed --materials 3C90 N87 3F4 --preset full --seeds 1 2 3 --device cuda
python -m src.experiments.cross_material --raw-dir data/packed --sources 3C90 3C94 3F4 N27 N49 N87 \
    --targets 3E6 77 N30 --d-model 8 --n-layers 2 --seeds 1 2 3 --device cuda

# Figures from any evaluation folder
python -m src.plots results/eval/<tag>
```

The training drivers (`seq_eval`, `rq2_seq`, `final_eval`, `size_sweep`, `cross_material`) are resumable. Large
predictions go to `--runs`, outside the repo; checkpoints and configs go under
`results/<run>/models/`.

## Known limits

Full list in `docs/RESEARCH_LOG.md` §7.

- Seed variance is measured for two settings (step models sd 3–6 pts; whole-sequence sd
  0.3 / 3.2 pts). Single-seed differences from the earlier stages are not established. One
  recipe per model family, not tuned.
- The Material C fix uses a property of the C test set measured on its ground truth (every
  segment starts at an H zero crossing). The paper has to say so.
- Material A has 105 training sequences (98 in our split): the largest uncertainty.
- The upstream 771-param weights have no published normalization, so we retrain that
  architecture as the baseline. Compute so far is a laptop GPU (Apple MPS).
