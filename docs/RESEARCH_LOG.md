# Research log: state-space models for MagNet Challenge 2

**This is the master record of the project.** Methods, setup, every experiment and its exact
numbers, and every decision with its reason, kept so paper sections can be written from it.

Conventions:

- Numbers are copied from committed result files (cited per entry), never from memory.
- "Official score" = the organizers' metric and aggregation (section 3.2), on the official
  A–E test set: directly comparable to the leaderboard.
- Every entry carries a status tag: **[result]** = finished and committed; **[running]**;
  **[preliminary]** = single seed or partial; **[caveat]** = a limit the paper must state.
- Newest experiment entries go at the end of section 5. Do not edit old entries; append
  corrections as new dated notes.

Related docs: `docs/reference_audit.md` (verification of upstream claims, in more depth),
`data/README.md` (data handling), `results/*/README.md` (per-run detail), `PROJECT_CONTEXT.md`
(original framing).

---

## 1. Problem and research questions

Task (MagNet Challenge 2): given the past B(t) and H(t) of a magnetic core, the upcoming
B'(t) and the temperature T, predict the upcoming H'(t). Sampled at 16 MHz. The model must be
frequency-, time-step- and initial-state-agnostic.

- **RQ1, efficiency:** can a state-space model (S4D) match competitive accuracy with few
  parameters? Measured as official error vs parameter count, against the 32-team
  leaderboard.
- **RQ2, generalization:** how well does it transfer to materials it never trained on?
  (Planned: train on the 10 known materials, test on held-out ones.)

## 2. Data

Source: MagNetX Database (Dropbox, downloaded 2026-11-04), stored outside git in
`~/magnet-data/`, packed losslessly with `src.pack_data` into `data/packed/` (section 4.1).

| set | content | use |
|---|---|---|
| Training Data (10 known materials) | 3C90 17,269 / 3C94 10,413 / 3E6 10,583 / 3F4 11,100 / 77 11,909 / 78 10,726 / N27 12,844 / N30 12,105 / N49 7,190 / N87 12,617 sequences. 7 frequency buckets each (50–800 kHz; **N49: buckets 1–5 only**). T ∈ {25, 50, 70} °C. | RQ2 (planned) |
| Final Evaluation / Training (A–E) | A 105 / B 6,669 / C 7,990 / D 9,530 / E 6,445 sequences (**B: buckets 1–5 only**) | training for the A–E protocol |
| Final Evaluation / Testing (A–E) + ground truth | A (3C92) 1,260 / B (3C95) 945 / C (FEC007) 1,116 / D (FEC014) 1,242 / E (T37) 1,080 segments of 1,000 steps. Warm-ups 100 / 500 / 900 steps (equal thirds); **C: warm-up of 1 step (H(1) = 0)** | official test |
| Pretest (10 known materials) | 6,300 segments each (N49: 4,500), warm-ups 100 / 500 / 900 | **not usable as a clean test (see below)** |

Facts established while handling the data:

- **[caveat] Pretest segments are cut from the training sequences.** 58 / 60 sampled pretest
  segments of 3C90 and of N87 appear verbatim inside that material's training rows. Scores on
  the pretest set are therefore inflated, and we do not report them as test results. The A–E
  test segments do not appear in the A–E training data (0 / 60 for each material).
- **[caveat] Material C test segments start demagnetized** (median |H(0)| = 0.001 A/m,
  |B(0)| = 0.0064 T); C training sequences do not (median |H(0)| = 6.93 A/m). C is an
  out-of-distribution starting state by design ("no past H" challenge).
- Sequence counts differ from the organizers' April 2025 slide (e.g. 3C90 17,269 vs 13,587).
  We use the counts in `data/packed/manifest.json`.
- All measured values are float32-representable (round-trip error ~5e-15, CSV rounding only).

## 3. Evaluation

### 3.1 Protocol

Autoregressive rollout (`src/rollout.py`), mirroring the upstream evaluator: each test
sequence is seeded with its true H over the warm-up (read per sequence from the NaN
position); the model predicts the next H from an 80-step window of past B and past H, the
next B and T; each prediction is fed back into the H window, up to step 1,000. Warm-ups
shorter than 80 are left-padded with the first value; a warm-up of 0 uses zero history.

### 3.2 Metrics

Two families are implemented (`src/metrics.py`). Only the official family is comparable to
the leaderboard.

| | official (leaderboard) | tutorial-3 (upstream notebook) |
|---|---|---|
| sequence error, per sequence | RMS(H_pred − H_meas) / RMS(H_meas), predicted region | RMSE / mean(\|H_meas\|), predicted region |
| energy error | per sequence: (∫dB·H_pred − ∫dB·H_meas over predicted segment) / core loss of the full excitation (`Loss` field) | one RMS over sequences of \|full-span energy\| |
| aggregation | 95th percentile (MATLAB `prctile`, Hazen) **within each warm-up block, averaged over blocks**; then mean over A–E | 95th percentile over all sequences (NumPy linear) |

Source of the official definition: `data/Evaluation Tools/Evaluation_Read.m` (the organizers'
scoring script), Webinar-6 slides, `Pre_Evaluation_Rules.pdf`.

### 3.3 Verification of the evaluation harness **[result]**

1. **Upstream reproduction gate.** The tutorial-3 model, weights and normalization file,
   run through our data layer, rollout and metrics, reproduce every number printed in the
   upstream notebook: sequence 33.27 % p95 / 16.13 % mean, energy 39.78 %, and all five
   per-warm-up means. Predictions match the notebook's saved CSV point by point (< 1e-3
   relative). `tests/test_reproduction.py`; `python -m src.evaluate --reference tutorial3`.
2. **Leaderboard reproduction.** Re-scoring four teams' submitted predictions with our scorer
   reproduces their published per-material scores to 4 decimals: Hefei 9.1727 % / 1.5654 %,
   Gatech 38.7600 / 7.9701, Cambridge 37.0127 / 9.2391, SiegenPaderborn 20.4316 / 3.4051
   (sequence / energy, mean over A–E). `tests/test_final_eval.py`; `src/score_submission.py`.
3. **Leaderboard table.** Per-material scores extracted from the organizers' workbook
   (`Result_Final.xlsx`) average to the README leaderboard within 0.005 for 31 / 32 teams
   (Tokyo's C entry is ~1.2e7 %, shown as 800 in the README).
4. Our own results are re-scored independently from the written submission CSVs before being
   reported; all matched.

### 3.4 Findings about the upstream reference material **[caveat]**

- The "official baseline 33.27 %" figure in the project brief belongs to the **2,399-param**
  tutorial-3 model (LSTM hidden 12, ReLU), not the 771-param one; its notebook prints
  "Number of parameters: 2399".
- The ten 771-param pretest weight files have **no published normalization file** (the
  evaluator reads one from a private path; the pretest download has none). With the
  repo's JSON files they score 51.6 % / 63.6 % (tutorial-3 metric, demo set), matching no
  target. The 771-param architecture is therefore **retrained** on our splits as the
  small-model baseline.
- The upstream rollout writes `out`-normalized predictions into an `H`-normalized window (a
  unit mismatch). It is reproduced for the gate; our models use tied normalization, so it
  cannot affect them.

## 4. Methods

### 4.1 Data pipeline

- `src.pack_data`: reads the per-material zips in place and writes one float32 HDF5 per
  material (shuffle + gzip). 33.5 GB of CSV becomes 5.8 GB of training data, with no loss
  (verified bucket by bucket against the CSVs for N87). A manifest records sequence counts
  and sha256 per file.
- Splits are **by sequence** (never by window), stratified by frequency bucket.
- Next-step samples: 80-step windows of B and H, plus the next B, T and the target next H.
  For the A–E protocol, windows are sampled uniformly from each training sequence with a
  fixed budget of 500,000 windows per material (dense for A's 98 training-split sequences, sparse for
  others).
- Normalization: z-scoring with statistics fitted on the training split. **Tied** mode
  (ours): the next-B input shares B's statistics and the target shares H's, so predictions
  can be fed back with no change of units. Constant features (single temperature) get std 1.

### 4.2 Models (exact trainable parameter counts)

| name | architecture | params | breakdown |
|---|---|---|---|
| Dual-LSTM, official arch. | two LSTM(1, 6) over the B and H windows; last states ++ [B_next, T] → Linear 14→14, Tanh, 14→8, Tanh, 8→1 | 771 | LSTM 216 + 216, head 339 |
| Dual-LSTM, tutorial arch. | two LSTM(1, 12); ReLU head 26→26→8→4→1 | 2,399 | LSTM 720 + 720, head 959 |
| S4D small | d_model 4, 1 layer, state 8, head hidden 8 | 205 | encoder 12, blocks 120, norm 8, head 65 |
| S4D medium | d_model 8, 2 layers, state 16 | 1,001 | encoder 24, blocks 864, norm 16, head 97 |
| S4D large | d_model 16, 3 layers, state 16 | 3,601 | encoder 48, blocks 3,360, norm 32, head 161 |

S4D model (`src/models/ssm.py`): the window is a 2-channel sequence (B_t, H_t), lifted
pointwise to d_model channels, then L residual blocks (pre-LayerNorm → diagonal SSM
convolution with D skip → GELU → GLU channel mixing). Each channel has d_state/2
complex-conjugate modes with S4D-Lin initialization (A = −1/2 + iπn), a learned step size
(init 0.01–0.1) and zero-order-hold discretization, following the minimal S4D reference
(state-spaces/s4, Apache-2.0). It is written in real arithmetic and applied as a causal
depthwise convolution, so it runs on CPU, CUDA and Apple MPS. The head reads the last-step
features ++ [B_next, T] through a Tanh MLP. Tests verify the kernel against an explicit
recurrence and check causality.

**Whole-sequence S4D (`s4d_seq`, `src/models/s4d_seq.py`), added 2026-12-08.** Non-autoregressive:
one forward pass over a whole 1,000-step segment, predicting H at every step. Six input channels
per step: B, ΔB, Δ²B (known everywhere), H·m and m (m = 1 inside the warm-up, 0 after), and T.
Same block as above (pre-LayerNorm → S4D conv + D skip → GELU → GLU), with the convolution done
by FFT over the segment and timescale init Δ ∈ [1e-3, 1e-1] (about 20–2,000 steps). Causal, so
step t uses B up to t and H only from the warm-up. There is no feedback of predicted H, so there
is no exposure bias and no H noise. Sizes {d 4, 1 layer, state 8} = **205** params and
{d 8, 2 layers, state 16} = **1,017** (16 more than the windowed S4D-1,001, from the wider
encoder). Tests: FFT conv equals direct causal conv; changing B at t leaves earlier outputs
unchanged; true H after the warm-up has no effect on any output (`tests/test_s4d_seq.py`).

### 4.3 Training

- **Stage 1, next-step (teacher-forced):** MSE on the normalized next H. Adam, lr 1e-3
  decayed ×0.6 every 25 epochs, 80 epochs, batch 2,048, gradient clip 1.0.
- **H-history noise (`--h-noise σ`):** Gaussian noise of std σ (normalized units) added to
  the H window of each training batch, to expose the model to imperfect fed-back history.
- **Stage 2, multi-step (`--ms-horizon K`), added 2026-11-05:** continues from the stage-1
  checkpoint with a K-step autoregressive rollout loss: starting from the true H over the
  first 80 steps of a chunk, predict K steps, feeding predictions back, MSE over all K
  steps, backpropagated through the whole rollout. The horizon ramps 1 → K over the first 4
  epochs. 12 epochs, lr 3e-4, batch 512, 30,000 chunks per material, same noise and
  normalization as stage 1. **Stage 2 is kept only if it beats stage 1 on the validation
  rollout.** A test verifies the training-time rollout is the same computation as the
  evaluation rollout (`tests/test_multistep.py`).
- **Model selection:** the checkpoint with the lowest 95th-percentile rollout error on 200
  validation segments (from the held-out 10 % of training sequences, using the test set's
  warm-ups), evaluated every 5 epochs in stage 1 and every epoch in stage 2. The test set
  is never used for selection.
- Seeds: `--seeds` varies model init and batch order on a fixed data split (split seed 1).
- **Whole-sequence S4D (`src/experiments/seq_eval.py`):** each batch is 128 random 1,000-step
  segments (uniform over training sequences, random start), each with a warm-up drawn from the
  test set's own warm-up lengths (100 / 500 / 900; Material C: 1, with only H(1) given). Loss:
  mean over segments of (RMS error / RMS measured)² on the predicted region only, i.e. the
  official per-sequence metric squared. AdamW, lr 3e-3 with cosine decay to 2 %, 200 epochs of
  8,192 segments, gradient clip 1.0. Selection: official metric (p95 per warm-up block,
  averaged) on 500 validation segments, every 5 epochs. Same 90 / 10 split (split seed 1).

### 4.4 Compute

MacBook Pro M3 Pro (18 GB), PyTorch 2.15 on Apple MPS, Python 3.12. Next-step step times
(batch 2,048): LSTM-771 12.5 ms, S4D-205 30 ms, S4D-1001 73 ms. Multi-step: 8.3 / 13.9 /
35 µs per predicted step. Per-material wall clock (stage 1, 80 epochs): about 3.5 / 9 / 23
min.

## 5. Experiments (chronological)

### 5.1 Pipeline proof-of-life on demo data, 2026-11-02/03 **[result, not a finding]**

Trained on the upstream 3C90 demo file (17,500 windows), scored on the 105-segment tutorial-3
set (tutorial-3 metric): 771-param LSTM 655 % p95, S4D 1,001 params 1,145 %. Upstream's own
demo-trained weights score 176 %. Conclusion: a tiny dataset gives unstable rollouts; this
only validated the plumbing. (`README.md`, `results/eval/`.)

### 5.2 Phase 1: official A–E protocol, next-step only, 2026-11-05 **[result, 1 seed]**

Setup: section 4.3 stage 1, no noise. Official sequence error (%):

| model | params | A | B | C | D | E | **mean** | rank / 35 |
|---|---|---|---|---|---|---|---|---|
| Dual-LSTM | 771 | 257.1 | 207.9 | 170.9 | 85.1 | 94.5 | **163.1** | 25 |
| S4D small | 205 | 114.4 | 278.1 | 709.0 | 109.8 | 77.1 | **257.7** | 29 |
| S4D medium | 1,001 | 987.8 | 902.9 | 659.4 | 614.3 | 283.9 | **689.6** | 33 |

Energy (mean): 49.0 / 29.8 / 104.0. Rank is among the 32 teams plus our 3 models. Source:
`results/final_AtoE/` (commit b7d6e6e).

Observations: next-step training MSE ends at 1e-4 to 6e-3 (normalized), while validation
rollout error swings 10–100× between checkpoints 5 epochs apart (LSTM on B: 65 % to 4,610 %).
**The dominant failure is autoregressive drift, not fitting.** Selection is noisy (S4D small
on C: 47 % validation vs 709 % test). The larger S4D drifted more on every material.

### 5.3 Phase 2: phase 1 + H-history noise σ = 0.05, 2026-11-05 **[result, 1 seed]**

The only change from 5.2 is `--h-noise 0.05`. Official sequence error (%):

| model | params | A | B | C | D | E | **mean** | phase 1 | rank / 35 |
|---|---|---|---|---|---|---|---|---|---|
| S4D small | 205 | 85.0 | 51.5 | 79.1 | 36.2 | 53.0 | **61.0** | 257.7 | 22 |
| S4D medium | 1,001 | 89.5 | 94.4 | 43.3 | 38.8 | 64.9 | **66.2** | 689.6 | 23 |
| Dual-LSTM | 771 | 106.2 | 27.2 | 76.0 | 37.5 | 91.6 | **67.7** | 163.1 | 25 |

Energy (mean): S4D small 17.0, LSTM 19.2, S4D medium 22.2. Source:
`results/final_AtoE_hnoise/` (commit 42781c4).

Findings:

- **Noise on the H history reduces the error 2.4× (LSTM) to 10× (S4D medium).** This is
  direct evidence that exposure bias / drift was the main error source.
- With noise, the 205-param S4D has the lowest mean among our models, beating the stock
  2,399-param LSTM of NTU2 (75.1 %) with 12× fewer parameters. The spread among our three
  models (61–68 %) is small next to per-material variation. **[preliminary]** With one seed
  this ordering is not established.
- Reference points (same metric and test): SiegenPaderborn 20.4 % (325 params), Cambridge
  37.0 % (1,182), Gatech 38.8 % (83), Hefei 9.2 % (6,564, winner). We are about 3× from the
  small-model frontier.

### 5.4 Noise-level sweep with multi-step stage, 2026-11-05 **[result, 1 seed]**

S4D small (205 params), one seed, σ ∈ {0.02, 0.05, 0.1}, each followed by stage 2 (K = 32,
section 4.3). Purpose: pick σ for the 3-seed run, and test stage 2. Source:
`results/sweep_noise/` (08:22–11:22).

Official sequence error (%):

| setting | A | B | C | D | E | **mean** | energy |
|---|---|---|---|---|---|---|---|
| σ 0.02 + stage 2 | 100.0 | 23.1 | 76.9 | 46.9 | 56.0 | 60.6 | 22.0 |
| σ 0.05 + stage 2 | 85.0 | 25.7 | 79.1 | 34.6 | 53.0 | 55.5 | 17.4 |
| **σ 0.1 + stage 2** | 83.7 | 24.0 | 51.7 | 38.5 | 46.0 | **48.8** | **12.3** |
| phase 2: σ 0.05, stage 1 only (5.3) | 85.0 | 51.5 | 79.1 | 36.2 | 53.0 | 61.0 | 17.0 |

Stage 2 was kept on 5 / 5 materials at σ 0.02, 2 / 5 at σ 0.05 (B, D) and 3 / 5 at σ 0.1
(C, D, E). Per-material keep decisions and validation numbers are in
`results/sweep_noise/README.md`.

Findings:

- **The multi-step stage improves the official score, shown in a controlled comparison.**
  At σ = 0.05 with the same seed as phase 2, the only difference is stage 2. Where stage 2
  was kept, the test score improved (B 51.5 → 25.7 %, D 36.2 → 34.6 %). Where it was not
  kept, scores are identical to phase 2 (A, C, E), which confirms the comparison is exact.
  Mean 61.0 → 55.5 %.
- **The keep-if-better-on-validation rule produced no test regression** in the controlled
  comparison.
- **More noise helped on average** (60.6 → 55.5 → 48.8 %), mostly through C (76.9 → 51.7 %)
  and E (56.0 → 46.0 %). σ = 0.1 is the largest value tried; the optimum may be higher.
  **[preliminary]** single seed.
- Multi-step training stabilizes the validation rollout. Material A, σ 0.02: within
  117–126 % over all 12 stage-2 epochs, against 123–435 % across stage-1 checkpoints. But
  stage 2 improves the selected checkpoint by only 3–14 % on validation. K = 32 is short
  next to the 900-step test horizon.
- **[caveat]** Validation does not always rank test outcomes. C at σ 0.02: 33.8 %
  validation, 76.9 % test.

**Decision:** σ = 0.1 + stage 2 for the 3-seed run. Chosen on validation (mean selected
validation p95 49.9 % vs 52.0 / 59.0 %), not on test; it is also best on test.

### 5.5 Three seeds per model at σ 0.1 + stage 2, 2026-11-05/06 **[result, 3 seeds]**

{S4D small 205, Dual-LSTM 771, S4D medium 1,001} × seeds {1, 2, 3}, setting from 5.4, same
split (seeds vary init and batch order). 45 runs, 11:31 → 00:22, including a ~1 h pause with
the lid closed. Source: `results/seeds3/`; launch script `scripts/runs/seeds3.sh`.

Official sequence error (%):

| model | params | seed 1 | seed 2 | seed 3 | **mean ± sd** | energy mean ± sd | rank / 35 |
|---|---|---|---|---|---|---|---|
| S4D medium | 1,001 | 49.0 | 46.8 | 56.6 | **50.8 ± 5.1** | 16.0 ± 0.8 | 19 |
| S4D small | 205 | 48.8 | 53.2 | 55.2 | **52.4 ± 3.3** | 19.6 ± 6.6 | 21 |
| Dual-LSTM | 771 | 69.4 | 57.7 | 64.8 | **64.0 ± 5.9** | 14.9 ± 2.5 | 24 |

Paired over the 15 (material, seed) pairs, exact two-sided sign-flip test:

| comparison | seed-mean difference | better on | p |
|---|---|---|---|
| S4D small − Dual-LSTM | −11.6 pts | 14 / 15 | 0.0011 |
| S4D medium − Dual-LSTM | −13.2 pts | 12 / 15 | 0.014 |
| S4D medium − S4D small | −1.6 pts | 11 / 15 | 0.61 |

Per-material means and spreads are in `results/seeds3/README.md`.

Findings:

- **RQ1 evidence: the S4D beats the matched-recipe LSTM baseline with fewer parameters.**
  The 205-param S4D is better than the 771-param Dual-LSTM on every seed (by 4.5–20.6 pts)
  and on 14 / 15 material–seed pairs (p = 0.001), under identical data, training, selection
  and scoring.
- **S4D size does not matter in this range:** 1,001 vs 205 params differ by 1.6 pts
  (p = 0.61).
- **[caveat] Energy error does not follow sequence error:** the LSTM has the lowest mean
  energy error (14.9 %) vs 16.0 / 19.6 % for the S4D models. The S4D advantage is on the
  waveform metric.
- **Position:** S4D medium 50.8 % ranks 19 / 35; S4D small 52.4 % ranks 21. Both are ahead of
  NTU2 (75.1 %, 2,399 params), Aalborg2 (59.5 %, 415,753) and ASU (54.1 %, 18,337). The
  small-model frontier is still about 2.5× better: SiegenPaderborn 20.4 % (325 params),
  Cambridge 37.0 % (1,182), Gatech 38.8 % (83).
- **Material A** (105 training sequences, 98 in our training split) is the weak point for every model (92–102 %) and
  the noisiest across seeds.
- **[caveat] Single-seed numbers overstated the S4D:** the sweep's 48.8 % for S4D small was
  its best seed; the 3-seed mean is 52.4 %. Seed spread (sd 3–6 pts) is as large as the
  gains between the sweep settings in 5.4, so those σ differences are not established.

Progress of the S4D small mean across the day: 257.7 % (5.2) → 61.0 % (5.3, noise) →
52.4 ± 3.3 % (5.5, noise 0.1 + multi-step, 3 seeds).

### 5.6 Within-sequence error vs horizon (diagnosis of 5.5), 2026-11-06 **[result]**

The literature-review team (reviewer-teams) proposed this analysis, and it was reproduced three
times: by reviewer-teams, the lead and winner-others. No new training. It re-reads the 45
prediction files from 5.5 and the 14 teams' official submissions. Method and full tables:
`results/drift/README.md`; code `src/experiments/drift_analysis.py`.

Why it was needed: the official w100 / w500 / w900 blocks are **disjoint sequences**, so flat
block scores (ours and the top teams') say nothing about how one forecast evolves. On the w100
block (A, B, D, E), p95 of RMS(err) over each 100-step window / RMS(H_meas) over the predicted
region:

| source | step 1 | steps 1–10 | window 1 | window 9 | added |
|---|---|---|---|---|---|
| Hefei | 6.8 | 5.9 | 6.8 | 11.2 | +4.4 |
| SiegenPaderborn | 4.7 | 8.4 | 10.5 | 24.6 | +14.0 |
| Tianjin (closest to our scheme) | 16.7 | 16.0 | 17.2 | 34.5 | +17.4 |
| **S4D-205 (seed mean)** | **17.8** | **31.8** | **37.7** | **61.2** | **+23.4** |
| **S4D-1,001 (seed mean)** | **15.7** | **31.1** | **34.0** | **72.4** | **+38.4** |
| **Dual-LSTM 771 (seed mean)** | **17.8** | **40.5** | **46.0** | **67.6** | **+21.6** |

Findings:

- **One-step error is not the gap:** our first predicted step matches Tianjin's.
- **Our error doubles within ~10 fed-back steps; Tianjin's does not.** 41–61 % of our window-9
  gap to Hefei is present by step 10. The rest accrues later: we add 22–38 points, at or above
  the closed-loop / AR teams and far above the non-AR teams (+2 to +5).
- **[inferred]** Fast early compounding of fed-back errors (exposure bias) is a main error
  source, alongside long-horizon accumulation. Neither H-history noise (5.3) nor the K = 32
  stage (5.4; kept in 34 / 45 runs of 5.5) prevented it. The Tianjin contrast is a single
  comparison: Tianjin also differs in architecture, loss and augmentation.
- **The S4D's advantage over the LSTM is mainly early** (window 1: 34–38 vs 46 %). By window 9,
  S4D-205 leads by about 6 points and S4D-1,001 is behind, driven by seed 3 (107 %).
- This analysis replaces the earlier reading that "the top teams show no drift", which compared
  disjoint blocks. Within the same sequences, every top-10 team's error grows over the forecast
  (1.15–3.7×), least for the non-autoregressive teams.

**Implication:** the top-priority change is to train as we infer: either a non-autoregressive
whole-sequence S4D, or closed-loop training over a longer horizon, possibly up-weighting the
first ~10 steps. Studying Tianjin's training is the contrast case
(`docs/LITERATURE_REVIEW.md` §9).

### 5.7 Diagnostics of the compounding mechanism, 2026-11-09 **[result]**

No new training: re-rolled saved checkpoints and re-read saved predictions from 5.2–5.5. Code
`src/experiments/diagnostics.py`; tables and CSVs in `results/diagnostics/README.md`. Metric as
in 5.6 (w100 block, A/B/D/E, p95).

**D1, stage 1 vs stage 2 (K = 32), both checkpoints of every seeds3 run.** Steps 1–10, seed
means: S4D-205 32.3 → 31.8, S4D-1,001 31.6 → 30.3, LSTM 41.0 → 40.4. Window 9: S4D-205 88.4 → 58.6,
S4D-1,001 79.7 → 58.0, LSTM 72.5 → 67.1. **The multi-step stage does not change early compounding;
it cuts late accumulation.**

Selection: stage 1 was kept in 11 / 45 runs, and in 7 of those stage 2 scored better on test (worst:
S4D-1,001 seed 3 B, 50.6 % kept vs 24.6 %). Mean official A–E score with "always stage 2":
S4D-205 52.2, S4D-1,001 48.9, LSTM 63.1, against 52.4 / 50.8 / 64.0 as kept.
**[caveat]** Test-set diagnosis of the rule only. The reported 5.5 numbers stay as they are, and
the rule is changed going forward (decision below).

**D2, noise (saved predictions).** Step-1 p95: σ 0 → 0.05 → 0.1 + stage 2 = S4D-205 11.9 → 12.9 →
17.5; S4D-1,001 9.6 → 10.0 → 15.6; LSTM 12.4 → 15.4 → 18.9. Without noise the first step beats
Tianjin (16.7 %), but the rollout explodes (window 9 up to 1,135 %). **Noise trades one-step
accuracy for stability**, and it reduces steps 1–10 much less than it reduces later windows.

**D3, use of fed-back H (kept stage-2 checkpoints, real test windows).**

- Finite-difference loop gain: shift the whole H window by ε and the next prediction moves by
  **0.93 ε** for all three models (0.83–0.98 over 36 runs). The last H value alone carries
  0.27–0.39 ε.
- Closed-loop offset decay: start a rollout with the history offset by 0.5 sd; the fraction
  retained after 100 steps is LSTM 0.26, S4D-205 0.51, S4D-1,001 0.60 (0.06 / 0.20 / 0.28
  after 300 steps).
- Across runs, gradient sensitivity does not predict the size of the early doubling (Spearman
  −0.29 to +0.48 within each architecture, n = 12).

Findings:

- **The compounding mechanism is a near-unit feedback gain on fed-back H with slow offset decay**
  [measured]. The models integrate fed-back H rather than re-deriving H from B. The S4D models
  carry offsets longest.
- This strengthens the case for a non-autoregressive model (no feedback path), which also needs
  no H noise, so it could keep the noise-free 9.6–12.4 % step-1 accuracy [inferred].
- Anchoring H (fewer fed-back values) and a loss that rewards correcting toward the B-driven value
  attack the same gain; they are fallbacks if staying autoregressive.

### 5.8 Whole-sequence S4D, 3 seeds, 2026-12-08 **[result, 3 seeds]**

Change from 5.5: the model (`s4d_seq`, section 4.2) and its training (section 4.3). Nothing is
rolled out and no H noise is added. Launch script `scripts/runs/seq3.sh`, code commit `5238461`,
output `results/seq_AtoE/`.

Pilot (Material D, seed 1, 40 epochs, not part of the result): official seq S4D-seq-205 51.8 %,
S4D-seq-1,017 **33.1 %** (energy 8.5 %), against 35.6 / 30.6 % for the 5.5 step models (seed
means). Validation was still falling at epoch 40, so the full run uses 200 epochs. On MPS one
epoch of 8,192 segments takes about 0.9 s (205) and 2.7 s (1,017).

**Material C test segments are a different distribution from random training segments** (extends the §2 caveat)
[measured]. A first launch (seed 1, S4D-seq-205, archived in `~/magnet-data/runs/seq_AtoE_v1/`)
scored A 45.1, B 29.2, D 42.3, E 34.2, but C **83.0 %** with validation at 38.2 %. That gap pointed
at the validation segments, not the model:

| | \|H(1)\| / max\|H\| | \|B(1)\| / max\|B\| | ramp: max\|B\| last 300 / first 50 steps |
|---|---|---|---|
| C test (1,116 segments) | **0.000** (all \|H(1)\| ≤ 0.21 A/m) | 0.066 | **2.64** |
| C training, random starts | 0.39 | 0.41 | 1.38 |
| C training, starts at H zero crossings | 0.002 | 0.054 | 2.66 |
| A / B / D / E test | 0.35–0.47 | 0.43–0.53 | 1.31–1.40 |

Every C test segment starts at a zero crossing of H, and the excitation amplitude grows about
2.6× over the segment. Random training starts have neither property. Segments that start at a
zero crossing match both, including the ramp (median over a sample of 1,601 training sequences).
The errors on C were mostly an offset that the model never corrected: median |bias| was 11–13 % of
RMS(H) over every part of the segment, with correlation 0.98–0.99 to the true shape after step 10.
That offset correlated 0.93 with B(1)/max|B|.

Fix (`seq_eval.is_zero_start`, commit `167e729`): if a test set has a 1-step warm-up with
H(1) = 0 (true only for C, and read from the test inputs, not the ground truth), training and
validation segments start at zero crossings of H, and the known H(1) is set to 0 as in the test.
Same model and seed: C **83.0 → 58.5 %** (validation 48.3 %; the zero-crossing validation set is
harder than the random one and closer to test). The 5.5 step models also use random C windows,
so they carry the same mismatch [inferred]. The full run trains A, B, D, E first, then C.

**Result** (30 runs, 11:25 → 15:34, `results/seq_AtoE/README.md`; official A–E test):

| model | params | seeds 1 / 2 / 3 | **seq mean ± sd** | energy | rank / 37 | A | B | C | D | E |
|---|---|---|---|---|---|---|---|---|---|---|
| Whole-seq. S4D medium | 1,017 | 23.2 / 23.7 / 23.6 | **23.5 ± 0.3** | 5.1 ± 0.2 | **8** | 32.0 | 19.2 | 17.6 | 25.4 | 23.2 |
| Whole-seq. S4D small | 205 | 41.8 / 35.5 / 37.8 | **38.4 ± 3.2** | 10.1 ± 0.6 | 16 | 45.8 | 29.1 | 35.9 | 41.3 | 39.9 |
| S4D medium, step (5.5) | 1,001 | 49.0 / 46.8 / 56.6 | 50.8 ± 5.1 | 16.0 ± 0.8 | 21 | 99.0 | 31.6 | 47.2 | 30.6 | 45.7 |
| S4D small, step (5.5) | 205 | 48.8 / 53.2 / 55.2 | 52.4 ± 3.3 | 19.6 ± 6.6 | 23 | 91.6 | 24.4 | 57.3 | 35.6 | 53.3 |

Paired over 5 materials × 3 seeds (exact sign-flip test): medium −27.3 pts vs its step
counterpart (15 / 15 pairs, p = 0.0001); small −14.0 pts (8 / 15, p = 0.030); medium vs small
−14.9 pts (15 / 15, p = 0.0001). Energy: −10.8 and −9.5 pts.

Within-sequence (`results/drift/`, w100 block of A/B/D/E, p95, seed means):

| | step 1 | steps 1–10 | window 1 | window 9 | added over forecast |
|---|---|---|---|---|---|
| Whole-seq. S4D medium | 41.2 | 31.9 | 26.3 | 30.1 | +3.9 |
| Whole-seq. S4D small | 53.3 | 50.3 | 44.4 | 42.0 | −2.4 |
| S4D medium, step | 15.7 | 31.1 | 34.0 | 72.4 | +38.4 |

By official block (w100 / w500 / w900, mean over A/B/D/E): medium 27.8 / 21.8 / 25.3, small
42.2 / 34.6 / 40.2, step medium 56.8 / 49.1 / 49.3.

Findings:

- **Removing the feedback path halves the error at ~1k parameters** (50.8 → 23.5 %), with a
  17× smaller seed spread (sd 5.1 → 0.3) [measured]. That moves the model from rank 21 to 8 of
  37, between XJTU1 (22.5 %, 1.35 M params) and Sydney (24.6 %, 4,777). Under 10k params only
  Hefei (9.2 %, 6,564) and SiegenPaderborn (20.4 %, 325) are ahead.
- **The 5.6–5.7 diagnosis is confirmed by intervention** [measured]: the step models' error
  grew +22 to +38 pts along the forecast through fed-back H. Without feedback it grows −2.4 to
  +3.9 pts, the range of the non-AR teams (+2.2 to +5.4).
- **Size now pays** (RQ1): 205 → 1,017 params cuts 14.9 pts on every pair. The step models
  showed no size effect (−1.6, p = 0.61), because compounding dominated their error.
- **Material A is no longer an outlier** (99.0 → 32.0 %, medium). The step models' A failure
  was a rollout failure, not only a small-data failure [inferred from the size of the change].
- **The remaining weak point is the handover** [measured]: step-1 error 41 % vs 16 % for the
  step model. The state has to carry the last known H across the boundary. Ablation in 5.9.
- **Small model on C is seed-unstable:** 58.5 / 22.6 / 26.5 %. Seed 1's validation stalled near
  50 % and never made the drop to ~25 % that seeds 2 and 3 made around epoch 70. Medium is
  stable on C (17.4–18.0 %, the best of our C results; the C leaders reach 12–17 %).
- Compute: 4.1 h of training for 30 runs (small 2.4–6.5 min, medium 6.6–12 min per material).
  One medium run (seed 3, A) took 53 min while the Mac was busy; its result is in line.

**Note added 2026-12-09: third size.** S4D-seq-l (d_model 16, 3 layers, state 16, 3,649 params),
same recipe, 3 seeds (`scripts/runs/seq3_l.sh`): A 20.7, B 12.7, C 15.9, D 16.8, E 15.5; mean
**16.31 ± 0.49 %** (seeds 15.74 / 16.62 / 16.57), energy 3.66 ± 0.10 %. Better than 1,017 params on
15 / 15 pairs (−7.2 pts, p = 6e-5). Among the 32 teams this would place 4th, behind Hefei,
Fuzhou and Southeast1 (6.6k–63k params) and ahead of SiegenPaderborn (325). Size curve
38.4 → 23.5 → 16.3 % for 205 → 1,017 → 3,649 params, no sign of saturation. The matched GRU-P
comparison is in 5.11. `results/seq_AtoE/README.md` addendum.

### 5.9 Ablation: held last-known-H input, 2026-12-08 **[result, 1 seed]**

Change from 5.8: after the warm-up the H input channel holds the last known value instead of 0
(`--h-input hold`). Same parameter count, recipe and seed 1; A, B, D, E only (for C both inputs
are identical). `results/seq_hold/README.md`, launch `scripts/runs/seq_hold.sh`, code `10ca3d1`.

| model | A | B | D | E | mean | Δ vs masked (5.8, seed 1) |
|---|---|---|---|---|---|---|
| S4D-seq-205, hold | 46.78 | 29.52 | 44.99 | 39.53 | 40.20 | +2.53 |
| S4D-seq-1,017, hold | 34.47 | 22.65 | 26.67 | 25.62 | 27.35 | +2.87 |

Hold is worse on 8 / 8 material–size pairs (sign test p = 0.008), including at step 1 (w100, p95:
1,017 params 39.2 → 42.3 %; 205 params 56.1 → 58.8 %) and most at the end (29.6 → 36.0 %).

Offset diagnostic (add 0.2 sd to the whole known prefix, median response / ε at k steps after
the boundary, mean over A/B/D/E): masked 1,017 = 0.49 / 0.60 / 0.44 / 0.15 / 0.08 at steps
1 / 10 / 100 / 500 / 900; hold 1,017 = 0.33 / 0.41 / 0.36 / 0.19 / 0.15. 205-param: masked
0.33 → 0.01, hold 0.14 flat.

Findings:

- **The handover weakness is under-use of the known H** [measured]: H is continuous, yet the
  prediction at step 1 moves only 0.33–0.49 per unit of offset in the known prefix. The step
  models had the opposite problem (0.93 on fed-back H, 5.7).
- **Holding the value does not fix it** [measured]: the hold models use the anchor less at the
  boundary and keep a constant fraction of it to step 900, a stale value that never expires.
- The direct fixes are an explicit anchor at the boundary with decay the model controls, offset
  calibration of the prediction to the last known H (Southeast1; LITERATURE_REVIEW §9 item 6), or a
  loss weight on the first steps [inferred, not run].
- **Post-hoc offset calibration does not apply to this model** [measured, seed-1 1,017-param
  checkpoints, no training]. Shifting the prediction by d = H(w) − Ĥ(w) at the last known step,
  decaying as exp(−k/τ), raised the official error on every material: A 31.6 → 35.2 / 52.2 /
  83.1 % for τ = 10 / 50 / 200 steps, and D 23.6 → 48.4 % at τ = 10. The reason is that the loss
  covers only the predicted region, so the model's outputs inside the warm-up are never trained
  and d is not a usable error estimate. Calibration would need a loss on the warm-up outputs
  too. Code in this entry's session only, not committed as a module.
- **The handover is not where most of the remaining error is** [measured, oracle, 3 seeds, no
  training]. Replacing the first k predicted steps with the truth and re-scoring gives, for the
  1,017-param model, 23.49 → 22.95 (k = 10) → 22.34 % (k = 25); for 205 params 38.39 → 37.60 →
  36.33 %. k = 100 looks larger (15.70 %) only because the w900 block has exactly 100 predicted
  steps and drops to 0. Excluding that, w100 goes 27.76 → 26.17 and w500 21.78 → 19.92 (A/B/D/E).
  So a perfect handover would gain about 1–2 points. The rest of the gap to SiegenPaderborn
  (20.4 %) and Hefei (9.2 %) is spread along the forecast; the next lever is not the boundary.

### 5.10 RQ2: train on the 10 known materials, test on A–E, 2026-12-08 **[result, 3 seeds]**

The challenge's own transfer setting. One whole-sequence S4D-1,017 trained on the ten known
materials pooled (training splits, ≤ 300 sequences per frequency bucket, 20,037 sequences; 25 % of
each batch C-style zero-crossing segments; shared normalization; 300 epochs; selection on 700
source-validation segments; best epochs 240 / 250 / 270, validation 53.6 / 54.8 / 53.2 %), then
scored on the official A–E test. Per target: `zero_shot`; `scratch_10` and `finetune_10` on the
same 10 target sequences, drawn per seed (50 epochs, final weights, no selection);
`finetune_all` on the whole target split (100 epochs, lr 1e-3, 5.8 selection). In-domain
reference = 5.8. `results/rq2_seq/README.md`, driver `src/experiments/rq2_seq.py` (commit
`f6a9285`), launch `scripts/runs/rq2_seq.sh`, 16:06 → 19:29.

| condition | A | B | C | D | E | mean seq ± sd | mean energy |
|---|---|---|---|---|---|---|---|
| zero-shot | 102.8 | 35.8 | 66.2 | 61.8 | 49.5 | 63.2 ± 5.3 | 24.1 |
| scratch, 10 seqs | 64.0 | 33.6 | 57.8 | 50.7 | 48.1 | 50.8 ± 3.9 | 16.4 |
| fine-tune, 10 seqs | 42.4 | 19.6 | 31.8 | 34.1 | 32.5 | 32.1 ± 1.4 | 10.0 |
| fine-tune, all | 32.7 | 17.9 | 18.6 | 27.7 | 24.4 | 24.3 ± 0.6 | 6.8 |
| in-domain (5.8) | 32.0 | 19.2 | 17.6 | 25.4 | 23.2 | 23.5 ± 0.3 | 5.1 |

Paired over 15 material–seed pairs (exact sign-flip): fine-tune-10 − scratch-10 **−18.8 pts,
15 / 15, p = 6e-5**; fine-tune-all − in-domain +0.8 pts, 4 / 15, p = 0.14; fine-tune-10 − in-domain
+8.6, 1 / 15; zero-shot − scratch-10 +12.4, 2 / 15.

Findings:

- **Zero-shot transfer is poor** (63.2 ± 5.3 %, rank ~22 of 33) and worse than 10 target
  sequences from scratch. A is worst and seed-unstable (92.4 / 128.7 / 87.4 %), B best (35.8 %).
  A shares the 3C family with two known materials, so family alone does not predict transfer.
- **The pooled model is a strong few-shot prior** [measured]: from the same 10 sequences and
  budget, fine-tuning beats scratch on 15 / 15 pairs (−14.0 to −25.9 per material) and closes
  59–98 % of the scratch-to-in-domain gap. On B, 10 sequences come within 0.4 pts of 6,002.
- **With all target data, pretraining does not help** (+0.8 pts, n.s.; better on every seed
  only for B). The data-poor Material A does not benefit (+0.7).
- Caveats: k = 10 only; the fine-tune recipe was not tuned; the 10-sequence conditions keep
  final weights because 10 sequences leave nothing to validate on; no material identity input.

### 5.11 Size-matched GRU-P baseline in the whole-sequence harness, 2026-12-08 **[result, 3 seeds]**

`src/models/gru_seq.py`: SiegenPaderborn-style GRU-P (LITERATURE_REVIEW §9 item 8). H is hidden
unit 0, the warm-up is injected into that unit at every known step, inputs are B, ΔB, Δ²B and T,
no H input, no head. Hidden 16 = 1,056 params (S4D-seq 1,017). Same driver, segments, loss,
budget, selection and split as 5.8 (`seq_eval --arch gru_seq`); CPU, 2 threads (the step loop
is 3× faster there than on MPS). Seed 1. Launch `scripts/runs/gru_seq.sh`.

**v1 (H in sd units in unit 0), stopped after A and B** (`results/gru_seq_zscore/`): A 35.71 %
(S4D-seq seed 1: 31.59), B **45.19 %** (18.95); 49 and 32 min per material. The GRU state is
bounded by 1, so the prediction could not exceed 1 sd of H. On the late forecast (≥ 200 steps
after the warm-up) 0.6 % (A) and 3.2 % (B) of GRU predictions exceed 1 sd, against 9.2 % / 21.3 %
of the measured H and 8.1 % / 21.0 % of the S4D's predictions. On B sequences whose peak exceeds
2 sd, the GRU's median error is 6.4× the S4D's (4,094 vs 641 %, per-sequence RMS error / RMS
over the whole sequence, not the official p95). SiegenPaderborn max-abs normalize H for exactly
this reason. That v1 comparison is therefore not a fair baseline and is not reported as one.

**v2:** H is carried as H / max|H_train| (normalized units; A 11.2, B 13.1, C 13.9, D 6.1,
E 31.3). `h_scale` is a constant, not a parameter. A test checks it only rescales H in and out.
Commit `669da3b`. Seed 1 ran 19:11 → 22:02 (`results/gru_seq/README.md`).

| model | params | A | B | C | D | E | mean | energy |
|---|---|---|---|---|---|---|---|---|
| GRU-P v2, seed 1 | 1,056 | 26.57 | 17.51 | 17.12 | 15.36 | 17.92 | **18.90** | 3.69 |
| S4D-seq, seed 1 (5.8) | 1,017 | 31.59 | 18.95 | 18.01 | 23.59 | 23.80 | 23.19 | 4.98 |

Minutes per material: 29.8 / 31.9 / 33.3 / 36.7 / 38.6 (CPU, 2 threads, machine shared from
20:49). GRU seeds 2 and 3 on A: 22.24 / 23.66 %.

- **At matched size the GRU-P beats the whole-sequence S4D** [measured]: −5.1 pts, better on 9 / 9
  material–seed pairs (5 with seed 1, plus A for seeds 2–3), on every material (A −7.8, B −2.3,
  C −0.9, D −8.2, E −5.9). Its 18.9 % would rank 5th of 33 and is below SiegenPaderborn's own
  20.4 % (325 params, different pipeline).
- **The difference is mainly the handover** [measured]: under the 5.9 offset test the GRU's first
  prediction carries 0.95 of a prefix offset (S4D 0.49); its step-1 error is 12.6 vs 39.2 % (w100,
  A/B/D/E, p95). It also stays ahead late (801–900: 21.5 vs 29.6 %).
- **Consequence for the claims** [inferred]: the 5.8 gain comes from the whole-sequence,
  no-feedback formulation, not from the S4D layer. At ~1k params a state-injected GRU trained the
  same way is better. The S4D keeps a compute advantage (one FFT pass) and scales (5.8 addendum).

**Update 2026-12-09, seeds 2–3 and the large GRU.** GRU-P 1,056, 3 seeds: 18.90 / 18.19 / 18.67,
**18.58 ± 0.36 %** (energy 4.93 ± 1.21). Against S4D-seq-1,017 over 15 pairs: **−4.9 pts, better on
13 / 15** (p = 4e-4). C is the exception (+0.3 pts, S4D slightly better). GRU-P large (hidden 32,
3,648 params), seed 1: A 18.76, B 13.01, C 16.07, D 11.45, E 14.02, mean **14.66 %**, against
S4D-seq-l 16.31 ± 0.49: −1.1 pts on 5 pairs, better on 3 / 5 (B and C go to the S4D), p = 0.38.
GRU per-material minutes (CPU, shared): hidden 16 about 34–41, hidden 32 about 34–59.

- At ~1k params the GRU-P advantage holds over 3 seeds [measured].
- At ~3.6k params the gap narrows to about 1 pt and is not established (one GRU seed) [measured].
  GRU-P large seeds 2–3 running from 2026-12-09.

**Note added 2026-12-10: large GRU, 3 seeds.** GRU-P l (hidden 32, 3,648 params) seeds 1 / 2 / 3:
14.66 / 14.70 / 14.59, **14.65 ± 0.06 %** (energy 3.36 ± 0.26). Per material A 18.6, B 12.5, C 16.0,
D 11.8, E 14.3. Against S4D-seq-l (16.31 ± 0.49) over 15 pairs: **−1.7 pts, better on 11 / 15,
p = 0.006** (A −2.1, B −0.1, C +0.2, D −5.1, E −1.2). GRU-P l − GRU-P m −3.9 pts, 15 / 15.

- **At matched size the GRU-P is better at both ~1k and ~3.6k** [measured, 3 seeds each]. The gap
  narrows with size (4.9 → 1.7 pts); at ~3.6k it is concentrated on D, and B and C are level.
- Both families improve with size on every pair, and both large models would place 4th among
  the 32 teams (GRU 14.65, S4D 16.31; Southeast1 14.51 at 22k params is 3rd).

**Anchored-output S4D (`--anchor`, 1,018 params, 3 seeds, A/B/D/E), 2026-12-09:** the GRU's
boundary mechanism given to the S4D. A/B/D/E means 25.13 / 23.61 / 24.97 vs 24.48 / 25.23 / 25.15
without it: −0.4 pts, better on 5 / 12 pairs. **No effect** [measured]. The GRU's advantage at ~1k
is not its handover alone (`results/seq_anchor/`).

## 6. Decisions log

| date | decision | reason |
|---|---|---|
| 11-02 | Mirror the upstream rollout and metrics exactly before any new model | comparability; the reproduction gate proves correctness |
| 11-02 | Report both metric families; headline the official one | tutorial-3 is verifiable against printed numbers; only the official one is leaderboard-comparable |
| 11-03 | Retrain the 771-param baseline instead of using the pretest weights | no published normalization for those weights |
| 11-03 | Keep team submissions in the repo (LFS) | they let us verify our scorer exactly against the leaderboard |
| 11-04 | Keep the 23 GB database out of git; pack per machine | exceeds the free LFS quota; packing is lossless and 4× smaller |
| 11-05 | Evaluate on the official A–E test, not pretest | pretest segments overlap the training sequences |
| 11-05 | Select checkpoints by validation rollout error, not next-step loss | next-step loss does not predict rollout quality (5.2) |
| 11-05 | Add H-history noise (phase 2), then multi-step training | phase 1 showed drift dominates |
| 11-05 | Keep stage 2 only if it beats stage 1 on validation | guard against a regression from the extra stage |
| 11-05 | σ = 0.1 + stage 2 for the 3-seed run | lowest validation error in the sweep (5.4); chosen without using test scores |
| 11-06 | Literature review by a 6-agent team, every notes file independently fact-checked | `docs/LITERATURE_REVIEW.md`; notes and the 300+-row check log in `docs/lit_notes/` |
| 11-06 | Diagnose by within-sequence windows, not by warm-up blocks | blocks are disjoint sequences (5.6) |
| 11-06 | Next priority: train as we infer (non-AR or long closed-loop) | 5.6: early compounding plus long-horizon accumulation; cross-team pattern |
| 11-09 | Always keep the multi-step stage; drop keep-if-better-on-validation | 5.7: it never hurt steps 1–10, and the 200-segment validation set mis-chose 7 of 11 times |
| 11-09 | Non-AR S4D first, with no H noise | 5.7: loop gain 0.93 and slow offset decay are the mechanism; noise costs step-1 accuracy |
| 12-08 | Train the non-AR model on the official per-sequence metric (squared), with the test set's warm-ups, and select on 500 validation segments with the official aggregation | train as scored; 200 segments mis-chose in 5.7 |
| 12-08 | Material C: train and validate on segments that start at zero crossings of H, with H(1) set to 0 | 5.8: every C test segment starts there; validation 38 % vs test 83 % with random segments |
| 12-08 | Keep `h_input = masked`; drop the held-H input | 5.9: worse on 8 / 8 pairs, at the boundary and at the end |
| 12-08 | RQ2 as pooled-then-fine-tune on the challenge's own split (10 known → A–E), k = 10 and all | the five test materials are the unseen materials; k = 10 is a few-shot case with a matched scratch baseline |
| 12-08 | Report the GRU-P result as a negative result for the S4D layer at ~1k params; run GRU seeds 2–3 and a 3,648-param GRU before final claims | 5.11: GRU-P beats S4D-seq on 9 / 9 pairs under the identical recipe |
| 12-10 | Final RQ1 framing: the whole-sequence formulation is the contribution; the S4D layer is competitive and scales but a matched GRU-P is better at both sizes tested | 5.11: −4.9 pts at ~1k, −1.7 pts at ~3.6k, 3 seeds each |
| 12-08 | Stay on the Mac's MPS GPU rather than a cloud GPU | the non-AR model trains in ~3–9 min per material, so a T4 would save little; Modal or Colab remain options for larger sweeps |

## 7. Open caveats for the paper

- Seed variance is now measured for two settings (5.5: sd 3–6 pts; 5.8: sd 0.3 / 3.2 pts). The sweep
  (5.4) and phases 1–2 are single-seed, so differences smaller than ~6 pts there are not
  established.
- Only one training recipe per model family, not tuned (no lr, epochs, window or segment
  budget sweep). The 5.8 recipe was set from a 40-epoch pilot on D only.
- The 5.8 C fix (zero-crossing segments) uses a property of the C test inputs (1-step
  warm-up with H(1) = 0) and of the C test distribution measured on the ground truth (all
  segments start at an H zero crossing; |H(1)| ≤ 0.21 A/m). The organizers' description
  ("no past H") implies the same start. The paper must state that this was measured on the
  test set, since it informed a training choice.
- Model selection uses 200 validation segments; selected-checkpoint transfer to test is
  inconsistent (5.2).
- Pretest overlap means known-material results need a held-out split we construct ourselves
  (`src.experiments.cross_material` builds one by sequence) for RQ2.
- Material A has 105 training sequences (98 in our training split); its results carry the largest uncertainty.
- Compute is a laptop GPU; the planned cluster runs may change the time budget per model.

## 8. Reproducing

```bash
scripts/setup_env.sh && source ~/.venvs/magnet-ssm/bin/activate
scripts/fetch_reference.sh
python -m src.pack_data --src ~/magnet-data/"MagNetX Database" --out data/packed
python -m pytest -q                                  # 78 tests
python -m src.evaluate --reference tutorial3         # reproduction gate
python -m src.score_submission --team Hefei          # leaderboard scorer check
# phase 2 (section 5.3):
python -m src.experiments.final_eval --models official_lstm ssm_s ssm_m \
  --epochs 80 --decay-epoch 25 --batch-size 2048 --max-windows 500000 \
  --rollout-val --rollout-val-every 5 --h-noise 0.05 --device mps --out results/final_AtoE_hnoise
```

Exact commands for every run are in `scripts/runs/*.sh` (copies of the launch scripts) and in
each run's `config.json` (stored with its checkpoint under `results/<run>/models/`).

## 9. Keeping this log current

Append an entry to section 5 for every experiment that runs on real data: date, the exact
change from the previous run, a results table with the official scores, the source folder
and commit, and the observations that follow from the numbers. Add a row to section 6 for
every design decision, and to section 7 for every new caveat.
