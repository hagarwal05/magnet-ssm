# Ablation: anchored output for the whole-sequence S4D (2026-12-09, MPS, 3 seeds)

The GRU-P baseline (`results/gru_seq/`) beats the whole-sequence S4D at ~1k params, and its
first prediction carries 0.95 of a prefix offset against 0.49 for the S4D (RESEARCH_LOG 5.11).
This tests whether giving the S4D the same start closes the gap. `--anchor`
(`src/models/s4d_seq.py`) adds the last known H to the output, decaying as exp(−k / τ) over the
k steps after the warm-up, with one learned τ (initial 50 steps). 1,018 params. The exact 5.8
recipe otherwise. A, B, D, E only: for C the known value is H(1) = 0, so the anchor is zero and
the model is the 5.8 one. Launch `scripts/runs/seq_anchor.sh`, 23:30 → 00:57.

## Official sequence error (%)

| seed | A | B | D | E | mean | 5.8 without anchor (same seed) |
|---|---|---|---|---|---|---|
| 1 | 31.98 | 19.06 | 24.67 | 24.82 | 25.13 | 24.48 |
| 2 | 29.98 | 19.53 | 23.77 | 21.15 | 23.61 | 25.23 |
| 3 | 30.33 | 21.98 | 25.24 | 22.31 | 24.97 | 25.15 |

Anchored − not anchored: **−0.4 pts, better on 5 / 12 material–seed pairs.** No effect.

## Reading

- An explicit anchor at the boundary does not make the S4D a GRU-P. The GRU's advantage at
  ~1k params (−4.9 pts) is not its handover alone. With the 5.9 oracle (a perfect first 25
  steps gains 1–2 pts) this fits: most of the remaining S4D error is spread along the forecast.
- What else differs between the two [inferred, not tested]: the GRU's output is its state (no
  readout head), its nonlinearity acts on the state at every step, and it never sees H as an
  input.
