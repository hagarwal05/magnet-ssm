#!/bin/zsh
# Step 2 of LITERATURE_REVIEW §9 (2026-12-08): non-autoregressive whole-sequence S4D
# (src/models/s4d_seq.py) at 205 and 1,017 params, 3 seeds, official A-E protocol.
# Trained on random 1,000-step segments with the test set's own warm-ups (C: 1 step),
# loss on the predicted region only, no H noise, no rollout. Same split (split-seed 1).
# Pilot (D, seed 1, 40 epochs): s 51.8 %, m 33.1 %; m took 1.8 min, still improving.
# Material C segments start at zero crossings of H, as its test segments do (RESEARCH_LOG 5.8).
# Launched as A B D E first, then this script again for C (finished rows are skipped).
cd "/Users/agarwalh1/Library/CloudStorage/OneDrive-Leidos-LeidosCorpUS/Desktop/CMSC798" || exit 1
echo "start $(date '+%H:%M')"
~/.venvs/magnet-ssm/bin/python -u -m src.experiments.seq_eval \
  --sizes s m --seeds 1 2 3 --epochs 200 --segments-per-epoch 8192 --batch-size 128 \
  --lr 3e-3 --val-every 5 --val-segments 500 \
  --device mps --out results/seq_AtoE --runs ~/magnet-data/runs/seq_AtoE
echo "done $(date '+%H:%M')"
