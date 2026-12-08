#!/bin/zsh
# Ablation of 5.8 (2026-12-08): H channel after the warm-up holds the last known value
# instead of 0 (--h-input hold), seed 1, both sizes. A, B, D, E only: for C (1-step warm-up,
# H(1) = 0) both inputs are all-zero, so the model function is identical by construction.
cd "/Users/agarwalh1/Library/CloudStorage/OneDrive-Leidos-LeidosCorpUS/Desktop/CMSC798" || exit 1
echo "start $(date '+%H:%M')"
~/.venvs/magnet-ssm/bin/python -u -m src.experiments.seq_eval \
  --sizes s m --seeds 1 --materials A B D E --h-input hold --tag _hold \
  --epochs 200 --segments-per-epoch 8192 --batch-size 128 --lr 3e-3 --val-every 5 --val-segments 500 \
  --device mps --out results/seq_hold --runs ~/magnet-data/runs/seq_hold
echo "done $(date '+%H:%M')"
