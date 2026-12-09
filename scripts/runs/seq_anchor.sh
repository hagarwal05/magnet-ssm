#!/bin/zsh
# 5.12 (2026-12-08): whole-sequence S4D-1,017 with an anchored output (--anchor: + H_last *
# exp(-k / tau), one learned tau, 1,018 params), the GRU-P's boundary mechanism, otherwise the
# exact 5.8 recipe. 3 seeds, A B D E (for C the anchor is H(1) = 0, so the model is the 5.8 one).
# Queued after the size-l run so the GPU is not shared.
cd "/Users/agarwalh1/Library/CloudStorage/OneDrive-Leidos-LeidosCorpUS/Desktop/CMSC798" || exit 1
echo "start $(date '+%H:%M')"
~/.venvs/magnet-ssm/bin/python -u -m src.experiments.seq_eval --anchor --tag _anchor \
  --sizes m --seeds 1 2 3 --materials A B D E --epochs 200 --segments-per-epoch 8192 --batch-size 128 \
  --lr 3e-3 --val-every 5 --val-segments 500 \
  --device mps --out results/seq_anchor --runs ~/magnet-data/runs/seq_anchor
echo "done $(date '+%H:%M')"
