#!/bin/zsh
# RQ1 size curve (2026-12-08): whole-sequence S4D at a third size, d_model 16, 3 layers, state
# 16 = 3,649 params, with exactly the 5.8 recipe (same segments, loss, budget, selection, split),
# 3 seeds. Writes into results/seq_AtoE next to the 205 and 1,017 rows (resumable table).
cd "/Users/agarwalh1/Library/CloudStorage/OneDrive-Leidos-LeidosCorpUS/Desktop/CMSC798" || exit 1
echo "start $(date '+%H:%M')"
~/.venvs/magnet-ssm/bin/python -u -m src.experiments.seq_eval \
  --sizes l --seeds 1 2 3 --epochs 200 --segments-per-epoch 8192 --batch-size 128 \
  --lr 3e-3 --val-every 5 --val-segments 500 \
  --device mps --out results/seq_AtoE --runs ~/magnet-data/runs/seq_AtoE
echo "done $(date '+%H:%M')"
