#!/bin/zsh
# Size-matched GRU baseline (LITERATURE_REVIEW §9 item 8), 2026-12-08: SiegenPaderborn-style
# GRU-P (H = hidden unit 0, warm-up by state injection, inputs B/dB/d2B/T) at 1,056 params,
# trained and selected exactly like the whole-sequence S4D in 5.8 (same segments, loss,
# budget, validation, split). CPU, 2 threads: the step loop is 3x faster there than on MPS.
# v2 (19:15): H carried in unit 0 as H / max|H_train| (max-abs, as SiegenPaderborn). The v1
# run (H in sd units) saturated at |H| = 1 sd; its A/B results are in results/gru_seq_zscore/.
cd "/Users/agarwalh1/Library/CloudStorage/OneDrive-Leidos-LeidosCorpUS/Desktop/CMSC798" || exit 1
echo "start $(date '+%H:%M')"
~/.venvs/magnet-ssm/bin/python -u -m src.experiments.seq_eval --arch gru_seq \
  --sizes m --seeds 1 --epochs 200 --segments-per-epoch 8192 --batch-size 128 \
  --lr 3e-3 --val-every 5 --val-segments 500 \
  --device cpu --threads 2 --out results/gru_seq --runs ~/magnet-data/runs/gru_seq
echo "done $(date '+%H:%M')"
