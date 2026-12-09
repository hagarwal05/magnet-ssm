#!/bin/zsh
# GRU-P baseline, more seeds and the large size (2026-12-08), same recipe as gru_seq.sh (v2,
# max-abs H). Usage: gru_seq_more.sh <size> <seed>; several run in parallel on the CPU, each
# with 2 threads, appending to results/gru_seq/seq_eval.csv (distinct seeds/sizes).
cd "/Users/agarwalh1/Library/CloudStorage/OneDrive-Leidos-LeidosCorpUS/Desktop/CMSC798" || exit 1
echo "start $(date '+%H:%M') size $1 seed $2"
~/.venvs/magnet-ssm/bin/python -u -m src.experiments.seq_eval --arch gru_seq \
  --sizes "$1" --seeds "$2" --epochs 200 --segments-per-epoch 8192 --batch-size 128 \
  --lr 3e-3 --val-every 5 --val-segments 500 \
  --device cpu --threads 2 --out results/gru_seq --runs ~/magnet-data/runs/gru_seq
echo "done $(date '+%H:%M')"
