#!/bin/zsh
# RQ2 (2026-12-08): whole-sequence S4D-1,017 trained on the 10 known materials pooled
# (300 sequences per frequency bucket, 25 % Material C-style segments), scored on the
# official A-E test: zero-shot, fine-tuned on 10 sequences / the whole target split, and
# from scratch on the same 10 sequences. In-domain reference = results/seq_AtoE (5.8).
cd "/Users/agarwalh1/Library/CloudStorage/OneDrive-Leidos-LeidosCorpUS/Desktop/CMSC798" || exit 1
echo "start $(date '+%H:%M')"
~/.venvs/magnet-ssm/bin/python -u -m src.experiments.rq2_seq \
  --size m --seeds 1 2 3 --finetune-k 10 all --scratch-k 10 \
  --max-per-bucket 300 --zero-frac 0.25 --pooled-epochs 300 \
  --finetune-epochs 100 --finetune-lr 1e-3 --fewshot-epochs 50 \
  --device mps --out results/rq2_seq --runs ~/magnet-data/runs/rq2_seq
echo "done $(date '+%H:%M')"
