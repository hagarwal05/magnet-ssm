#!/bin/zsh
# Copy the paper's figures from results/ into paper/figures/, so paper/ is self-contained
# (upload the folder to Overleaf, or compile locally). Re-run after regenerating a figure.
cd "$(dirname "$0")/.." || exit 1
mkdir -p paper/figures
cp results/seq_AtoE/error_vs_params.pdf paper/figures/error_vs_params.pdf
cp results/drift/forecast_windows.pdf paper/figures/forecast_windows.pdf
ls -la paper/figures
