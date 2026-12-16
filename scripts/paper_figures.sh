#!/bin/zsh
# Regenerate the paper's figures in paper/figures/ (journal style, one column wide) from the
# committed results/ files, then package paper/ for Overleaf as ~/Desktop/CMSC798_paper_overleaf.zip.
cd "$(dirname "$0")/.." || exit 1
~/.venvs/magnet-ssm/bin/python scripts/analysis/paper_figures.py || exit 1
cd paper && rm -f ~/Desktop/CMSC798_paper_overleaf.zip && zip -qr ~/Desktop/CMSC798_paper_overleaf.zip main.tex figures/*.pdf && unzip -l ~/Desktop/CMSC798_paper_overleaf.zip
