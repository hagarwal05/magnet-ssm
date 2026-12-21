"""Journal-style figures for paper/ (single-column width, serif, no in-figure titles: the
LaTeX captions carry the title and the explanation). Data come from committed results/ files;
each figure's data table is written next to it as CSV. Run from the repo root:

    python scripts/analysis/paper_figures.py

Writes paper/figures/{fig_size,fig_forecast,fig_waveforms}.pdf and .csv. Axis labels follow the
MC2 TPEL template: words, with units in parentheses. Palette: the first
three categorical slots of the validated reference palette (all-pairs CVD dE 9.2, normal-vision
dE 24.0); every series is also distinguished by marker or dash, and every figure is
direct-labelled or has a legend, so identity never rests on color alone.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path("paper/figures")
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#9a9893", "#e6e5df"
COL_W = 3.5  # inches, one IEEE column

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})


def _grid(ax):
    ax.grid(True, which="major", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def _save(fig, name, table: pd.DataFrame):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.4g")


def fig_size():
    """Official A-E sequence error vs parameters: our three families and the 32 submissions."""
    cols = ["model", "arch", "material", "seed", "n_params", "official_seq"]
    runs = pd.concat([pd.read_csv("results/seeds3/final_eval.csv")[cols],
                      pd.read_csv("results/seq_AtoE/seq_eval.csv")[cols],
                      pd.read_csv("results/gru_seq/seq_eval.csv")[cols]])
    runs = runs.groupby(["model", "seed"]).filter(lambda g: g.material.nunique() == 5)
    per_seed = runs.groupby(["arch", "model", "seed"]).agg(n=("n_params", "first"),
                                                          seq=("official_seq", "mean")).reset_index()
    fam = per_seed.groupby(["arch", "model"]).agg(n=("n", "first"), mean=("seq", "mean"),
                                                  lo=("seq", "min"), hi=("seq", "max")).reset_index()
    lb = pd.read_csv("results/reference/leaderboard_mc2.csv")
    lb = lb[lb.seq_err_p95_pct < 700]

    fig, ax = plt.subplots(figsize=(COL_W, 2.75))
    ax.scatter(lb.avg_params, lb.seq_err_p95_pct, s=9, color=MUTED, alpha=0.7, lw=0, zorder=2,
               label="MC2 submissions")
    for team, (dx, dy, ha) in {"Hefei": (4, -2, "left"), "SiegenPaderborn": (0, -9, "center"),
                               "Southeast1": (4, -2, "left"), "Gatech": (0, 4, "center")}.items():
        r = lb[lb.team == team].iloc[0]
        ax.annotate(team, (r.avg_params, r.seq_err_p95_pct), xytext=(dx, dy), textcoords="offset points",
                    fontsize=6, color=INK2, ha=ha)
    styles = [("ssm", "Step-by-step S4D", AQUA, "s"), ("s4d_seq", "Whole-sequence S4D", BLUE, "o"),
              ("gru_seq", "GRU-P, same recipe", ORANGE, "^")]
    for arch, label, color, marker in styles:
        d = fam[fam.arch == arch].sort_values("n")
        ax.errorbar(d.n, d["mean"], yerr=[d["mean"] - d.lo, d.hi - d["mean"]], fmt=marker + "-", color=color,
                    ms=4, mec="white", mew=0.6, lw=1.1, elinewidth=0.8, capsize=0, zorder=3, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(50, 2e7)
    ax.set_ylim(7, 450)
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    ax.yaxis.set_major_locator(FixedLocator([10, 20, 50, 100, 200]))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Number of parameters per material")
    ax.set_ylabel("Sequence error (%)")
    _grid(ax)
    ax.legend(loc="lower left", frameon=False, ncol=2, handlelength=1.6, columnspacing=1.0,
              bbox_to_anchor=(0, 1.0), borderaxespad=0.1)
    table = fam.rename(columns={"n": "n_params", "mean": "seq_mean", "lo": "seq_min", "hi": "seq_max"})
    _save(fig, "fig_size", table)


def fig_forecast():
    """p95 error per 100-step window after a 100-step warm-up (results/drift/windows.csv)."""
    w = pd.read_csv("results/drift/windows.csv")
    cols = [c for c in w.columns if c.startswith("p95_") and c.count("-") == 1]
    mids = np.array([(int(c[4:].split("-")[0]) + int(c.split("-")[1])) / 2 for c in cols])
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    for team in ("Hefei", "SiegenPaderborn", "Gatech"):
        y = w.loc[w.source == team, cols].to_numpy()[0]
        ax.plot(mids, y, color=MUTED, lw=0.8, zorder=2)
        ax.annotate(team, (mids[-1], y[-1]), xytext=(3, 0), textcoords="offset points", fontsize=6,
                    color=INK2, va="center")
    ours = [("S4D-1001 (seed mean)", "Step-by-step S4D, 1,001", AQUA, "s", "-"),
            ("SeqS4D-1017 (seed mean)", "Whole-seq. S4D, 1,017", BLUE, "o", "-"),
            ("SeqS4D-3649 (seed mean)", "Whole-seq. S4D, 3,649", BLUE, "o", "--"),
            ("GRU-P-3648 (seed mean)", "GRU-P, 3,648", ORANGE, "^", "--")]
    rows = []
    for src, label, color, marker, ls in ours:
        y = w.loc[w.source == src, cols].to_numpy()[0]
        ax.plot(mids, y, color=color, ls=ls, marker=marker, ms=3, mec="white", mew=0.5, lw=1.1, label=label,
                zorder=3)
        rows += [{"model": label, "window_centre": m, "p95_pct": v} for m, v in zip(mids, y)]
    ax.set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    ax.yaxis.set_major_locator(FixedLocator([5, 10, 20, 40, 80]))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0, 1000)
    ax.set_xlabel("Steps after the warm-up")
    ax.set_ylabel("Window error (%)")
    _grid(ax)
    ax.legend(loc="upper left", frameon=False, ncol=2, handlelength=2.2, columnspacing=1.0,
              bbox_to_anchor=(0, 1.22), borderaxespad=0)
    _save(fig, "fig_forecast", pd.DataFrame(rows))


def fig_waveforms():
    """Measured vs predicted H on the S4D-3,649 median-error w100 segment of B, D, E (seed 1)."""
    d = pd.read_csv("results/seq_AtoE/waveform_examples.csv")
    names = {"B": "B (3C95)", "D": "D (FEC014)", "E": "E (T37)"}
    fig, axes = plt.subplots(3, 1, figsize=(COL_W, 3.9), sharex=True)
    for ax, (L, g) in zip(axes, d.groupby("material")):
        g = g.sort_values("step")
        ax.axvspan(0, 100, color=GRID, lw=0, zorder=0)
        ax.plot(g.step, g.H_meas, color=INK, lw=1.0, label="Measured", zorder=2)
        p = g[g.step >= 100]
        ax.plot(p.step, p.H_s4d, color=BLUE, lw=0.9, label="Whole-sequence S4D, 3,649", zorder=3)
        ax.plot(p.step, p.H_gru, color=ORANGE, lw=0.9, ls="--", label="GRU-P, 3,648", zorder=4)
        ax.set_ylabel(f"{names[L]}\nField strength (A/m)")
        _grid(ax)
    axes[0].legend(loc="lower left", frameon=False, ncol=3, bbox_to_anchor=(0, 1.0), borderaxespad=0.1,
                   handlelength=1.8, columnspacing=0.9)
    axes[-1].set_xlabel("Time step (62.5 ns each)")
    axes[-1].set_xlim(0, 1000)
    fig.align_ylabels(axes)
    fig.subplots_adjust(hspace=0.12)
    _save(fig, "fig_waveforms", d)


if __name__ == "__main__":
    fig_size()
    fig_forecast()
    fig_waveforms()
    print("wrote", sorted(p.name for p in OUT.glob("fig_*.pdf")))
