"""RQ1 summary: whole-sequence S4D sizes and the matched GRU-P baseline on the official A-E
test (results/seq_AtoE, results/gru_seq). Seed means ± sd, per-material means, and exact paired
sign-flip tests over material-seed pairs present in both models. Repo root:
    python scripts/analysis/rq1_summary.py"""
import itertools

import numpy as np
import pandas as pd

cols = ["model", "arch", "material", "seed", "n_params", "official_seq", "official_energy", "train_minutes"]
df = pd.concat([pd.read_csv("results/seq_AtoE/seq_eval.csv")[cols],
                pd.read_csv("results/gru_seq/seq_eval.csv")[cols]])
complete = df.groupby(["model", "seed"]).filter(lambda g: g.material.nunique() == 5)
per_seed = complete.groupby(["model", "seed"]).agg(n_params=("n_params", "first"), seq=("official_seq", "mean"),
                                                   energy=("official_energy", "mean"),
                                                   minutes=("train_minutes", "sum")).reset_index()
print(per_seed.round(2).to_string(index=False))
summ = per_seed.groupby("model").agg(n_params=("n_params", "first"), seeds=("seed", "nunique"),
                                     seq=("seq", "mean"), seq_sd=("seq", "std"),
                                     energy=("energy", "mean"), energy_sd=("energy", "std"),
                                     minutes=("minutes", "mean")).sort_values("n_params")
print(summ.round(2).to_string())
print(df.pivot_table(index="model", columns="material", values="official_seq", aggfunc="mean").round(1).to_string())
print(df.pivot_table(index=["model", "seed"], columns="material", values="official_seq").round(1).to_string())
print(df.groupby(["model", "material"]).train_minutes.mean().unstack().round(1).to_string())


def paired(a, b):
    P = df.pivot_table(index=["material", "seed"], columns="model", values="official_seq")
    if a not in P or b not in P:
        return
    P = P[[a, b]].dropna()
    d = (P[a] - P[b]).to_numpy()
    n = len(d)
    obs = abs(d.mean())
    cnt = sum(abs((d * np.array(s)).mean()) >= obs - 1e-12 for s in itertools.product([1, -1], repeat=n))
    by_mat = (P[a] - P[b]).groupby("material").mean().round(1).to_dict()
    print(f"{a} - {b}: {d.mean():+.2f} pts over {n} pairs, better on {(d < 0).sum()}/{n}, p = {cnt / 2 ** n:.3g}  {by_mat}")


for a, b in [("s4d_seq_l", "s4d_seq_m"), ("s4d_seq_m", "s4d_seq_s"), ("gru_seq_m", "s4d_seq_m"),
             ("gru_seq_l", "s4d_seq_l"), ("gru_seq_l", "gru_seq_m")]:
    paired(a, b)
