"""RQ2 summary for results/rq2_seq/README.md and RESEARCH_LOG 5.10: seed means ± sd per
condition and material, per-seed means, and exact paired sign-flip tests over material-seed
pairs. Run from the repo root: python scripts/analysis/rq2_summary.py"""
import itertools, numpy as np, pandas as pd
r = pd.read_csv('results/rq2_seq/rq2.csv')
ind = pd.read_csv('results/seq_AtoE/seq_eval.csv'); ind = ind[ind.model == 's4d_seq_m']
ind = ind.rename(columns={'material': 'target'}).assign(condition='in_domain')[['seed', 'target', 'condition', 'official_seq', 'official_energy']]
allr = pd.concat([r[['seed', 'target', 'condition', 'official_seq', 'official_energy']], ind])
seeds = sorted(r.seed.unique()); full = [s for s in seeds if len(r[r.seed == s]) == 20]
allr = allr[allr.seed.isin(full)]
print('complete seeds:', full)
conds = ['zero_shot', 'scratch_10', 'finetune_10', 'finetune_all', 'in_domain']
for metric in ('official_seq', 'official_energy'):
    m = allr.pivot_table(index='condition', columns='target', values=metric, aggfunc='mean').loc[conds]
    sd = allr.pivot_table(index='condition', columns='target', values=metric, aggfunc='std').loc[conds]
    per_seed = allr.groupby(['condition', 'seed'])[metric].mean().unstack()
    m['mean'] = per_seed.mean(axis=1); sd['mean'] = per_seed.std(axis=1)
    print(metric); print((m.round(1).astype(str) + ' ± ' + sd.round(1).astype(str)).loc[conds].to_string())
    print(per_seed.loc[conds].round(2).to_string())
def paired(a, b):
    P = allr.pivot_table(index=['target', 'seed'], columns='condition', values='official_seq')
    d = (P[a] - P[b]).to_numpy(); n = len(d)
    obs = abs(d.mean())
    cnt = sum(abs((d * np.array(s)).mean()) >= obs - 1e-12 for s in itertools.product([1, -1], repeat=n))
    print(f'{a} - {b}: {d.mean():+.2f} pts, better on {(d < 0).sum()}/{n}, exact sign-flip p = {cnt / 2 ** n:.4g}')
paired('finetune_10', 'scratch_10'); paired('finetune_all', 'in_domain'); paired('finetune_10', 'in_domain'); paired('zero_shot', 'scratch_10')
