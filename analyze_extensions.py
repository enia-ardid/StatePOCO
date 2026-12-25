"""Summarise results/variants_*.csv and results/transfer.csv (exploratory extensions)."""
import glob
import numpy as np, pandas as pd
from scipy import stats

def paired(a, b):
    d = (a - b).dropna().values
    m, h = d.mean(), stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return dict(diff=m, lo=m - h, hi=m + h, better=int((d > 0).sum()), n=len(d))

def main():
    base = pd.read_csv('results/scores.csv')
    var = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('results/variants_*.csv'))])
    s = pd.concat([base, var]).groupby(['mouse', 'model']).bits.mean().unstack()
    print(s.mean().round(2).to_string())
    for x, ref in [('no_gate', 'D'), ('shift_only', 'D'), ('latent', 'C'), ('latent', 'A')]:
        if x in s: print(x, '-', ref, {k: round(v, 2) for k, v in paired(s[x], s[ref]).items()})
    try:
        t = pd.read_csv('results/transfer.csv')
    except FileNotFoundError:
        return
    g = t.groupby(['fraction', 'mouse', 'method']).bits.mean().unstack()
    for f, gg in g.groupby(level=0):
        gg = gg.droplevel(0)
        print('\nfraction', f); print(gg.round(1).to_string()); print(gg.mean().round(2).to_string())
        for x in ['frozen', 'finetune']:
            print(x, '- scratch', {k: round(v, 2) for k, v in paired(gg[x], gg['scratch']).items()})

if __name__ == '__main__':
    main()
