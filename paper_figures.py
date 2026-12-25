"""Multi-panel figures, drawn at their printed size. Run: python paper_figures.py
Needs results/ (including horizon.csv and example_C2.npz from horizon.py)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
import statepoco as sp, figures as F

OUT = sp.ROOT / 'figures' / 'paper'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(plt.rcParamsDefault)
plt.rcParams.update({'font.family': 'cmr10', 'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True, 'axes.unicode_minus': False, 'font.size': 9,
    'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 8, 'legend.frameon': False, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.linewidth': .6, 'pdf.fonttype': 42})
BLUE, RED, GREY, DARK = F.TEAL, F.ORANGE, F.SLATE, F.NAVY
VIOLET, GOLD = F.VIOLET, F.GOLD
m, _ = F.load(sp.ROOT / 'results')
local = {k: sp.load_recording(k) for k, s in sp.SESSIONS.items() if (sp.DATA / f'{s}.npz').is_file()}

def fig(w, h, *a, **k):
    return plt.subplots(*a, figsize=(w, h), layout='constrained', **k)

def panel(ax, letter, title):
    ax.set_title(f'({letter}) {title}', loc='left')

def save(f, name):
    f.savefig(OUT / f'{name}.pdf'); plt.close(f)

# ---- task
r = local['C2']; s0 = 17929
X, t = r['X'][s0:s0+25], np.arange(-20, 5) * .1 + .05
units = np.argsort(r['X'].mean(0))[::-1][:20]
f, (a, b) = fig(3.35, 1.8, 2, sharex=True, gridspec_kw={'height_ratios': [2.6, 1]})
a.imshow(X[:, units].T, aspect='auto', cmap=F.SPIKES, vmax=np.percentile(X[:, units], 98),
         extent=[-2, .5, 20, 0], interpolation='nearest')
a.set(yticks=[]); a.set_ylabel('20 units')
b.plot(t[:20], r['speed'][s0:s0+20], color=RED, lw=1.4)
b.set(ylabel='cm/s', yticks=[0, 20], ylim=(0, 33), xlim=(-2, .5),
      xticks=[-2, -1.5, -1, -.5, 0, .5], xlabel='time from forecast (s)')
for ax in (a, b):
    ax.axvline(0, color=BLUE, lw=1.2)
b.axvspan(0, .5, color=BLUE, alpha=.12, lw=0)
a.text(-1, -1, 'observed (2 s)', ha='center', va='bottom')
a.text(.25, -1, 'predict', ha='center', va='bottom', color=BLUE)
save(f, 'task')

# ---- data diagnosis
def acf(x, lags):
    x = x - x.mean(); den = (x * x).mean()
    return np.array([(x[l:] * x[:-l]).mean() / den for l in lags])
lags = np.arange(1, 41)
unit, pop, speed, rate, fano = [], [], [], [], []
for r in local.values():
    X, v = r['X'][r['valid']].astype(float), r['speed'][r['valid']].astype(float)
    unit.append(np.mean([acf(X[:, i], lags) for i in range(64)], 0))
    pop.append(acf(X.mean(1), lags)); speed.append(acf(v, lags))
    rate += list(X.mean(0) * 10); fano += list(X.var(0) / X.mean(0))
f, ax = fig(6.8, 1.95, 1, 4, gridspec_kw={'width_ratios': [1, 1, 1, 1.45]})
a, b, c, d = ax.ravel()
for vals, col, lab in [(speed, RED, 'wheel speed'), (pop, BLUE, 'mean of 64 units'), (unit, VIOLET, 'single unit')]:
    vals = np.array(vals)
    a.plot(lags / 10, vals.mean(0), color=col, label=lab, lw=1.3)
    a.fill_between(lags / 10, vals.min(0), vals.max(0), color=col, alpha=.12, lw=0)
a.axvline(2, color=GREY, ls='--', lw=.8)
a.set(xlabel='lag (s)', ylabel='autocorrelation', ylim=(0, 1), xlim=(.1, 4))
a.legend(fontsize=6.5, loc='upper right', handlelength=1); panel(a, 'a', 'Memory')
Z = local['C2']['X'].astype(float)
C = np.corrcoef(Z.T)
dist = np.clip(1 - C, 0, None); np.fill_diagonal(dist, 0)
order = leaves_list(linkage(squareform((dist + dist.T) / 2, checks=False), 'average'))
np.fill_diagonal(C, np.nan)
im = b.imshow(C[np.ix_(order, order)], cmap=matplotlib.colors.LinearSegmentedColormap.from_list('corr', [VIOLET, '#FFFFFF', RED]), vmin=-.15, vmax=.15, interpolation='nearest')
f.colorbar(im, ax=b, shrink=.85, label=None)
b.set(xlabel='unit (clustered)', ylabel='unit', xticks=[], yticks=[]); panel(b, 'b', 'Correlations (C2)')
c.scatter(rate, fano, s=6, color=VIOLET, alpha=.55, lw=0)
c.axhline(1, color=DARK, ls='--', lw=.8)
c.set(xscale='log', yscale='log', xlabel='firing rate (spikes/s)', ylabel='Fano factor')
c.set_yticks([.7, 1, 2, 4, 8], ['0.7', '1', '2', '4', '8']); c.set_xticks([1, 10], ['1', '10']); c.minorticks_off()
panel(c, 'c', 'Variability')
vals = m.above95
d.bar(range(len(vals)), vals, color=[RED if k == 'D8' else GREY for k in vals.index])
d.axhline(5, color=DARK, ls='--', lw=.8)
d.set(ylabel='% of test bins', ylim=(0, 100))
d.set_xticks(range(len(vals)), vals.index, rotation=90, fontsize=5.5)
panel(d, 'd', 'Speed shift')
save(f, 'data')

# ---- main results
f, axes = fig(6.8, 3.2, 2, 2, gridspec_kw={'width_ratios': [1.25, 1]})
(a, c), (b, d) = axes
x = np.arange(16)

gain = (m.C - m.A).sort_values(ascending=False)
col = np.where(gain > 0, BLUE, GREY)
a.vlines(x, 0, gain, color=col, lw=2.2, alpha=.45)
a.scatter(x, gain, s=26, color=col, zorder=3)
a.axhline(0, color=DARK, lw=.6)
a.axhline(gain.mean(), color=GOLD, ls='--', lw=1.2)
a.text(15.5, gain.mean() + 2, f'mean {gain.mean():.1f} bits, 15/16 mice', ha='right', color='#B87B00')
a.set_xticks(x, gain.index, rotation=90, fontsize=6.5)
a.set_ylabel('$C-A$\n(bits/1,000 spikes)'); panel(a, 'a', 'Other neurons improve the forecast')

lim = (-1.3, 1.08)
c.plot(lim, lim, color=GREY, ls='--', lw=.9)
c.scatter(m.total, m.units, s=34, color=VIOLET, alpha=.8, lw=0, zorder=3)
for mk, dx, ha in [('D1', .07, 'left'), ('C3', .07, 'left')]:
    c.text(m.total[mk] + dx, m.units[mk], mk, ha=ha, va='center', fontsize=7)
c.axhline(0, color=DARK, lw=.6)
c.text(.03, .93, f'{int((m.units > m.total).sum())} of 16 above the diagonal', transform=c.transAxes, va='top')
c.set(xlim=lim, ylim=(-1.3, 1.45), xlabel='skill from total spike count', ylabel='skill from 64 counts')
panel(c, 'b', 'Those neurons carry the speed')

alone, together = (m.B - m.A), (m.D - m.C)
for mk in m.index:
    b.plot([0, 1], [alone[mk], together[mk]], color=GREY, lw=.7, alpha=.7)
for pos, v, colr in [(0, alone, RED), (1, together, BLUE)]:
    b.scatter(np.full(16, pos), v[m.index], s=22, color=colr, alpha=.8, lw=0, zorder=3)
    q = F.contrast(v)
    xm = pos + (-.25 if pos == 0 else .25)
    b.errorbar(xm, q['mean'], yerr=(q['high'] - q['low']) / 2, color=DARK, marker='D', ms=5, capsize=3, lw=1.4)
    b.text(xm, q['high'] + 3, f"{q['mean']:+.2f}", ha='center', va='bottom')
b.text(-.07, alone['D8'], 'D8', ha='right', va='center', fontsize=7)
b.axhline(0, color=DARK, lw=.6)
b.set(xlim=(-.55, 1.55), xticks=[0, 1], xticklabels=['one neuron ($B-A$)', 'population ($D-C$)'], ylabel='gain from speed\n(bits/1,000 spikes)')
panel(b, 'c', 'Speed adds little once they are seen')

d.axhline(0, color=DARK, lw=.6)
d.scatter(m.units, alone, s=34, color=np.where(m.index == 'D8', RED, VIOLET), alpha=.8, lw=0)
d.text(m.units['D8'] - .06, alone['D8'], 'D8', ha='right', va='center', color=RED)
d.text(.03, .93, rf'Spearman $\rho={spearmanr(m.units, alone).statistic:.2f}$ (post hoc)', transform=d.transAxes, va='top')
d.set(xlabel='decoding skill', ylabel='$B-A$\n(bits/1,000 spikes)')
panel(d, 'd', 'Readable speed goes with speed gain')
save(f, 'results')

# ---- example forecasts: two active units of C2, 60 s of the test block, 500 ms resolution
e = np.load(sp.ROOT / 'results' / 'example_C2.npz')
y, A, C = e['y'], e['A'], e['C']                      # forecasts x units x 5 steps
hz = lambda v: v.sum(-1) * 2                           # one forecast = 500 ms, in spikes/s
speed = e['speed'][1:, -5:].mean(1)                    # speed during each forecast interval
start, n = 250, 120                                    # a stretch with both rest and running
tt = start * .5 + np.arange(n) * .5
win = slice(start, start + n)
f, axes = fig(6.8, 2.15, 3, 1, sharex=True, gridspec_kw={'height_ratios': [1, 1, .45]})
for ax, letter, i in zip(axes, 'ab', (30, 41)):
    obs = hz(y[win, i])
    ax.bar(tt, obs, width=.46, color=GREY, alpha=.4, lw=0, label='recorded')
    ax.plot(tt, hz(A[win, i]), color=RED, lw=1, label='$A$: one neuron')
    ax.plot(tt, hz(C[win, i]), color=BLUE, lw=1.2, label='$C$: 64 neurons')
    ax.set_ylabel('spikes/s'); ax.set_ylim(0, obs.max() * 1.05)
    ax.set_title(f'({letter})', loc='left', pad=1)
axes[0].legend(ncol=3, loc='lower center', bbox_to_anchor=(.5, .98), fontsize=7)
axes[2].plot(tt, speed[win], color=DARK, lw=.9)
axes[2].set(xlim=(tt[0] - .25, tt[-1] + .25), ylabel='cm/s', xlabel='time in test block (s)')
axes[2].set_title('(c)', loc='left', pad=1)
save(f, 'examples')
h = pd.read_csv(sp.ROOT / 'results' / 'horizon.csv').pivot_table(index=['mouse', 'step'], columns='model', values='bits')
for k, v in [('C-A', h.C - h.A), ('B-A', h.B - h.A), ('D-C', h.D - h.C)]:
    print(k, v.unstack().mean().round(2).tolist(), v.unstack().mean(axis=1).round(2).tolist())

# ---- population-size scaling (results/scaling/per_mouse.csv, produced by scaling.py)
pm = pd.read_csv(sp.ROOT / 'results' / 'scaling' / 'per_mouse.csv')
wide = {c: pm.pivot(index='mouse', columns='N', values=c) for c in ('no_speed', 'delta', 'skill')}
sizes = [1, 8, 16, 32, 64, 128, 256]
x = np.arange(len(sizes))
f, axes = fig(6.8, 1.8, 1, 3)
curves = [(wide['no_speed'].sub(wide['no_speed'][1], axis=0), 'Forecasting, no speed', 'gain over $N=1$\n(bits/1,000 spikes)', False),
          (wide['delta'], 'Added value of speed', 'bits/1,000 spikes', False),
          (wide['skill'], 'Speed decoded from spikes', 'skill', True)]
for ax, letter, (table, title, ylabel, median) in zip(axes, 'abc', curves):
    table = table[sizes]
    color = {'a': BLUE, 'b': RED, 'c': VIOLET}[letter]
    if letter != 'b':
        ax.plot(x, table.to_numpy().T, color=color, lw=.5, alpha=.25)
    if median:
        mid = table.median().to_numpy()
        err = [mid - table.quantile(.25).to_numpy(), table.quantile(.75).to_numpy() - mid]
    else:
        stat = [F.contrast(table[n]) for n in sizes]
        mid = np.array([v['mean'] for v in stat])
        err = [mid - [v['low'] for v in stat], [v['high'] for v in stat] - mid]
    ax.errorbar(x, mid, yerr=err, color=color, lw=1.8, marker='o', ms=3.5, capsize=2.5, zorder=3)
    ax.axhline(0, color=DARK, lw=.6)
    ax.set_xticks(x, sizes); ax.tick_params(axis='x', labelsize=7)
    ax.set_xlabel('neurons in context $N$'); ax.set_ylabel(ylabel)
    panel(ax, letter, title)
    if letter == 'b':
        ax.set_ylim(-6, 9)
save(f, 'scaling')
