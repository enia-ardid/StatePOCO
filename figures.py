"""Statistics and figures from results/. Run: python figures.py [results_dir] [figure_dir]

All figures share one width, text size and palette."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
if __name__ == '__main__':
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import spearmanr, t as student
from statepoco import DT, SESSIONS, load_recording

ROOT = Path(__file__).resolve().parent


def load(results):
    """results/*.csv -> one row per mouse (seeds averaged first)."""
    results = Path(results)
    scores = pd.read_csv(results/'scores.csv')
    m = scores.groupby(['mouse', 'model']).bits.mean().unstack()
    decoding = pd.read_csv(results/'decoding.csv').pivot(index='mouse', columns='features', values='skill')
    m = m.join(decoding.rename(columns={'sum': 'total'})).join(pd.read_csv(results/'shift.csv', index_col='mouse'))
    order = [k for k in SESSIONS if k in m.index]
    minutes = pd.read_csv(results/'speed_minutes.csv')
    return m.loc[order], minutes[minutes.mouse == 'D8'].speed.to_numpy()


def contrast(x):
    """Mean over mice, 95 % Student interval and number of positive mice."""
    half = student.ppf(.975, len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return dict(mean=x.mean(), low=x.mean()-half, high=x.mean()+half, positive=int((x > 0).sum()), mice=len(x))


def summary(m):
    A, B, C, D = (m[k] for k in 'ABCD')
    rows = {'population, no wheel (C-A)': C-A, 'population, with wheel (D-B)': D-B,
            'wheel, neuron alone (B-A)': B-A, 'wheel, population (D-C)': D-C,
            'interaction (D-C)-(B-A)': (D-C)-(B-A),
            'primary test: D-C on C1-C4': (D-C)[m.index.str.startswith('C')]}
    return pd.DataFrame({k: contrast(v) for k, v in rows.items()}).T


# One palette everywhere: teal = other neurons, coral = running speed, violet = decoding / single neuron.
NAVY, TEAL, ORANGE, SLATE, PALE = '#1D2340', '#0E9F9A', '#F4644D', '#9AA3BA', '#F0F2F8'
VIOLET, GOLD, LILAC = '#6A55D9', '#F5A800', '#CFC8F5'
for f in font_manager.findSystemFonts():
    if 'Lato' in f: font_manager.fontManager.addfont(f)
fams = {f.name for f in font_manager.fontManager.ttflist}
FS, W = 20, 9.8      # one text size and one width for all figures
plt.rcParams.update({'font.family': 'Lato' if 'Lato' in fams else 'DejaVu Sans', 'font.size': FS,
    'axes.labelsize': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': SLATE,
    'axes.linewidth': 1.4, 'text.color': NAVY, 'axes.labelcolor': NAVY, 'axes.titlesize': FS,
    'xtick.color': NAVY, 'ytick.color': NAVY, 'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans'})

SPIKES = matplotlib.colors.LinearSegmentedColormap.from_list('spikes', ['#F7F8FC', '#8FD3CF', TEAL, NAVY])

def canvas(h, **kw):
    return plt.subplots(figsize=(W, h), layout='constrained', **kw)

OUT = ROOT/'figures'
SHOW = False

def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT/f'{name}.pdf')
    if SHOW:                      # set by the notebook
        from IPython.display import display
        display(fig)
    plt.close(fig)

def task():
    """One real example: mouse C2, test block, as the mouse starts to run."""
    r = load_recording('C2')
    start = 17929
    X = r['X'][start:start+25]                      # 20 past + 5 future bins
    units = np.argsort(r['X'].mean(0))[::-1][:20]   # the 20 most active units
    t = np.arange(-20, 5)*DT + DT/2
    fig, (a, b) = canvas(4.4, nrows=2, sharex=True, gridspec_kw={'height_ratios': [2.3, 1]})
    a.imshow(X[:, units].T, aspect='auto', cmap=SPIKES, vmin=0, vmax=np.percentile(X[:, units], 98),
             extent=[-2, .5, 20, 0], interpolation='nearest')
    a.add_patch(plt.Rectangle((-2, 0), 2.5, 1, fill=False, ec=TEAL, lw=3, clip_on=False))
    a.set(yticks=[.5, 10.5], yticklabels=['neuron i', 'others'])
    a.get_yticklabels()[0].set_color(TEAL)
    past = t < 0
    b.plot(t[past], r['speed'][start:start+25][past], color=ORANGE, lw=3.5)
    b.set(ylabel='cm/s', xlim=(-2, .5), ylim=(0, 33), yticks=[10, 30],
          xticks=[-2, -1, 0, .5], xticklabels=['−2 s', '−1 s', 'now', '+0.5 s'])
    b.axvspan(0, .5, color=TEAL, alpha=.13, lw=0)
    for ax in (a, b):
        ax.axvline(0, color=TEAL, lw=3)
        ax.tick_params(length=0)
    a.set_title('observed, 20 bins of 100 ms                 predict', loc='right')
    save(fig, 'task')

def design():
    A, B, C, D = m[list('ABCD')].mean()
    fig, ax = canvas(3.7); ax.set(xlim=(0, 10), ylim=(0, 4.6)); ax.axis('off')
    def cell(x, y, letter, v, strong=False):
        ax.add_patch(plt.Rectangle((x, y), 2.6, 1.5, fc=TEAL if strong else '#E7E3FB', ec='white', lw=4))
        c = 'white' if strong else NAVY
        ax.text(x+1.3, y+.75, f'{v:.1f}', ha='center', va='center', size=30, weight='bold', color=c)
        ax.text(x+.2, y+1.22, letter, va='center', weight='bold', color=c)
    cell(2.5, 2.1, 'A', A); cell(5.1, 2.1, 'B', B); cell(2.5, .6, 'C', C, True); cell(5.1, .6, 'D', D, True)
    ax.text(3.8, 4.0, 'no wheel', ha='center', weight='bold')
    ax.text(6.4, 4.0, 'wheel speed', ha='center', weight='bold', color=ORANGE)
    ax.text(2.3, 2.85, 'own spikes\nonly', ha='right', va='center', weight='bold')
    ax.text(2.3, 1.35, 'all 64\nneurons', ha='right', va='center', weight='bold', color=TEAL)
    ax.text(1.25, 4.05, 'mean score\n(bits per\n1,000 spikes)', ha='center', va='center', size=16, color=NAVY)
    ax.text(7.95, 4.0, 'wheel adds', color=ORANGE, weight='bold')
    ax.text(7.95, 2.85, f'B−A = {B-A:+.2f}', va='center', color=ORANGE)
    ax.text(7.95, 1.35, f'D−C = {D-C:+.2f}', va='center', color=ORANGE)
    ax.text(3.8, .12, f'population adds {C-A:+.1f}', ha='center', color=TEAL, weight='bold')
    ax.text(6.4, .12, f'{D-B:+.1f}', ha='center', color=TEAL, weight='bold')
    save(fig, 'design')

def neurons():
    """One bar per mouse, sorted: who benefits from seeing the other neurons?"""
    g = (m.C - m.A).sort_values(ascending=False)
    fig, ax = canvas(5.0)
    x = np.arange(16)
    ax.bar(x, g, color=[SPIKES(.45 + .4*v/g.max()) if v > 0 else SLATE for v in g], width=.78)
    ax.axhline(0, color=NAVY, lw=1.6)
    ax.axhline(g.mean(), color=GOLD, lw=3, ls='--')
    ax.text(15.5, g.mean()+1, f'mean {g.mean():+.1f}', ha='right', color='#B87B00', weight='bold')
    ax.text(7.5, 30, f'{(g > 0).sum()} of 16 mice improve', ha='center', color=TEAL, weight='bold')
    ax.set_xticks(x, g.index, rotation=90); ax.tick_params(axis='x', length=0)
    ax.set(ylabel='Gain from population\n(bits per 1,000 spikes)', xlim=(-.6, 15.6))
    ax.grid(axis='y', alpha=.2)
    save(fig, 'neurons')

def wheel():
    """Slope chart: value of the wheel without and with the population."""
    a, b = m.B - m.A, m.D - m.C
    fig, ax = canvas(6.0)
    ax.axhline(0, color=NAVY, lw=1.6); ax.grid(axis='y', alpha=.2)
    for k in m.index:
        c = ORANGE if b[k] < a[k] else SLATE
        ax.plot([0, 1], [a[k], b[k]], color=c, lw=2.2, alpha=.65, marker='o', ms=8)
    for k, dy in {'D7': 0, 'D8': 0, 'D5': 1.0}.items():
        ax.text(-.06, a[k]+dy, k, ha='right', va='center')
    for x, v, dx in [(0, a, -.13), (1, b, .13)]:
        half = student.ppf(.975, 15)*v.std(ddof=1)/4
        ax.errorbar(x+dx*1.9, v.mean(), yerr=half, fmt='D', ms=13, color=NAVY, lw=3.5, capsize=8, capthick=3, zorder=5)
        ax.text(x+dx*2.75, v.mean()+3.2, f'{v.mean():+.2f}', ha='left' if dx > 0 else 'right', va='center', color=NAVY, weight='bold')
    n = int((b < a).sum())
    ax.text(.5, 29, f'{n} of 16 lines go down', ha='center', color=ORANGE, weight='bold')
    ax.set(xlim=(-.72, 1.76), ylim=(-31, 33), ylabel='Gain from the wheel\n(bits per 1,000 spikes)',
           xticks=[0, 1], xticklabels=['neuron alone\n(B − A)', 'with population\n(D − C)'])
    ax.tick_params(axis='x', length=0); ax.spines['bottom'].set_visible(False)
    save(fig, 'wheel')

def decoding():
    """Sorted bars: can running speed be read from the spikes?"""
    o = m.units.sort_values(ascending=False).index
    x = np.arange(16)
    fig, ax = canvas(6.0)
    ax.bar(x-.2, m.units[o], width=.4, color=VIOLET, label='64 neurons, kept separate')
    ax.bar(x+.2, m.total[o], width=.4, color=LILAC, label='total spike count only')
    ax.axhline(0, color=NAVY, lw=1.6)
    ax.set_xticks(x, o, rotation=90); ax.tick_params(axis='x', length=0)
    ax.set(ylim=(-1.25, 1.6), yticks=[-1, -.5, 0, .5, 1], ylabel='Decoding skill\n(1 = perfect)', xlim=(-.6, 15.6))
    ax.grid(axis='y', alpha=.2)
    ax.legend(loc='upper right', frameon=False, borderaxespad=0)
    save(fig, 'decoding')

def link():
    x = m.units; y = m.B - m.A
    fig, ax = canvas(4.5)
    ax.axhline(0, color=NAVY, lw=1.4); ax.grid(alpha=.18)
    ax.scatter(x, y, s=190, color=VIOLET, edgecolor='white', lw=1.5, zorder=3)
    for k, off in {'D7': (-46, -6), 'D8': (14, -6), 'C3': (8, 10), 'D1': (8, 10)}.items():
        ax.annotate(k, (x[k], y[k]), xytext=off, textcoords='offset points')
    ax.text(.02, .97, f'Spearman $\\rho$ = {spearmanr(x, y).statistic:.2f}', transform=ax.transAxes, va='top', weight='bold')
    ax.set(xlabel='Decoding skill (64 neurons)', ylabel='Wheel gain, alone\n(bits per 1,000 spikes)')
    save(fig, 'link')

def shift():
    fig, ax = canvas(3.5)
    for a, b, name, c in [(0, 21, 'Train', VIOLET), (21, 25.5, 'Val.', SLATE), (25.5, 30, 'Test', ORANGE)]:
        ax.axvspan(a, b, color=c, alpha=.12, lw=0)
        ax.text((a+b)/2, 28.5, name, ha='center', color=c, weight='bold')
    ax.plot(np.arange(len(d8))[:30]+.5, d8[:30], color=NAVY, lw=3.5)
    ax.set(xlim=(0, 30), ylim=(0, 34), xlabel='Mouse D8 · time (min)', ylabel='Speed (cm/s)')
    save(fig, 'shift')


def forest(rows, name, height, xlabel):
    """One row per comparison: every mouse (dots), mean and 95 % interval."""
    fig, ax = canvas(height)
    for y, (label, d, color) in enumerate(rows):
        c = contrast(d)
        ax.scatter(d, np.full(len(d), y)+.2, s=45, color=SLATE, alpha=.75, lw=0)
        ax.errorbar(c['mean'], y-.12, xerr=[[c['mean']-c['low']], [c['high']-c['mean']]],
                    fmt='D', ms=11, color=color, lw=3, capsize=7, capthick=2.5)
        ax.text(1.02, y, f"{c['mean']:+.1f}".replace('-', '−'), transform=ax.get_yaxis_transform(),
                va='center', color=color, weight='bold')
    ax.axvline(0, color=NAVY, lw=1.4)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set(ylim=(len(rows)-.5, -.5), xlabel=xlabel)
    save(fig, name)

def parts(results=ROOT/'results'):
    """Ablations and encoder swap (exploratory), paired per mouse."""
    results = Path(results)
    v = pd.concat([pd.read_csv(f) for f in sorted(results.glob('variants_*.csv'))])
    v = v.groupby(['mouse', 'model']).bits.mean().unstack()
    forest([('no gate\n(vs D)', v.no_gate-m.D, SLATE),
            ('shift-only FiLM\n(vs D)', v.shift_only-m.D, SLATE),
            ('latent encoder\n(vs C)', v.latent-m.C, TEAL)], 'parts', 4.3, 'Change in score (bits per 1,000 spikes)')

def transfer(results=ROOT/'results'):
    """Adapting a network pretrained on 12 mice to C1-C4, against training from scratch."""
    t = pd.read_csv(Path(results)/'transfer.csv')
    g = t.groupby(['fraction', 'mouse', 'method']).bits.mean().unstack()
    rows = []
    for fraction, when in [(.1, '2 min'), (1., '20 min')]:
        x = g.loc[fraction]
        rows += [(f'identities only\n{when}', x.frozen-x.scratch, SLATE),
                 (f'all weights\n{when}', x.finetune-x.scratch, TEAL)]
    forest(rows, 'transfer', 5.2, 'Gain over scratch (bits per 1,000 spikes)')


def ladder():
    """Mean test score of each forecaster, from the single-neuron baselines to the full model."""
    rows = [('recent rate', 'recent', SLATE), ('Poisson GLM', 'glm', SLATE), ('A, one neuron', 'A', VIOLET),
            ('B, one neuron + speed', 'B', ORANGE), ('C, 64 neurons', 'C', TEAL), ('D, 64 neurons + speed', 'D', ORANGE)]
    fig, ax = canvas(5.2)
    for y, (label, key, color) in enumerate(rows):
        value = m[key].mean()
        ax.barh(y, value, color=color, height=.68)
        ax.text(value+2, y, f'{value:.1f}', va='center', weight='bold', color=color)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set(xlim=(0, 185), ylim=(len(rows)-.5, -.5), xlabel='Mean score (bits per 1,000 spikes)')
    save(fig, 'ladder')


def scaling_curves(results=ROOT/'results', out=None):
    """One panel per file for the population-size experiment."""
    import scaling
    pm = pd.read_csv(Path(results)/'scaling'/'per_mouse.csv')
    wide = {c: pm.pivot(index='mouse', columns='N', values=c) for c in ('no_speed', 'delta', 'skill')}
    scaling.make_figures(wide, out or OUT)
    # The mean trend is small next to the spread between mice: zoomed version of panel (b).
    sizes = scaling.SIZES
    x, table = np.arange(len(sizes)), wide['delta'][sizes]
    stat = [contrast(table[n]) for n in sizes]
    mid = np.array([v['mean'] for v in stat])
    fig, ax = canvas(5.0)
    ax.errorbar(x, mid, yerr=[mid-[v['low'] for v in stat], [v['high'] for v in stat]-mid],
                color=ORANGE, lw=3.6, marker='o', ms=9, capsize=5, zorder=3)
    ax.axhline(0, color=NAVY, lw=1)
    ax.set_xticks(x, sizes)
    ax.set(ylim=(-6, 9), xlabel='neurons in context, N', ylabel='Speed gain, zoomed\n(bits per 1,000 spikes)')
    for suffix in ('pdf', 'png'):
        fig.savefig((out or OUT)/f'scaling_speed.{suffix}', dpi=200)
    plt.close(fig)


def make_all(results=ROOT/'results', out=ROOT/'figures'):
    global m, d8, OUT
    m, d8 = load(results)
    OUT = Path(out)
    for figure in (task, design, neurons, wheel, decoding, link, shift, ladder):
        figure()
    parts(results); transfer(results); scaling_curves(results)
    return m


if __name__ == '__main__':
    table = make_all(*sys.argv[1:3])
    print(summary(table).to_string(float_format='{:.2f}'.format))
