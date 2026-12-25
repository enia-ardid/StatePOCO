"""Population-size scaling: how does the value of running speed change with neural context?

Targets are always the 64 neurons of the main study. Only the number N of neurons that
the model may look at to forecast each target changes (the target itself included).
Design and pre-specified statistics: results/scaling/PLAN.md.

    python scaling.py check                  # environment and data
    python scaling.py smoke                  # whole code path on synthetic data
    python scaling.py train --mice D1 C1     # pilot (these fits count for the full run)
    python scaling.py eta                    # time left, from the fits done so far
    python scaling.py replicate --mice D1 C1 # do N=1 and N=64 match the stored results here?
    python scaling.py train                  # everything left; restart it at any time
    python scaling.py analyze                # tables and figures
    python scaling.py pack                   # zip results/scaling to send back
"""
import argparse, os, sys, tempfile, time, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

import statepoco as sp

SIZES = [1, 8, 16, 32, 64, 128, 256]
POOL, TARGETS = 256, sp.N_UNITS
# N=1 is exactly models A/B and N=64 exactly models C/D of the main study.
STORED = {(1, 0): 'A', (1, 1): 'B', (64, 0): 'C', (64, 1): 'D'}
NEW_SIZES = [n for n in SIZES if n not in (1, 64)]
CONTEXT_SEED = 2027      # which neurons form each context (not the training seed)
DRAWS = 20               # random neuron subsets for the decoder when 1 < N < 64
DATA = sp.ROOT / 'statepoco_scaling'
OUT = sp.ROOT / 'results' / 'scaling'
KEY = ['mouse', 'N', 'speed', 'seed']


# ---------------------------------------------------------------- data and contexts

def load_pool(mouse, data=DATA):
    """256-neuron recording, checked against the 64-neuron file of the main study.
    Columns 0..63 stay the targets; columns 64..255 are put in a seeded random order,
    so that any prefix of them is a random subset."""
    sid = sp.SESSIONS[mouse]
    path = Path(data) / f'{sid}.npz'
    if not path.is_file():
        raise FileNotFoundError(f'{mouse}: missing {path}')
    with np.load(path, allow_pickle=False) as z:
        r = {k: z[k] for k in ('X', 'speed', 'valid', 'unit_ids', 'dt', 'session_id')}
    base = sp.load_recording(mouse)          # checks the 64 original unit ids
    problems = []
    if r['X'].ndim != 2 or r['X'].shape != (len(base['X']), POOL):
        problems.append(f"X has shape {r['X'].shape}, expected ({len(base['X'])}, {POOL})")
    else:
        if int(r['session_id']) != sid or not np.isclose(r['dt'], sp.DT):
            problems.append('wrong session_id or dt')
        if len(set(r['unit_ids'].tolist())) != POOL:
            problems.append('unit_ids are not 256 distinct units')
        if not np.array_equal(r['unit_ids'][:TARGETS], base['unit_ids']):
            problems.append('the first 64 unit_ids differ from the main study')
        if not np.array_equal(r['X'][:, :TARGETS], base['X']):
            problems.append('the first 64 columns of X differ from the main study')
        if not np.array_equal(r['speed'], base['speed'], equal_nan=True):
            problems.append('speed differs from the main study')
        if not np.array_equal(r['valid'], base['valid']):
            problems.append('valid mask differs from the main study')
        if (r['X'] < 0).any() or not np.equal(r['X'], np.floor(r['X'])).all():
            problems.append('X is not made of spike counts')
    if problems:
        raise ValueError(f'{mouse} ({sid}): ' + '; '.join(problems))
    return arrange(r, sid)


def arrange(r, sid):
    """Shuffle the context-only columns with a seed tied to the session."""
    extra = TARGETS + np.random.default_rng([CONTEXT_SEED, sid, 0]).permutation(POOL - TARGETS)
    columns = np.concatenate([np.arange(TARGETS), extra])
    return dict(r, X=r['X'][:, columns].astype('float32'), unit_ids=r['unit_ids'][columns])


def context_order(sid):
    """(64, 64) array: row i lists neuron i first, then the other targets in random order.
    The context of target i at size N <= 64 is its first N entries: nested by construction."""
    rng = np.random.default_rng([CONTEXT_SEED, sid, 1])
    others = np.arange(TARGETS)
    return np.stack([np.concatenate([[i], rng.permutation(others[others != i])])
                     for i in range(TARGETS)])


def allowed_mask(sid, n):
    """Which of the 64 targets (columns) each target (rows) may see; None means all."""
    if n >= TARGETS:
        return None
    mask = np.zeros((TARGETS, TARGETS), bool)
    np.put_along_axis(mask, context_order(sid)[:, :n], True, axis=1)
    return mask


def parts_for(parts, mean, n):
    """Same windows as the main study; inputs cut to what size N needs, 64 targets."""
    width = max(n, TARGETS)
    return [dict(p, x=p['x'][:, :width], y=p['y'][:, :TARGETS]) for p in parts], mean[:TARGETS]


# ---------------------------------------------------------------- model

class ContextForecaster(sp.Forecaster):
    """The same network as the main study, forecasting the first 64 input neurons
    from a context of N neurons. The identity table always has 256 rows, so the
    number of parameters is the same at every N."""

    def __init__(self, n, allowed=None):
        super().__init__(POOL, 'local' if n == 1 else 'population')
        blocked = None if (allowed is None or n == 1) else torch.as_tensor(~allowed)
        self.register_buffer('blocked', blocked, persistent=False)

    def forward(self, x, s):
        m = x.shape[1]                                   # 64, or N when N > 64
        h = self.local(torch.log1p(x)) + self.identity[:, :m]
        target = h if m == TARGETS else h[:, :TARGETS]
        if self.access == 'local':
            att, w = self.attention, h.shape[-1]
            value = F.linear(target, att.in_proj_weight[2 * w:], att.in_proj_bias[2 * w:])
            context = att.out_proj(value)
        else:
            context = self.attention(target, h, h, attn_mask=self.blocked,
                                     need_weights=False)[0]
        a, b = self.pop_film(self.norm(target + context)).chunk(2, dim=-1)
        u = (1 + a) * target + b
        z = self.state(s)
        gamma, beta = self.fuse(z).chunk(2, dim=-1)
        update = gamma[:, None, :] * u + beta[:, None, :]
        gate = torch.sigmoid(self.gate(torch.cat([u, z[:, None, :].expand_as(u)], dim=-1)))
        return F.softplus(self.head(u + gate * update)) + 1e-6


def fit_one(parts, mean, sid, n, speed, seed, max_epochs=150):
    cut, mu = parts_for(parts, mean, n)
    allowed = allowed_mask(sid, n)
    start = time.perf_counter()
    rate, best, history = sp.train_model(
        cut, 'D' if speed else 'C', seed, max_epochs=max_epochs,
        build=lambda n_inputs, access: ContextForecaster(n, allowed))
    return dict(bits=sp.score(rate, cut[2]['y'], mu), best_epoch=best, epochs=len(history),
                seconds=round(time.perf_counter() - start, 1),
                device=str(sp.DEVICE), torch=torch.__version__)


# ---------------------------------------------------------------- running

def write_csv(table, path):
    """Atomic write: an interruption never leaves a half-written file."""
    handle, tmp = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    os.close(handle)
    table.to_csv(tmp, index=False)
    os.replace(tmp, path)


def read_runs(out, pattern='runs*.csv'):
    files = sorted(Path(out).glob(pattern))
    if not files:
        return pd.DataFrame(columns=KEY + ['bits', 'seconds'])
    return pd.concat(map(pd.read_csv, files), ignore_index=True).drop_duplicates(KEY, keep='last')


def jobs_for(mice, sizes, seeds):
    return [(m, n, v, s) for m in mice for s in seeds for n in sizes for v in (0, 1)]


def train(mice, sizes, seeds, data=DATA, out=OUT, shard=(0, 1), name=None, max_epochs=150,
          loader=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    index, total = shard
    path = out / (name or f'runs_{index}of{total}.csv')
    pattern = 'replicate.csv' if name == 'replicate.csv' else 'runs*.csv'
    jobs = jobs_for(mice, sizes, seeds)[index::total]
    done = {tuple(r) for r in read_runs(out, pattern)[KEY].itertuples(index=False)}
    todo = [j for j in jobs if j not in done]
    print(f'Device: {sp.DEVICE} | {len(todo)} fits to do, {len(jobs) - len(todo)} already saved')
    rows = pd.read_csv(path).to_dict('records') if path.is_file() else []
    loader = loader or (lambda mouse: (load_pool(mouse, data), sp.SESSIONS[mouse]))
    current = None
    for k, (mouse, n, speed, seed) in enumerate(todo, 1):
        if mouse != current:
            recording, sid = loader(mouse)
            parts, mean = sp.make_windows(recording)
            current = mouse
        row = dict(mouse=mouse, N=n, speed=speed, seed=seed,
                   **fit_one(parts, mean, sid, n, speed, seed, max_epochs))
        rows.append(row)
        write_csv(pd.DataFrame(rows), path)
        print(f'[{k}/{len(todo)}] {mouse} N={n:<3d} speed={speed} seed={seed}: '
              f'{row["bits"]:8.2f} bits, {row["epochs"]} epochs, {row["seconds"]:.0f} s', flush=True)
    print('Done.')


def eta(out=OUT):
    runs = read_runs(out)
    if runs.empty:
        sys.exit('No fits saved yet: run the pilot first.')
    per_size = runs.groupby('N').seconds.mean()
    done = {tuple(r) for r in runs[KEY].itertuples(index=False)}
    left = [j for j in jobs_for(sp.SESSIONS, NEW_SIZES, sp.SEEDS) if j not in done]
    seconds = sum(per_size.get(j[1], runs.seconds.mean()) for j in left)
    print('Mean seconds per fit by size:\n' + per_size.round(1).to_string())
    print(f'{len(left)} fits left, about {seconds / 3600:.1f} h in a single process.')


def replicate(mice, data=DATA, out=OUT):
    """Re-train N=1 and N=64 through this pipeline and compare with results/scores.csv."""
    train(mice, [1, 64], sp.SEEDS, data, out, name='replicate.csv')
    new = read_runs(out, 'replicate.csv')
    both = new.merge(stored_scores(), on=KEY, suffixes=('', '_stored'))
    both['difference'] = both.bits - both.bits_stored
    print(both[KEY + ['bits', 'bits_stored', 'difference']].round(3).to_string(index=False))
    worst = both.difference.abs().max()
    print(f'Largest absolute difference: {worst:.3f} bits')
    print('Stored results can be reused.' if worst <= 1.0 else
          'Differences above 1 bit: rerun these sizes here with  python scaling.py train --sizes 1 64')


def stored_scores():
    s = pd.read_csv(sp.ROOT / 'results' / 'scores.csv')
    rows = []
    for (n, speed), model in STORED.items():
        part = s[s.model == model]
        rows.append(part.assign(N=n, speed=speed)[KEY + ['bits']])
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- analysis

def decoding(mouse, data=DATA, parts=None, sid=None):
    """Ridge decoder of current speed from N neurons, averaged over random nested subsets."""
    if parts is None:
        sid = sp.SESSIONS[mouse]
        parts, _ = sp.make_windows(load_pool(mouse, data))
    rng = np.random.default_rng([CONTEXT_SEED, sid, 2])
    orders = [rng.permutation(TARGETS) for _ in range(DRAWS)]
    rows = []
    for n in SIZES:
        if n == 1:
            subsets = [np.array([i]) for i in range(TARGETS)]      # every single neuron
        elif n < TARGETS:
            subsets = [np.sort(order[:n]) for order in orders]
        else:
            subsets = [np.arange(n)]
        values = [sp.decode_speed([dict(x=p['x'][:, keep], velocity=p['velocity']) for p in parts],
                                  True) for keep in subsets]
        rows.append(dict(mouse=mouse, N=n, skill=float(np.mean(values))))
    return rows


def per_mouse_table(out):
    """One row per mouse and N: score without and with speed (seeds averaged), and their difference."""
    runs = read_runs(out)
    rerun = runs[runs.N.isin([1, 64])]
    wanted = set(jobs_for(sorted(runs.mouse.unique()), [1, 64], sp.SEEDS))
    use_rerun = wanted <= {tuple(r) for r in rerun[KEY].itertuples(index=False)}
    ends = rerun if use_rerun else stored_scores()
    all_rows = pd.concat([runs[~runs.N.isin([1, 64])][KEY + ['bits']], ends[KEY + ['bits']]],
                         ignore_index=True)
    seeds = all_rows.groupby(['mouse', 'N', 'speed']).seed.nunique()
    complete = seeds[seeds == len(sp.SEEDS)].index
    m = all_rows.groupby(['mouse', 'N', 'speed']).bits.mean().loc[complete].unstack('speed')
    m.columns = ['no_speed', 'with_speed']
    m = m.dropna()
    m['delta'] = m.with_speed - m.no_speed
    return m.reset_index(), ('rerun with scaling.py' if use_rerun else 'main study (results/scores.csv)')


def interval(values):
    values = np.asarray(values, float)
    n, mean = len(values), values.mean()
    half = stats.t.ppf(.975, n - 1) * values.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return dict(mean=mean, low=mean - half, high=mean + half, positive=int((values > 0).sum()), mice=n)


def trend_table(wide):
    """Pre-specified tests. `wide[measure]` has one row per mouse and one column per N."""
    x = np.log2(SIZES)
    rows = []

    def add(label, role, values, expected):
        r = dict(quantity=label, role=role, expected=expected, **interval(values))
        r['wilcoxon_p'] = stats.wilcoxon(values).pvalue if np.any(values != 0) else 1.
        rows.append(r)

    for drop, suffix in [([], ''), (['D8'], ', without D8')]:
        d, s0, k = [wide[c].drop(index=drop, errors='ignore')[SIZES] for c in ('delta', 'no_speed', 'skill')]
        if len(d) < 2:
            continue
        slope = lambda t: np.polyfit(x, t.to_numpy().T, 1)[0]
        role = 'sensitivity' if drop else None
        add('speed gain: slope per doubling of N' + suffix, role or 'primary', slope(d), '< 0')
        add('forecast score: slope per doubling' + suffix, role or 'secondary', slope(s0), '> 0')
        add('decoding skill: slope per doubling' + suffix, role or 'secondary', slope(k), '> 0')
        add('speed gain: N=256 minus N=1' + suffix, role or 'secondary', (d[256] - d[1]).to_numpy(), '< 0')
        add('speed gain: N=256 minus N=64' + suffix, role or 'secondary', (d[256] - d[64]).to_numpy(), '< 0')
        add('forecast score: N=256 minus N=64' + suffix, role or 'secondary', (s0[256] - s0[64]).to_numpy(), '> 0')
    return pd.DataFrame(rows)


def make_figures(wide, folder):
    import matplotlib.pyplot as plt
    import figures as style                      # colours and fonts of the other figures
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    mice = len(wide['delta'])
    gain = wide['no_speed'].sub(wide['no_speed'][1], axis=0)
    panels = [('scaling_forecast', gain, 'Gain over N = 1\n(bits per 1,000 spikes)', 'Forecasting, no speed', 'mean'),
              ('scaling_speed', wide['delta'], 'Speed gain\n(bits per 1,000 spikes)', 'Added value of speed', 'mean'),
              ('scaling_decoding', wide['skill'], 'Decoding skill\n(1 = perfect)', 'Speed read from spikes', 'median')]
    x = np.arange(len(SIZES))

    def draw(ax, table, ylabel, kind, size, color):
        table = table[SIZES]
        ax.plot(x, table.to_numpy().T, color=color, lw=size / 14, alpha=.22)
        if kind == 'mean':
            stat = [interval(table[n]) for n in SIZES]
            mid = np.array([v['mean'] for v in stat])
            low, high = np.array([v['low'] for v in stat]), np.array([v['high'] for v in stat])
        else:
            mid, low, high = [table.quantile(q).to_numpy() for q in (.5, .25, .75)]
        ax.errorbar(x, mid, yerr=[mid - low, high - mid], color=color, lw=size / 6,
                    marker='o', ms=size / 2.5, capsize=size / 4, zorder=3)
        ax.axhline(0, color=style.NAVY, lw=1)
        ax.set_xticks(x, SIZES)
        ax.set_xlabel('neurons in context, N')
        ax.set_ylabel(ylabel)

    def save(fig, name):
        for suffix in ('pdf', 'png'):
            fig.savefig(folder / f'{name}.{suffix}', dpi=200)
        plt.close(fig)

    colors = style.TEAL, style.ORANGE, style.VIOLET
    for (name, table, ylabel, _, kind), color in zip(panels, colors):     # one panel per file
        fig, ax = style.canvas(5.0)
        draw(ax, table, ylabel, kind, 20, color)
        save(fig, name)
    with plt.rc_context({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
                         'xtick.labelsize': 7, 'ytick.labelsize': 8}):      # report: full width
        fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.3), layout='constrained')
        for ax, (_, table, ylabel, title, kind), color in zip(axes, panels, colors):
            draw(ax, table, ylabel, kind, 8, color)
            ax.set_title(title)
        fig.suptitle(f'{mice} mice; thin lines: one mouse', fontsize=7)
        save(fig, 'scaling')


def analyze(data=DATA, out=OUT, partial=False, decoder=None):
    out = Path(out)
    table, source = per_mouse_table(out)
    complete = [m for m, g in table.groupby('mouse') if set(g.N) == set(SIZES)]
    complete = [m for m in sp.SESSIONS if m in complete] or complete
    missing = [m for m in sp.SESSIONS if m not in complete]
    if missing and not partial:
        sys.exit(f'Incomplete: {len(missing)} mice lack some fits ({", ".join(missing)}).\n'
                 'Finish  python scaling.py train  or add --partial (not for reporting).')
    if len(complete) < 2:
        sys.exit('Need at least two complete mice.')
    with threadpool_limits(limits=1):
        decode = decoder or (lambda m: decoding(m, data))
        skill = pd.DataFrame([row for m in complete for row in decode(m)])
    table = table[table.mouse.isin(complete)].merge(skill, on=['mouse', 'N'])
    write_csv(table, out / 'per_mouse.csv')
    wide = {c: table.pivot(index='mouse', columns='N', values=c).loc[complete]
            for c in ('no_speed', 'with_speed', 'delta', 'skill')}

    summary = []
    for n in SIZES:
        d = interval(wide['delta'][n])
        g = interval(wide['no_speed'][n] - wide['no_speed'][1])
        summary.append(dict(N=n, score_no_speed=wide['no_speed'][n].mean(),
                            score_with_speed=wide['with_speed'][n].mean(),
                            gain_over_1=g['mean'], gain_low=g['low'], gain_high=g['high'],
                            speed_gain=d['mean'], speed_low=d['low'], speed_high=d['high'],
                            mice_speed_helps=d['positive'], mice=d['mice'],
                            decoding_median=wide['skill'][n].median(),
                            decoding_mean=wide['skill'][n].mean()))
    summary = pd.DataFrame(summary)
    trends = trend_table(wide)
    write_csv(summary, out / 'summary.csv')
    write_csv(trends, out / 'trends.csv')
    make_figures(wide, out / 'figures')
    note = f'N=1 and N=64 scores taken from: {source}.'
    if missing:
        note += f' PARTIAL ANALYSIS, {len(complete)} of 16 mice: do not report.'
    (out / 'NOTE.txt').write_text(note + '\n', encoding='utf-8')
    print(note, summary.round(2).to_string(index=False), trends.round(4).to_string(index=False), sep='\n\n')
    return summary, trends


# ---------------------------------------------------------------- utilities

def check(data=DATA):
    print('Python', sys.version.split()[0], '| torch', torch.__version__, '| CUDA',
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT AVAILABLE')
    bad = 0
    for mouse in sp.SESSIONS:
        try:
            r = load_pool(mouse, data)
            with np.load(Path(data) / f'{sp.SESSIONS[mouse]}.npz') as z:
                eligible = int(z['eligible']) if 'eligible' in z else -1
            print(f'{mouse:3s} OK   T={len(r["X"])}  eligible={eligible}')
        except (OSError, ValueError, KeyError, AssertionError) as error:
            bad += 1
            print(f'{mouse:3s} FAIL {error}')
    print(f'{16 - bad}/16 recordings ready')
    if bad:
        sys.exit(1)


def synthetic_pool(seed=0, T=6000):
    """Fake 256-neuron recording driven by 'speed'. No scientific meaning."""
    rng = np.random.default_rng(seed)
    speed = (1 + np.sin(np.arange(T) / 50)).astype('float32')
    rates = .1 + .4 * speed[:, None] * rng.uniform(0., 1.5, (1, POOL))
    return dict(X=rng.poisson(rates).astype('float32'), speed=speed, valid=np.ones(T, bool),
                unit_ids=np.arange(POOL))


def smoke():
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        fake = {m: (arrange(synthetic_pool(i), sp.SESSIONS[m]), sp.SESSIONS[m])
                for i, m in enumerate(['D1', 'D2'])}
        train(list(fake), SIZES, sp.SEEDS[:1], out=folder, max_epochs=1, loader=fake.get)
        runs = read_runs(folder)
        assert len(runs) == 2 * len(SIZES) * 2 and np.isfinite(runs.bits).all()
        train(list(fake), SIZES, sp.SEEDS[:1], out=folder, max_epochs=1, loader=fake.get)  # resume
        wide = {}
        table = runs.pivot_table(index=['mouse', 'N'], columns='speed', values='bits')
        table.columns = ['no_speed', 'with_speed']
        table['delta'] = table.with_speed - table.no_speed
        skill = [row for m, (r, sid) in fake.items()
                 for row in decoding(m, parts=sp.make_windows(r)[0], sid=sid)]
        table = table.reset_index().merge(pd.DataFrame(skill), on=['mouse', 'N'])
        for c in ('no_speed', 'with_speed', 'delta', 'skill'):
            wide[c] = table.pivot(index='mouse', columns='N', values=c)
        assert len(trend_table(wide)) == 12
        make_figures(wide, folder / 'figures')
        assert (folder / 'figures' / 'scaling.pdf').stat().st_size > 1000
    print('Smoke test passed.')


def pack(out=OUT):
    target = sp.ROOT / 'scaling_results.zip'
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(Path(out).rglob('*')):
            if p.is_file() and p.suffix != '.tmp':
                z.write(p, p.relative_to(sp.ROOT))
    print('Written', target)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('command', choices=['check', 'smoke', 'train', 'eta', 'replicate', 'analyze', 'pack'])
    parser.add_argument('--mice', nargs='+', choices=sp.SESSIONS, default=list(sp.SESSIONS))
    parser.add_argument('--sizes', nargs='+', type=int, choices=SIZES, default=NEW_SIZES)
    parser.add_argument('--seeds', nargs='+', type=int, default=sp.SEEDS)
    parser.add_argument('--shard', nargs=2, type=int, default=[0, 1], metavar=('I', 'OF'),
                        help='run part I (from 0) of OF, to use several terminals at once')
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    if sp.DEVICE.type == 'cpu':
        torch.set_num_threads(1)
    if args.command == 'check':
        check(args.data)
    elif args.command == 'smoke':
        smoke()
    elif args.command == 'train':
        train(args.mice, args.sizes, args.seeds, args.data, shard=tuple(args.shard))
    elif args.command == 'eta':
        eta()
    elif args.command == 'replicate':
        replicate(args.mice, args.data)
    elif args.command == 'analyze':
        analyze(args.data, partial=args.partial)
    else:
        pack()


if __name__ == '__main__':
    main()
