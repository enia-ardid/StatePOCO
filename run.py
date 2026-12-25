"""Train and evaluate everything.

    python run.py --smoke               # one-minute check on fake data
    python run.py                       # all 16 mice, 6 models x 3 seeds (GPU recommended)
    python run.py --mice D1 C1          # only some mice

Results go to runs/latest/ with the same layout as results/. Seeds already trained
for a mouse are skipped, so an interrupted run can simply be restarted.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import statepoco as sp


def run_mouse(name, recording, seeds, smoke=False):
    parts, mean = sp.make_windows(recording)
    test = parts[2]['y']
    scores, curves = [], []

    with threadpool_limits(limits=1):
        for model, value in sp.baselines(parts, mean, **({'penalties': [.01]} if smoke else {})).items():
            scores.append(dict(mouse=name, model=model, seed=-1, bits=value))
        decoding = [dict(mouse=name, features=label, skill=sp.decode_speed(parts, separate))
                    for label, separate in [('units', True), ('sum', False)]]

    for seed in seeds:
        for model in sp.MODELS:
            rate, best, history = sp.train_model(parts, model, seed, max_epochs=2 if smoke else 150)
            scores.append(dict(mouse=name, model=model, seed=seed, bits=sp.score(rate, test, mean),
                               best_epoch=best, epochs=len(history)))
            curves += [dict(mouse=name, model=model, seed=seed, epoch=e, train=t, val=v)
                       for e, t, v in history]
            print(f'{name} {model:13s} seed {seed}: {scores[-1]["bits"]:8.2f} bits', flush=True)

    speed, ok = recording['speed'], recording['valid']
    a, b = int(.7 * len(ok)), int(.85 * len(ok))
    train_speed, test_speed = speed[:a][ok[:a]], speed[b:][ok[b:]]
    from scipy.stats import wasserstein_distance
    shift = [dict(mouse=name, W1=wasserstein_distance(train_speed, test_speed),
                  above95=100 * np.mean(test_speed > np.quantile(train_speed, .95)))]
    minute = np.arange(len(speed)) // 600
    means = pd.Series(np.where(ok, speed, np.nan)).groupby(minute).mean()
    minutes = [dict(mouse=name, minute=int(k), speed=v) for k, v in means.items()]
    return dict(scores=scores, learning=curves, decoding=decoding, shift=shift, speed_minutes=minutes)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--mice', nargs='+', choices=sp.SESSIONS, default=list(sp.SESSIONS))
    parser.add_argument('--seeds', nargs='+', type=int, default=sp.SEEDS)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--out', type=Path, default=sp.ROOT / 'runs' / 'latest')
    args = parser.parse_args()
    if sp.DEVICE.type == 'cpu':
        torch.set_num_threads(2)
    print('Device:', sp.DEVICE)

    if args.smoke:
        run_mouse('S1', sp.synthetic_recording(), [42], smoke=True)
        print('Smoke test passed.')
        return

    for name in args.mice:
        folder = args.out / 'per_mouse' / name
        previous, seeds = {}, args.seeds
        if (folder / 'scores.csv').exists():
            previous = {key: pd.read_csv(folder / f'{key}.csv') for key in ['scores', 'learning']}
            done = set(previous['scores'].seed)
            seeds = [seed for seed in args.seeds if seed not in done]
            if not seeds:
                print(name, 'already done for seeds', args.seeds)
                continue
        tables = run_mouse(name, sp.load_recording(name), seeds)
        folder.mkdir(parents=True, exist_ok=True)
        for key in ['learning', 'decoding', 'shift', 'speed_minutes', 'scores']:
            table = pd.DataFrame(tables[key])
            if key in previous:        # keep the seeds trained in earlier runs
                table = pd.concat([previous[key], table]).drop_duplicates(
                    ['mouse', 'model', 'seed'] + (['epoch'] if key == 'learning' else []), keep='last')
            table.to_csv(folder / f'{key}.csv', index=False)

    for key in ['scores', 'learning', 'decoding', 'shift', 'speed_minutes']:
        files = sorted((args.out / 'per_mouse').glob(f'*/{key}.csv'))
        pd.concat(map(pd.read_csv, files)).to_csv(args.out / f'{key}.csv', index=False)
    print('Written to', args.out)


if __name__ == '__main__':
    main()
