"""Checks of the scaling experiment on synthetic data.  Run: python test_scaling.py"""
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import scaling as sc
import statepoco as sp

# Exact comparisons are made on the CPU, where training is deterministic.
sp.DEVICE = torch.device('cpu')



def data(T=6000):
    recording = sc.arrange(sc.synthetic_pool(T=T), 766640955)
    return sp.make_windows(recording), recording


def test_contexts_are_nested_and_contain_the_target():
    order = sc.context_order(766640955)
    assert all(sorted(row) == list(range(64)) for row in order)
    previous = np.zeros((64, 64), bool)
    for n in [1, 8, 16, 32]:
        mask = sc.allowed_mask(766640955, n)
        assert (mask.sum(1) == n).all() and mask.diagonal().all() and (mask >= previous).all()
        previous = mask
    assert sc.allowed_mask(766640955, 64) is None
    r = sc.synthetic_pool()
    a = sc.arrange(r, 1)
    assert np.array_equal(a['unit_ids'][:64], np.arange(64))            # targets untouched
    assert sorted(a['unit_ids'][64:]) == list(range(64, 256))           # extras shuffled


def test_targets_and_windows_are_those_of_the_main_study():
    (parts, mean), r = data()
    small, small_mean = sp.make_windows(dict(r, X=r['X'][:, :64]))
    for n in sc.SIZES:
        cut, mu = sc.parts_for(parts, mean, n)
        for p, q in zip(cut, small):
            assert np.array_equal(p['y'], q['y']) and np.array_equal(p['speed'], q['speed'])
            assert np.array_equal(p['x'][:, :64], q['x']) and p['x'].shape[1] == max(n, 64)
        assert np.allclose(mu, small_mean)


def test_only_context_neurons_influence_a_forecast():
    torch.manual_seed(0)
    for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
        check_leakage(device)


def check_leakage(device):
    s = torch.randn(4, 20, device=device)
    for n in sc.SIZES:
        net = sc.ContextForecaster(n, sc.allowed_mask(766640955, n)).eval().to(device)
        with torch.no_grad():
            torch.nn.init.normal_(net.identity)
        x = torch.poisson(torch.ones(4, max(n, 64), 20)).to(device)
        with torch.no_grad():
            before = net(x, s)
        assert before.shape == (4, 64, 5)
        target = 5
        context = (set(sc.context_order(766640955)[target, :n]) if n < 64 else set(range(n)))
        for other in range(x.shape[1]):
            if other % 7 and other not in (target,):
                continue
            changed = x.clone()
            changed[:, other] += 5
            with torch.no_grad():
                moved = not torch.allclose(net(changed, s)[:, target], before[:, target], atol=1e-6)
            assert moved == (other in context), (n, other)


def test_same_parameter_count_at_every_size():
    counts = {sum(p.numel() for p in sc.ContextForecaster(n).parameters()) for n in sc.SIZES}
    assert counts == {22405}


def test_n1_and_n64_are_exactly_the_original_models():
    """This is what makes it legitimate to reuse the stored results of A, B, C and D."""
    (parts, mean), _ = data()
    cut64, _ = sc.parts_for(parts, mean, 64)
    for n, speed, model in [(1, 0, 'A'), (1, 1, 'B'), (64, 0, 'C'), (64, 1, 'D')]:
        old = sp.train_model(cut64, model, 42, max_epochs=2)
        new = sp.train_model(cut64, 'D' if speed else 'C', 42, max_epochs=2,
                             build=lambda _, access: sc.ContextForecaster(n))
        assert np.array_equal(old[0], new[0]) and old[2] == new[2], model


def test_training_resumes_and_analysis_runs():
    mice = ['D1', 'D2', 'D3']
    fake = {m: (sc.arrange(sc.synthetic_pool(i, T=6000), sp.SESSIONS[m]), sp.SESSIONS[m])
            for i, m in enumerate(mice)}
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        sc.train(mice[:1], [8], sp.SEEDS[:1], out=folder, max_epochs=1, loader=fake.get)
        first = sc.read_runs(folder)
        sc.train(mice[:1], [8, 16], sp.SEEDS[:1], out=folder, max_epochs=1, loader=fake.get,
                 shard=(0, 1))
        runs = sc.read_runs(folder)
        assert len(first) == 2 and len(runs) == 4                       # nothing repeated
        # analysis on made-up scores with a known trend
        rows = [dict(mouse=m, N=n, speed=v, seed=s, bits=10 * i + np.log2(n) + v * (8 - np.log2(n)))
                for i, m in enumerate(mice) for n in sc.SIZES for v in (0, 1) for s in sp.SEEDS]
        pd.DataFrame(rows).to_csv(folder / 'runs_0of1.csv', index=False)
        skill = lambda m: [dict(mouse=m, N=n, skill=n / 512) for n in sc.SIZES]
        summary, trends = sc.analyze(out=folder, partial=True, decoder=skill)
        primary = trends[trends.role == 'primary'].iloc[0]
        assert np.isclose(primary['mean'], -1)
        assert np.allclose(summary.gain_over_1, np.log2(sc.SIZES))
        assert (folder / 'figures' / 'scaling_speed.png').is_file()


def test_256_units_keep_the_64_original_ones():
    """Unit selection on a fake AllenSDK session: a larger pool only appends columns."""
    rng = np.random.default_rng(0)
    units = rng.choice(10**6, 300, replace=False)
    times = np.arange(0, 1300, 1 / 60)
    session = SimpleNamespace(
        get_stimulus_epochs=lambda: pd.DataFrame(dict(
            stimulus_name=['spontaneous'], start_time=[0.], stop_time=[1300.], duration=[1300.])),
        running_speed=pd.DataFrame(dict(end_time=times, velocity=rng.normal(3, 5, len(times)))),
        invalid_times=pd.DataFrame(dict(start_time=[50.], stop_time=[60.])),
        units=pd.DataFrame(index=units),
        spike_times={u: np.sort(rng.uniform(0, 1300, 1300)) for u in units})
    small, large = sp.bin_session(session, 1), sp.bin_session(session, 1, pool=256)
    assert large['X'].shape == (len(small['X']), 256) and large['eligible'] == 300
    assert len(set(large['unit_ids'])) == 256
    np.testing.assert_array_equal(large['X'][:, :64], small['X'])
    np.testing.assert_array_equal(large['unit_ids'][:64], small['unit_ids'])


if __name__ == '__main__':
    torch.set_num_threads(1)
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            test()
            print('passed:', name)
