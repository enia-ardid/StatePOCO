"""StatePOCO: forecasting spike counts from population activity and running speed.

Everything needed to go from a recording to a score lives in this file:
data loading -> windows -> model -> training -> baselines -> speed decoder.
"""
import copy, gc, hashlib, random, tempfile
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

DT = 0.1            # bin width (s)
L, H = 20, 5        # past bins seen, future bins predicted
N_UNITS = 64
DELAY = 600         # 60 s, for the delayed-speed control
SEEDS = [42, 123, 2027]

# Mouse label -> Allen session id. D: development, M: pilot, C: confirmation
# (the four mice for which the speed comparison was fixed in advance).
SESSIONS = {
    'D1': 766640955, 'D2': 767871931, 'D3': 768515987, 'D4': 771160300,
    'D5': 771990200, 'D6': 774875821, 'D7': 778240327, 'D8': 778998620,
    'M1': 779839471, 'M2': 781842082, 'M3': 786091066, 'M4': 787025148,
    'C1': 789848216, 'C2': 793224716, 'C3': 794812542, 'C4': 816200189,
}
# Fingerprint of the 64 selected unit ids, so a different selection cannot slip in.
UNIT_CHECKSUMS = {
    766640955: 'b236087a7df70557', 767871931: '01391134d68678ae',
    768515987: 'ca791dae715e2913', 771160300: '63aead6d582ae173',
    771990200: '178cddb4935b6f1e', 774875821: '3e65ae0ba62953ea',
    778240327: 'e0b7409d1fb97878', 778998620: '08bfa9dffadf05a2',
    779839471: 'a5bc6244e45f6e66', 781842082: 'b2bbe87487d00e83',
    786091066: '70971b1210ea0869', 787025148: 'e7883926acdc4adc',
    789848216: 'fb13efd122884489', 793224716: 'b55f8b55472fbbba',
    794812542: '41571d9c1c289cab', 816200189: '7fd0950563886930',
}
# Model name -> (which neurons it sees, which extra signal it receives)
MODELS = {
    'A': ('local', 'zero'),        'B': ('local', 'speed'),
    'C': ('population', 'zero'),   'D': ('population', 'speed'),
    'delayed': ('population', 'delayed'),
    'mean_activity': ('population', 'mean_activity'),
}


# ---------------------------------------------------------------- data

def check_recording(r, sid):
    digest = hashlib.sha256(np.asarray(r['unit_ids'], dtype='<i8').tobytes()).hexdigest()[:16]
    if int(r['session_id']) != sid or digest != UNIT_CHECKSUMS[sid]:
        raise ValueError(f'{sid}: unexpected session or unit selection')
    X, v, ok = r['X'], r['speed'], r['valid']
    assert X.shape == (len(v), N_UNITS) and ok.shape == v.shape
    assert np.isclose(r['dt'], DT) and np.isfinite(v[ok]).all()
    assert (X >= 0).all() and np.equal(X, np.floor(X)).all()
    return r


def bin_session(session, sid, pool=N_UNITS):
    """AllenSDK session -> 100 ms spike counts and wheel speed.

    With pool > 64 (scaling experiment) the first 64 columns are the same units as with
    pool = 64, followed by a random draw of the other eligible units."""
    epochs = session.get_stimulus_epochs()
    spontaneous = epochs.stimulus_name.str.lower().isin(['spontaneous', 'spontaneous_activity'])
    period = epochs[spontaneous].sort_values('duration', ascending=False).iloc[0]
    assert period.duration >= 1200
    T = int(np.floor((period.stop_time - period.start_time) / DT))
    edges = period.start_time + DT * np.arange(T + 1)
    a, b = int(.70 * T), int(.85 * T)

    # A wheel sample belongs to the bin in which it ENDS: no look-ahead.
    wheel = session.running_speed
    time, speed = wheel.end_time.to_numpy(float), wheel.velocity.to_numpy(float)
    keep = np.isfinite(speed) & (time > edges[0]) & (time <= edges[-1])
    ix = np.searchsorted(edges, time[keep], side='left') - 1
    count = np.bincount(ix, minlength=T)
    v = np.abs(np.bincount(ix, weights=speed[keep], minlength=T) / np.maximum(count, 1))
    ok = count > 0
    for gap in session.invalid_times.itertuples():
        ok &= ~((edges[:-1] < gap.stop_time) & (edges[1:] > gap.start_time))
    v[~ok] = np.nan
    assert min(ok[:a].mean(), ok[a:b].mean(), ok[b:].mean()) >= .9
    assert v[:a][ok[:a]].std() >= .1

    spikes = session.spike_times

    def counts(unit, end):
        times = np.asarray(spikes[unit])
        times = times[(times >= edges[0]) & (times < edges[end])]
        return np.histogram(times, edges[:end + 1])[0]

    # Units are chosen from TRAINING activity only.
    eligible = [u for u in sorted(session.units.index)
                if u in spikes and counts(u, a)[ok[:a]].mean() / DT >= .5]
    ids = np.sort(np.random.default_rng(42).choice(eligible, N_UNITS, replace=False))
    if pool > N_UNITS:
        if len(eligible) < pool:
            raise ValueError(f'{sid}: {len(eligible)} eligible units, {pool} needed')
        # A separate seed: the draw of the 64 original units must not change.
        extra = np.random.default_rng(2027).permutation(np.setdiff1d(eligible, ids))
        ids = np.r_[ids, extra[:pool - N_UNITS]]
    X = np.stack([counts(u, T) for u in ids], axis=1).astype('float32')
    r = dict(X=X, speed=v.astype('float32'), valid=ok, unit_ids=ids, session_id=sid, dt=DT)
    if pool > N_UNITS:
        r['eligible'] = len(eligible)
    return r


def download_nwb(sid, path):
    import requests
    url = ('https://allen-brain-observatory.s3.us-west-2.amazonaws.com/'
           f'visual-coding-neuropixels/ecephys-cache/session_{sid}/session_{sid}.nwb')
    with requests.get(url, stream=True, timeout=(30, 180)) as reply:
        reply.raise_for_status()
        size = int(reply.headers.get('Content-Length', 0))
        with open(path, 'wb') as f:
            for chunk in reply.iter_content(2**20):
                f.write(chunk)
    if size and Path(path).stat().st_size != size:
        raise IOError(f'{sid}: incomplete download')


def read_npz(path, sid):
    with np.load(path, allow_pickle=False) as z:
        r = {k: z[k] for k in ('X', 'speed', 'valid', 'unit_ids', 'dt', 'session_id')}
    return check_recording(r, sid)


def bin_from_allen(sid, source=None, pool=N_UNITS):
    """Bin session `sid` from session_<sid>.nwb found under `source` (default: data/),
    or from a temporary download of the Allen file."""
    from allensdk.brain_observatory.ecephys.ecephys_session import EcephysSession
    folder = Path(source) if source else DATA
    local_nwb = next(folder.rglob(f'session_{sid}.nwb'), None)
    DATA.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DATA, ignore_cleanup_errors=True) as tmp:
        nwb = local_nwb                      # a local file is read, never removed
        if nwb is None:
            nwb = Path(tmp) / f'session_{sid}.nwb'
            print(f'Downloading session {sid} from the Allen Institute', flush=True)
            download_nwb(sid, nwb)
        session = EcephysSession.from_nwb_path(str(nwb))
        r = bin_session(session, sid, pool)
        del session
        gc.collect()      # release the file handle before deleting (Windows)
    return r


def load_recording(mouse, source=None):
    """Read data/<session>.npz. If it is missing, build it from a file found under
    `source` (an .npz or an Allen .nwb), or else download the NWB file."""
    sid = SESSIONS[mouse]
    packed = DATA / f'{sid}.npz'
    if packed.is_file():
        return read_npz(packed, sid)

    folder = Path(source) if source else DATA
    local_npz = next(folder.rglob(f'{sid}.npz'), None)
    if local_npz:
        r = read_npz(local_npz, sid)
    else:
        r = check_recording(bin_from_allen(sid, source), sid)
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(packed, **r)
    return r


def synthetic_recording():
    """Small fake recording to test the code path. No scientific meaning."""
    rng = np.random.default_rng(42)
    T, n = 10000, 8
    speed = (1 + np.sin(np.arange(T) / 50)).astype(np.float32)
    rates = 0.1 + 0.4 * speed[:, None] * rng.uniform(0.5, 1.5, (1, n))
    return dict(X=rng.poisson(rates).astype(np.float32), speed=speed, valid=np.ones(T, bool))


def make_windows(r):
    """Chronological 70/15/15 split. Returns [train, val, test] and train mean counts."""
    X, v, ok = r['X'], r['speed'], r['valid']
    a, b = int(.7 * len(X)), int(.85 * len(X))

    def standardise(values):           # statistics from the training block only
        train = values[:a][ok[:a]]
        return (values - train.mean()) / max(train.std(), 1e-6)

    speed, mean_activity = standardise(v), standardise(X.mean(1))
    mean = X[:a][ok[:a]].mean(0).clip(1e-6)
    parts = []
    for first, last in [(0, a), (a, b), (b, len(X))]:
        # Forecast times are shared by all models, including the 60 s delayed one.
        starts = np.arange(first + DELAY, last - L - H + 1, H)
        starts = np.array([j for j in starts
                           if ok[j:j + L + H].all() and ok[j - DELAY:j - DELAY + L].all()])
        past = starts[:, None] + np.arange(L)
        future = starts[:, None] + L + np.arange(H)
        assert past.min() - DELAY >= first and future.max() < last
        parts.append(dict(x=X[past].transpose(0, 2, 1), y=X[future].transpose(0, 2, 1),
                          zero=np.zeros_like(speed[past]), speed=speed[past],
                          delayed=speed[past - DELAY], mean_activity=mean_activity[past],
                          velocity=v[past]))
    return parts, mean


# ---------------------------------------------------------------- model

class Forecaster(nn.Module):
    """x: (batch, neurons, 20) spike counts; s: (batch, 20) extra signal.
    Returns expected counts (batch, neurons, 5)."""

    def __init__(self, n, access, d=32, heads=4):
        super().__init__()
        assert access in ('local', 'population')
        self.access = access
        # NOTE: the order of these layers fixes the random initialisation.
        self.local = nn.Sequential(nn.Linear(L, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.identity = nn.Parameter(torch.zeros(1, n, d))
        self.head = nn.Linear(d, H)
        self.attention = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.pop_film = nn.Linear(d, 2 * d)
        self.state = nn.Sequential(nn.Linear(L, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.fuse = nn.Linear(d, 2 * d)
        self.gate = nn.Linear(2 * d, d)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -1.)
        nn.init.zeros_(self.fuse.weight)
        nn.init.zeros_(self.fuse.bias)

    def forward(self, x, s):
        # 1. each neuron's own history
        h = self.local(torch.log1p(x)) + self.identity
        # 2. context: attention across neurons, or the neuron's own value only
        if self.access == 'local':
            att = self.attention
            w = h.shape[-1]
            value = F.linear(h, att.in_proj_weight[2 * w:], att.in_proj_bias[2 * w:])
            context = att.out_proj(value)
        else:
            context = self.attention(h, h, h, need_weights=False)[0]
        a, b = self.pop_film(self.norm(h + context)).chunk(2, dim=-1)
        u = (1 + a) * h + b
        # 3. gated update from the extra signal
        z = self.state(s)
        gamma, beta = self.fuse(z).chunk(2, dim=-1)
        update = gamma[:, None, :] * u + beta[:, None, :]
        gate = torch.sigmoid(self.gate(torch.cat([u, z[:, None, :].expand_as(u)], dim=-1)))
        return F.softplus(self.head(u + gate * update)) + 1e-6


# ---------------------------------------------------------------- training and scores

def poisson_loss(rate, y):
    return (rate - y * rate.log()).mean()


def score(rate, y, mean):
    """Poisson log-likelihood gain over the training mean, bits per 1,000 spikes."""
    rate = np.asarray(rate, float)
    y = np.asarray(y, float)
    ref = np.asarray(mean, float)[None, :, None]
    gain = (y * np.log(rate / ref) - rate + ref).sum()
    return float(1000 * gain / (np.log(2) * y.sum()))


def train_model(parts, model_name, seed, max_epochs=150, patience=10, build=None):
    """Train one model. Returns test predictions, best epoch and learning curve.
    `build(n_inputs, access)` may supply another network (used by scaling.py)."""
    access, signal = MODELS[model_name]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    build = build or Forecaster
    net = build(parts[0]['x'].shape[1], access).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)

    # The three blocks are copied to the device once; batches are then index lookups.
    train, val, test = [[torch.as_tensor(np.ascontiguousarray(block[k]), dtype=torch.float32)
                         .to(DEVICE) for k in ('x', signal, 'y')] for block in parts]
    loader = DataLoader(torch.arange(len(train[0])), batch_size=32, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))

    @torch.no_grad()
    def predict(x, s):
        net.eval()
        return torch.cat([net(x[i:i+64], s[i:i+64]) for i in range(0, len(x), 64)]).cpu()

    target = val[2].cpu().double()
    best, history = np.inf, []
    for epoch in range(1, max_epochs + 1):
        net.train()
        total = torch.zeros((), dtype=torch.float64, device=DEVICE)
        for index in loader:
            index = index.to(DEVICE)
            x, s, y = (t[index] for t in train)
            opt.zero_grad(set_to_none=True)
            loss = poisson_loss(net(x, s), y)
            loss.backward()
            opt.step()
            total += loss.detach().double() * len(x)    # no CPU sync per batch
        value = poisson_loss(predict(*val[:2]).double(), target).item()
        assert np.isfinite(value)
        history.append((epoch, total.item() / len(train[0]), value))
        if value < best:                    # only validation picks the checkpoint
            best, chosen, weights = value, epoch, copy.deepcopy(net.state_dict())
        elif epoch - chosen == patience:
            break
    net.load_state_dict(weights)
    return predict(*test[:2]).numpy(), chosen, history


def baselines(parts, mean, penalties=(1e-4, 1e-3, .01, .1, 1.)):
    """Recent mean rate and a per-neuron Poisson GLM, tuned on validation."""
    train, val, test = parts

    def recent(block, width):
        rates = (block['x'][:, :, -width:].sum(2) + mean) / (width + 1)
        return np.repeat(rates[:, :, None], H, axis=2)

    def glm(alpha):
        coef = np.zeros((len(mean), H, L))
        bias = np.zeros((len(mean), H))
        for i in range(len(mean)):
            for h in range(H):
                y = train['y'][:, i, h]
                if not y.sum():
                    bias[i, h] = np.log(1e-6)
                    continue
                m = PoissonRegressor(alpha=alpha, max_iter=500, tol=1e-6)
                m.fit(np.log1p(train['x'][:, i]).astype(float), y.astype(float))
                coef[i, h], bias[i, h] = m.coef_, m.intercept_
        return lambda block: np.exp(
            np.einsum('wnl,nhl->wnh', np.log1p(block['x']), coef) + bias).clip(1e-6)

    width = max([1, 5, 10, 20], key=lambda w: score(recent(val, w), val['y'], mean))
    predictors = [glm(alpha) for alpha in penalties]
    best_glm = max(predictors, key=lambda p: score(p(val), val['y'], mean))
    return dict(recent=score(recent(test, width), test['y'], mean),
                glm=score(best_glm(test), test['y'], mean))


def decode_speed(parts, separate):
    """Ridge regression of current speed from the same 2 s of spikes.
    Returns 1 - MSE / MSE(predicting the training mean speed)."""
    def features(block):
        totals = block['x'].sum(2, dtype=float)
        return totals if separate else totals.sum(1, keepdims=True)

    x, xv, xt = map(features, parts)
    y, yv, yt = [block['velocity'].mean(1).astype(float) for block in parts]
    scaler = StandardScaler().fit(x)
    x, xv, xt = map(scaler.transform, (x, xv, xt))
    fits = (Ridge(alpha=a).fit(x, y) for a in [.01, .1, 1., 10., 100., 1000., 10000.])
    best = min(fits, key=lambda m: np.mean((m.predict(xv) - yv)**2))
    return float(1 - np.mean((best.predict(xt) - yt)**2) / np.mean((yt - y.mean())**2))
