"""Ablations, latent-bottleneck encoder and cross-mouse transfer. See results/extensions_plan.md.

    python extensions.py variants 0 2     # part 0 of 2 (run both parts, then merge)
    python extensions.py transfer
"""
import copy, sys, random
import numpy as np, pandas as pd, torch
from torch import nn
from torch.nn import functional as F
import statepoco as sp

torch.set_num_threads(1)
SEEDS = sp.SEEDS
Base = sp.Forecaster


class Variant(Base):
    """Base forecaster with one component changed."""
    kind = None

    def __init__(self, n, access, d=32, heads=4):
        super().__init__(n, access, d, heads)
        if self.kind == 'latent':
            self.latents = nn.Parameter(torch.randn(1, 8, d) * .1)
            self.read = nn.MultiheadAttention(d, heads, batch_first=True)

    def forward(self, x, s):
        h = self.local(torch.log1p(x)) + self.identity
        if self.kind == 'latent':                      # units -> 8 latents -> units
            q = self.latents.expand(len(x), -1, -1)
            z_pop = self.read(q, h, h, need_weights=False)[0]
            context = self.attention(h, z_pop, z_pop, need_weights=False)[0]
        else:
            context = self.attention(h, h, h, need_weights=False)[0]
        a, b = self.pop_film(self.norm(h + context)).chunk(2, dim=-1)
        u = h + b if self.kind == 'shift_only' else (1 + a) * h + b
        z = self.state(s)
        gamma, beta = self.fuse(z).chunk(2, dim=-1)
        update = gamma[:, None, :] * u + beta[:, None, :]
        if self.kind == 'no_gate':
            gate = 1.
        else:
            gate = torch.sigmoid(self.gate(torch.cat([u, z[:, None, :].expand_as(u)], dim=-1)))
        return F.softplus(self.head(u + gate * update)) + 1e-6


def variants(part, parts_total):
    jobs = [(m, k, base, s) for m in sp.SESSIONS for s in SEEDS
            for k, base in [('no_gate', 'D'), ('shift_only', 'D'), ('latent', 'C')]]
    out = sp.ROOT / 'results' / f'variants_{part}.csv'
    rows = pd.read_csv(out).to_dict('records') if out.is_file() else []
    done = {(r['mouse'], r['model'], r['seed']) for r in rows}
    cache = {}
    for mouse, kind, base, seed in jobs[part::parts_total]:
        if (mouse, kind, seed) in done:
            continue
        if mouse not in cache:
            cache[mouse] = sp.make_windows(sp.load_recording(mouse))
        parts, mean = cache[mouse]
        Variant.kind = kind
        sp.Forecaster = Variant
        rate, best, history = sp.train_model(parts, base, seed)
        rows.append(dict(mouse=mouse, model=kind, seed=seed, bits=sp.score(rate, parts[2]['y'], mean),
                         best_epoch=best, epochs=len(history)))
        pd.DataFrame(rows).to_csv(out, index=False)
        print(mouse, kind, seed, round(rows[-1]['bits'], 2), flush=True)
    print('done')


def tensors(block, signal='zero'):
    return [torch.as_tensor(block[k], dtype=torch.float32) for k in ('x', signal, 'y')]


@torch.no_grad()
def predict(net, block, identity):
    net.eval()
    x, s, _ = tensors(block)
    net.identity = identity
    return torch.cat([net(x[i:i+64], s[i:i+64]) for i in range(0, len(x), 64)])


def fit(net, train_sets, val_sets, identities, params, lr, seed, max_epochs=150, patience=10):
    """Shared weights in `net`, one identity embedding per recording."""
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    best = np.inf
    for epoch in range(1, max_epochs + 1):
        net.train()
        order = []
        for k, block in enumerate(train_sets):
            idx = rng.permutation(len(block[0]))
            order += [(k, idx[i:i+32]) for i in range(0, len(idx), 32)]
        rng.shuffle(order)
        for k, idx in order:
            x, s, y = (t[idx] for t in train_sets[k])
            net.identity = identities[k]
            opt.zero_grad(set_to_none=True)
            sp.poisson_loss(net(x, s), y).backward()
            opt.step()
        val = np.mean([sp.poisson_loss(predict(net, b, identities[k]).double(),
                                       torch.as_tensor(b['y']).double()).item()
                       for k, b in enumerate(val_sets)])
        if val < best:
            best, chosen = val, epoch
            state = copy.deepcopy(net.state_dict())
            ids = [i.detach().clone() for i in identities]
        elif epoch - chosen == patience:
            break
    net.load_state_dict({k: v for k, v in state.items() if k != 'identity'}, strict=False)
    with torch.no_grad():
        for i, v in zip(identities, ids):
            i.copy_(v)
    return chosen


def transfer():
    data = {m: sp.make_windows(sp.load_recording(m)) for m in sp.SESSIONS}
    source = [m for m in sp.SESSIONS if not m.startswith('C')]
    out = sp.ROOT / 'results' / 'transfer.csv'
    rows = []
    new_identity = lambda: nn.Parameter(torch.zeros(1, sp.N_UNITS, 32))
    for seed in SEEDS:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        net = Base(sp.N_UNITS, 'population')
        ids = [new_identity() for _ in source]
        shared = [p for n, p in net.named_parameters() if n != 'identity']
        epoch = fit(net, [tensors(data[m][0][0]) for m in source], [data[m][0][1] for m in source],
                    ids, shared + ids, 1e-3, seed)
        print('pretrained, seed', seed, 'epoch', epoch, flush=True)
        pretrained = copy.deepcopy({k: v for k, v in net.state_dict().items() if k != 'identity'})
        for mouse in [m for m in sp.SESSIONS if m.startswith('C')]:
            parts, mean = data[mouse]
            for fraction in (1., .1):
                train = tensors(parts[0])
                train = [t[:int(fraction * len(t))] for t in train]
                for method in ('frozen', 'finetune', 'scratch'):
                    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                    model = Base(sp.N_UNITS, 'population')
                    if method != 'scratch':
                        model.load_state_dict(pretrained, strict=False)
                    identity = new_identity()
                    weights = [p for n, p in model.named_parameters() if n != 'identity']
                    params, lr = ([identity], 1e-2) if method == 'frozen' else (weights + [identity], 1e-3)
                    epoch = fit(model, [train], [parts[1]], [identity], params, lr, seed)
                    rate = predict(model, parts[2], identity).numpy()
                    rows.append(dict(mouse=mouse, method=method, fraction=fraction, seed=seed,
                                     bits=sp.score(rate, parts[2]['y'], mean), best_epoch=epoch))
                    pd.DataFrame(rows).to_csv(out, index=False)
                    print(mouse, method, fraction, seed, round(rows[-1]['bits'], 2), flush=True)
    print('done')


if __name__ == '__main__':
    variants(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == 'variants' else transfer()
