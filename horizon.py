"""Exploratory: score at each forecast step, and example predictions for one mouse.
Trains A-D (seed 42) on the sessions found in data/. Run: python horizon.py"""
import numpy as np, pandas as pd, torch
import statepoco as sp

torch.set_num_threads(2)
rows = []
for mouse, sid in sp.SESSIONS.items():
    if not (sp.DATA / f'{sid}.npz').is_file():
        continue
    parts, mean = sp.make_windows(sp.load_recording(mouse))
    y = parts[2]['y']
    keep = {}
    for name in 'ABCD':
        rate = sp.train_model(parts, name, 42)[0]
        keep[name] = rate
        for h in range(sp.H):
            rows.append(dict(mouse=mouse, model=name, step=h + 1,
                             bits=sp.score(rate[:, :, h:h+1], y[:, :, h:h+1], mean)))
        print(mouse, name, sp.score(rate, y, mean), flush=True)
    pd.DataFrame(rows).to_csv(sp.ROOT / 'results' / 'horizon.csv', index=False)
    if mouse == 'C2':
        # all five steps, so that each forecast covers a full 500 ms
        np.savez_compressed(sp.ROOT / 'results' / 'example_C2.npz', y=y, mean=mean,
                            speed=parts[2]['velocity'], A=keep['A'], C=keep['C'])
print('done')
