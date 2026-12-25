"""Create data/<session>.npz for the 16 recordings and check them.

    python download_data.py                     # download what is missing
    python download_data.py "C:/path/to/data"   # first use .npz / .nwb files found there

Each file is compared with the original measurements in results/ (selected units,
speed decoder and speed shift). Reading NWB files needs allensdk==2.16.2.
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
import statepoco as sp

source = sys.argv[1] if len(sys.argv) > 1 else None
decoding = pd.read_csv(sp.ROOT / 'results' / 'decoding.csv').set_index(['mouse', 'features']).skill
shift = pd.read_csv(sp.ROOT / 'results' / 'shift.csv').set_index('mouse')
failed = []
for mouse, sid in sp.SESSIONS.items():
    try:
        r = sp.load_recording(mouse, source)        # also checks the 64 units
        parts, _ = sp.make_windows(r)
        v, ok = r['speed'], r['valid']
        a, b = int(.7 * len(v)), int(.85 * len(v))
        train, test = v[:a][ok[:a]], v[b:][ok[b:]]
        found = [sp.decode_speed(parts, True), sp.decode_speed(parts, False),
                 wasserstein_distance(train, test), 100 * np.mean(test > np.quantile(train, .95))]
        expected = [decoding[mouse, 'units'], decoding[mouse, 'sum'], *shift.loc[mouse, ['W1', 'above95']]]
        if not np.allclose(found, expected, atol=1e-3, rtol=1e-3):
            raise ValueError(f'differs from results/: {np.round(found, 4)} vs {np.round(expected, 4)}')
        print(mouse, sid, 'ok')
    except Exception as error:
        failed.append(mouse)
        print(mouse, sid, 'FAILED:', error)
print(f'{16 - len(failed)}/16 recordings ready' + (f'; failed: {failed}' if failed else ''))
