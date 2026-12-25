"""Create statepoco_scaling/<session>.npz (256 units) for the scaling experiment.

    python build_scaling_data.py                     # download the Allen files one at a time
    python build_scaling_data.py "C:/path/to/nwb"    # first use session_<id>.nwb files found there

The binning and unit selection are those of the main study (statepoco.bin_session): the
first 64 units are identical to data/<session>.npz, the other 192 are drawn with seed 2027.
Files that already exist are only checked. Needs allensdk==2.16.2 to build missing files.
"""
import sys
import numpy as np
import pandas as pd
import statepoco as sp
import scaling


def build(mouse, source=None, folder=scaling.DATA):
    """Build (if missing) and check one file. Returns the number of eligible units."""
    sid = sp.SESSIONS[mouse]
    target = folder / f'{sid}.npz'
    if not target.is_file():
        r = sp.bin_from_allen(sid, source, pool=scaling.POOL)
        folder.mkdir(exist_ok=True)
        # Write under a temporary name, so that an interrupted run leaves no partial file.
        partial = folder / f'{sid}.partial.npz'
        np.savez_compressed(partial, **r)
        partial.replace(target)
    scaling.load_pool(mouse, folder)          # compares with the 64-unit file
    with np.load(target, allow_pickle=False) as z:
        return int(z['eligible'])


if __name__ == '__main__':
    source = sys.argv[1] if len(sys.argv) > 1 else None
    rows = []
    for mouse, sid in sp.SESSIONS.items():
        try:
            rows.append(dict(mouse=mouse, session=sid, eligible=build(mouse, source), status='OK'))
        except Exception as error:
            rows.append(dict(mouse=mouse, session=sid, eligible=None, status=str(error)))
        print(mouse, sid, rows[-1]['status'], flush=True)
    scaling.DATA.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(scaling.DATA / 'eligibility.csv', index=False)
    ready = sum(r['status'] == 'OK' for r in rows)
    print(f'{ready}/16 recordings ready')
    sys.exit(ready < 16)
