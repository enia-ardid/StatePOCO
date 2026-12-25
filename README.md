# StatePOCO

**Enia Ardid · MVA Deep Learning**

**Simultaneously recorded neurons improve the forecast of a neuron's spikes, and their activity already reflects the mouse's running speed.**

![Forecasting, value of running speed and speed decoding against the number of visible neurons](results/scaling/figures/scaling.png)

16 mice, Allen Neuropixels, a small POCO-inspired network:

- a network seeing one neuron at a time beats a per-neuron Poisson GLM in all 16 mice (+16.9 bits);
- access to the other neurons improves the forecast in 15 mice (+10.6 bits per 1,000 spikes);
- running speed can be decoded from their spikes (median skill 0.73);
- with them visible, a speed input adds no clear benefit (+0.35 bits, against +2.80 for a neuron alone; the
  difference, -2.46 [-5.01, 0.09], is suggestive only);
- from 1 to 256 visible neurons, forecasts and decoding improve and the value of speed decreases by 0.48 bits per
  doubling [-0.93, -0.04], a modest, exploratory trend.

**Start with [StatePOCO.ipynb](StatePOCO.ipynb)**, which explains the whole project.

## Setup

Python 3.11. Windows (PowerShell):

    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128   # NVIDIA GPU
    pip install -r requirements.txt

Linux or macOS: `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.

## Reproduce

Open the notebook with `jupyter lab StatePOCO.ipynb`. All data are included, and the measurements of
the original runs are in `results/`, so tables and figures can be redrawn without retraining.

| What | Command | Retrains? |
|---|---|---|
| Quick check | `python run.py --smoke` | tiny, synthetic |
| Main statistics and figures | `python figures.py` | no |
| Extension statistics | `python analyze_extensions.py` | no |
| Population-size tables and figures | `python scaling.py analyze` | decoder only |
| Multi-panel figures (`figures/paper/`) | `python horizon.py`, then `python paper_figures.py` | `horizon.py` does |
| Main experiment, 288 fits | `python run.py`, then `python figures.py runs/latest` | yes, GPU advised |
| Ablations and new mice | `python extensions.py variants 0 2` and `... 1 2`, then `python extensions.py transfer` | yes |
| Population size, 480 fits | `python scaling.py train` (see below) | yes, GPU advised |

Retrained scores can differ slightly between machines.

## Data

`data/<session>.npz` holds spike counts (100 ms bins, 64 units), wheel speed and a validity mask.
If a file is missing it is rebuilt from the Allen Institute's public bucket (a few GB per session,
deleted afterwards); `python download_data.py` does this for all 16. Use of the data is subject to the
[Allen Institute terms](https://alleninstitute.org/terms-of-use/).

## Population-size scaling (exploratory)

How do the forecast, the value of speed and speed decoding change when a model can look at
N = 1, 8, 16, 32, 64, 128 or 256 neurons while forecasting the same 64? Design and statistics:
`results/scaling/PLAN.md`; notebook section 8.

Data: `statepoco_scaling/<session>.npz`, 256 units per mouse; the first 64 columns are those of `data/`, in the same
order, and the other 192 are a random draw (seed 2027) among the units firing at least 0.5 spikes/s in training.
The files are included. To rebuild them from the Allen Institute data (needs `allensdk==2.16.2`, a few GB per
session downloaded and then deleted):

    python build_scaling_data.py                     # builds what is missing, checks the rest
    python build_scaling_data.py "C:/path/to/nwb"    # use session_<id>.nwb files you already have

Then:

    python test_scaling.py                   # unit tests, synthetic data
    python scaling.py smoke                  # whole code path on this machine's device
    python scaling.py check                  # the 16 files against data/
    python scaling.py train --mice D1 C1     # pilot, kept as part of the full run
    python scaling.py eta                    # estimated time left
    python scaling.py replicate --mice D1 C1 # stored N=1 and N=64 results reproduce here?
    python scaling.py train                  # all 480 fits; resumes after an interruption
    python scaling.py analyze                # tables and figures in results/scaling/
    python scaling.py pack                   # scaling_results.zip

To use two terminals at once: `python scaling.py train --shard 0 2` and `--shard 1 2`.
No packages beyond `requirements.txt` are needed. The results of the run on an RTX 5060 Ti are in `results/scaling/`;
`eligibility.csv` in `statepoco_scaling/` lists how many units qualified in each mouse.

## Layout

| Path | Content |
|---|---|
| `statepoco.py` | data, windows, model, training, baselines, decoder |
| `run.py` | the experiment |
| `build_scaling_data.py` | 256-unit recordings for the scaling experiment |
| `scaling.py`, `test_scaling.py` | population-size scaling and its tests |
| `figures.py`, `paper_figures.py`, `figures/` | statistics and figures |
| `extensions.py` | ablations, latent-bottleneck encoder, adaptation to new mice (exploratory, plan in `results/extensions_plan.md`) |
| `analyze_extensions.py` | paired comparisons for the extensions |
| `results/` | per-mouse, per-seed measurements of the original runs |

`results/` comes from the original runs (Windows, PyTorch 2.7.1 + CUDA), converted to one format.
The code here is a consolidation of the scripts used for those runs.

Model names in the tables: `A`, `B` = isolated neuron without / with speed; `C`, `D` = population
without / with speed; `delayed` = speed from 60 s earlier; `mean_activity` = population average
instead of speed; `glm`, `recent` = single-neuron baselines.

## Building the data folder

`python download_data.py` downloads the missing sessions. `python download_data.py "folder"` first looks in `folder` (and its subfolders) for `<session>.npz` or `session_<session>.nwb` files. Each recording is checked against `results/`.
