# Population-size scaling: plan written before any fit (24 Dec 2026)

**Status: exploratory.** The test blocks of all 16 mice had already been seen.

**Question.** As a forecaster is allowed to look at more neurons, what happens to its score,
to the extra value of running speed, and to how well speed can be read from those neurons?

**Hypotheses.** Score and decoding skill increase with N; the gain from speed decreases.

**Design.**
- Targets: the same 64 neurons, windows, split, seeds (42, 123, 2027) and training protocol.
- N = 1, 8, 16, 32, 64, 128, 256 neurons visible per target, the target included.
- N <= 64: per target, a nested random subset of the 64 (seed 2027 and session id).
  N > 64: all 64 targets plus the first N-64 of a random order of the 192 other neurons.
- Same network and same number of parameters (22,405; identity table of 256 rows) at every N.
- N = 1 and N = 64 are the stored models A, B and C, D: same computation, checked bit for bit
  on CPU in test_scaling.py. `scaling.py replicate` checks reproduction on the machine used.
- Decoder: ridge regression on the 2 s spike total of each neuron; averaged over all single
  neurons (N = 1) or 20 random subsets (N = 8, 16, 32).

**Statistics (mouse = unit of analysis, seeds averaged first).**
- Primary: per-mouse slope of the speed gain on log2 N over the seven sizes; mean, 95 % Student
  interval, Wilcoxon signed-rank p.
- Secondary: same slope for the score without speed and for decoding skill; differences
  N=256 - N=1 and N=256 - N=64.
- Sensitivity: everything also without D8 (known speed shift between training and test).
- All sizes and all mice are reported. No size, mouse or seed is chosen after seeing results.

**What would not follow.** A decreasing gain is compatible with overlapping information, but does
not prove redundancy: the network summarises any number of neurons in 32 features per target,
so saturation can also come from the architecture or from optimisation.
