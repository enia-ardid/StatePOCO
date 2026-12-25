# Extensions: plan written before running them (24 Dec 2026)

Exploratory: designed after the main results were known. Nothing is tuned on test data,
all results are reported, and the main comparison is unchanged.

1. Ablations of D (16 mice, seeds 42/123/2027): gate fixed to 1; FiLM replaced by a shift only.
2. Population encoder (same): C with a bottleneck of 8 latent vectors instead of direct attention.
3. Transfer (C1-C4, seeds 42/123/2027): shared weights pretrained on D and M mice (model C), then
   only unit embeddings trained (lr 1e-2), or all weights fine-tuned (lr 1e-3), compared with
   training from scratch, using 100 % or the first 10 % of the training windows.
