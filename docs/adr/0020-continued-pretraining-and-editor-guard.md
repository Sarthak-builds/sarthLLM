# ADR-0020: Continue pretraining on unseen shards, and guard the Editor's output

- **Status:** accepted (extends [ADR-0008](0008-training-recipe.md) and [ADR-0011](0011-sft-text-cleanup-editor.md))
- **Date:** 2026-12-12

## Context

Run 1 trained on 495M tokens (4 per parameter) and stopped with the test loss still falling (3.85,
HellaSwag 0.31 ± 0.02). Reproductions of this model size use 7-10B tokens. The other half of the 1.0B-token
shards had already been built and was never used. The Editor fine-tuned from that base was worse than copying
its input, and the base text loops under greedy decoding.

## Decision

- **Continue, do not restart.** Stage `pretrain2` (`configs/train_continue.yaml`) warm-starts from run 1's
  `best.pt` (`init_from`) and trains only on tokens after the first 500M (`fresh_data_after_tokens`). The
  learning rate is re-warmed to 3e-4, half of run 1's peak, then cosine-decays to 3e-5.
- **Keep the test set fixed.** The held-out windows are the same ones run 1 used (the same seeded split of
  the first 500M tokens), so run 1 and run 2 test losses are directly comparable and no test text is trained on.
- **Separate Hub repos.** Run 2 writes to `sarthllm-pretrain2-runs` and the new SFT run to `sarthllm-sft2-runs`,
  so step numbers never collide with, or resume, the finished first runs.
- **Re-run SFT from the new base** with unchanged hyperparameters, so any difference comes from the base.
- **Guard the Editor at inference.** `guard_edit` returns the input unchanged when the output never stops,
  loops, changes size wildly or rewrites most characters. The Editor decodes greedily with a budget sized to
  its input. The playground says when the guard fired.
- **Base mode gets a mild repetition penalty** (1.1 by default) to stop loops. The Editor gets none, because
  copying means repeating tokens.

## Consequences

- Test loss fell from 3.852 to 3.592 (perplexity 47 to 36). HellaSwag did not move beyond its noise
  (± 0.02 on 500 examples), so the gain is in language modelling, not in that benchmark.
- Run 2 is about 16 GPU-hours on a T4, split over two Kaggle sessions that resume from the Hub.
- The new SFT run reached its best validation loss at about step 1,050 of 12,500 and then overfit, so
  `best.pt` is the model and future runs can stop early.
- The guard makes the Editor safe, not better: a guarded response is just the input.
- Kaggle secrets are attached per notebook in the web editor. A kernel started with `kaggle kernels push`
  does not get them, so each run is started from the editor (Save & Run All).

## Alternatives considered

- **Restart from scratch with more tokens:** wastes the first run and the test-set comparison.
- **Train on all shards again, including the first 500M:** a second epoch over seen data gains less than new data.
- **A larger model or more data:** out of reach on the free T4 quota.
- **Rewrite the Editor task** (for example a diff or tagging formulation): kept as future work; the guard and a
  better base come first.
