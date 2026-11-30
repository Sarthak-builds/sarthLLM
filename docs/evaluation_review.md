# Evaluation review: run-001

A review of the trained base checkpoint (`best.pt`, step 1,888) against standard language-modelling
definitions, plus what the numbers do and do not justify.

## 1. Methodology

- **Held-out loss.** Rebuild the exact train/test window split from `configs/train.yaml` with the
  training seed (2104), the 1% ratio and the 500M-token budget. The model never trained on these
  windows, and non-overlapping windows mean no token is shared.
- **Perplexity.** `exp(cross_entropy)`. The random baseline is `ln(50,257) = 10.8249`; a uniform
  model has perplexity 50,257.
- **HellaSwag.** Official validation split from `Rowan/hellaswag` (not a re-hosted copy). The model
  scores each of four endings by log-probability and by per-token average (`acc_norm`), and picks
  the highest. Random guessing is 25%. Standard error is `sqrt(p(1-p)/n)`.
- **Qualitative samples.** Greedy (temperature 0) and sampled (temperature 0.8, top-k 50) generations
  from five prompts.

The evaluation used a CPU-sized subset: **200 test windows** and **500 HellaSwag examples**. That is
enough to state the result with an explicit error bar but not enough to substitute for the full
benchmark. The full run is 4,882 test windows and 10,042 HellaSwag examples:

```bash
uv run python scripts/evaluate.py --weights artifacts/runs/pretrain/best.pt \
  --test-windows 0 --hellaswag-limit 0
```

## 2. Results

| Metric | In-run evaluation | Standalone evaluation | Reference |
|---|---|---|---|
| Train loss (final step) | 3.901 | — | — |
| Test loss | 3.852 (20 batches) | **3.891** (200 windows) | random = 10.825 |
| Perplexity | 47.1 | **49.0** | random = 50,257 |
| HellaSwag `acc` | — | **31.0%** | random = 25% |
| HellaSwag `acc_norm` | — | **31.2% ± 2.1%** | random = 25% |
| HellaSwag 95% CI (`acc_norm`) | — | **27.1% – 35.3%** | — |

HellaSwag is **2.99 standard errors above chance** (one-sided p ≈ 0.0014), so the above-chance result
is not a sampling accident at this subset size. It is still a modest score: the model has learned
common-sense continuation signals, not robust reasoning.

The in-run and standalone test losses differ by 0.039. That is consistent with sampling noise and
also checks that the evaluation script reconstructs the same held-out split used during training.

## 3. Loss curve

| Step | Test loss |
|---|---|
| 250 | 5.812 |
| 500 | 4.972 |
| 750 | 4.422 |
| 1,000 | 4.156 |
| 1,250 | 4.007 |
| 1,500 | 3.923 |
| 1,750 | 3.871 |
| 1,888 | **3.852** |

The curve is smooth, with no loss spikes. Test loss improves at every evaluation point and is still
improving at the end; the run stopped because of the token/compute budget, not divergence. Train and
test losses stay within ~0.05, so there is no evidence of overfitting after one pass over the data.

## 4. Qualitative review

- **Greedy decoding loops.** “The capital of France is the capital of France. …” This is a known
  failure mode of small models with deterministic decoding, not a sign that the model is broken.
- **Sampling is much more readable.** Output is grammatical, uses topic vocabulary, and has a
  plausible paragraph shape. It is also frequently wrong: one sample names the US Senate as the
  seat of France.
- **The model learned style, not facts.** At 124M parameters and ~0.5B training tokens, this is the
  expected outcome. It is a good result for the objective and a poor tool for factual question
  answering.

## 5. What the evaluation justifies

- The data pipeline, model, optimizer, mixed-precision training, and resume path produce a working
  language model.
- The model is better than chance on a standard common-sense benchmark.
- The model is far from compute-optimal: ~4 tokens per parameter versus the ~20 suggested by scaling
  work. More unique tokens would likely help more than another epoch.
- The model is unsuitable for factual use. The SFT task (text cleanup) is chosen specifically
  because it is narrow, copy-heavy, and checkable.

## 6. SFT pipeline review

The cleanup pipeline is implemented end to end:

- seeded corruption for punctuation, typos, spacing, combined noise, and identity examples;
- Alpaca-style prompts with paraphrase variety and `<|endoftext|>` stops;
- response-only loss masking (`-100` on prompt tokens);
- warm start from the base checkpoint;
- exact match, character error rate, over-edit rate, number preservation, failure rate, and
  copy/rule baselines;
- greedy decoding with EOS stopping.

It was smoke-tested on 120 train / 20 val / 40 test examples for two steps. That proves the code path,
not the model quality. A two-step model fails the metrics by design, so those numbers are not
presented as results. The full run needs GPU time; `docs/instruction_tuning.md` lists the recipe.

## 7. Recommended next evaluation

1. Run the full held-out split and full HellaSwag on a GPU and replace the subset values.
2. Add per-task SFT metrics after the 100k-example run, with copy and rule baselines side by side.
3. Add a small human-reviewed set of real dictation/OCR text; synthetic noise is not real noise.
4. Record a `run-001` git tag and publish the model card with the loss curve and this review.
