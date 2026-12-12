# Instruction fine-tuning: SarthLLM Editor

Status: **trained, but the Editor does not work yet.** The full run completed on a free Kaggle T4
(12,500 steps, 100,000 examples, one epoch). Validation loss fell from 1.67 to 0.92 and was best at
step 750, then flat. On a 20-example evaluation the model is worse than simply copying the input
(section 11). The 2-step smoke-run numbers are not quality results and are kept out of the table.

Decisions behind this design: [ADR-0011](adr/0011-sft-text-cleanup-editor.md) (the task and data) and
[ADR-0012](adr/0012-sft-prompt-format-and-loss-mask.md) (prompt, loss mask, warm start). Terms are
defined in [`GLOSSARY.md`](../GLOSSARY.md).

## 1. Goal and scope

Turn the pretrained base model (`sarthllm-base`, 124M parameters, 495M tokens of FineWeb-Edu) into **one multi-task text-cleanup model**: it takes messy English text and returns the cleaned version.

- Why this task: it is narrow, the model only has to copy most of the input and fix a few things, wrong answers are cheap and checkable, and it is useful locally and privately (dictation output, OCR or PDF text, rough notes).
- Why it is a good fit for a 124M model: copy-heavy tasks are learnable at this size. Open-ended question answering is not.
- Out of scope: general chat, factual question answering, reasoning, code, non-English text, RLHF.

## 2. Tasks

| Task | Input (corrupted) | Target |
|---|---|---|
| `punctuation` | text lowercased and/or stripped of punctuation | original text |
| `typos` | character-level noise: swaps, deletions, insertions, keyboard-neighbour substitutions | original text |
| `spacing` | merged words, split words, double spaces, hard line breaks, hyphenated line ends | original text |
| `combined` | two or three of the above at random strengths | original text |
| `identity` (about 5% of the data) | already clean text | the same text, unchanged |

The `identity` examples teach the model **not to over-edit**.

## 3. Prompt format

Alpaca style, as in the book (Chapter 7). Every task has 5 to 10 paraphrased instructions, so the model is not tied to one exact wording.

```
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{corrupted text}

### Response:
{clean text}<|endoftext|>
```

- Loss is computed on the response tokens only. Prompt tokens are masked (`ignore_index = -100`).
- Every response ends with `<|endoftext|>`, which is how the model learns to stop.
- Each example must fit in 1,024 tokens. Inputs are kept to 160 tokens or fewer, and the CLI splits long documents into sentence-aligned chunks.

## 4. Data generation (no labeling, no licensing work)

All training pairs are generated from text the base model's pipeline already has.

1. **Source text:** decode windows from the FineWeb-Edu shards and cut them into chunks of 20 to 120 words at sentence boundaries. Drop chunks containing `<|endoftext|>`, unusual characters or exact duplicates.
2. **Corrupt:** apply seeded noise functions per task. Noise strength is sampled per example from a range in the config, so the model sees light and heavy corruption.
3. **Splits, and one leakage rule:**
   - Training chunks come from the pretraining **train** windows.
   - Test chunks come from the pretraining **test** windows (the split the base model never saw), so the evaluation text is not memorized.
   - A small validation set comes from train windows and is used only to pick checkpoints.
4. **Sizes (starting point):** 100,000 train examples, 500 validation examples, 2,000 test examples per task. Generate fresh data instead of repeating epochs.
5. **Mix:** roughly 20% each for `punctuation`, `typos` and `spacing`, 35% `combined`, 5% `identity`.
6. **Versioning:** every example stores its task, noise parameters and seed. The generated JSONL files are pushed to a private Hugging Face dataset repo, and the noise ranges live in one config file.

## 5. Training recipe

| Setting | Value |
|---|---|
| Start from | the final base weights (`best.pt` from run-001), a fresh optimizer |
| Method | full fine-tuning |
| Optimizer | AdamW, weight decay 0.1 (matrices only), betas (0.9, 0.95) |
| Learning rate | peak 5e-5, 5% warmup, cosine down to 10%. Try 2e-5 and 1e-4 as well |
| Batch | about 32 sequences per step, using dynamic padding |
| Length | 1 epoch over about 100k examples, roughly 3,100 steps |
| Precision | fp16 with gradient scaler (T4) |
| Checkpoints | reuse the pretraining checkpoint and Hub sync code |
| Compute | about 1 to 1.5 hours on one T4 |

The SFT loop reuses the pretraining optimizer and warmup/cosine schedule. It differs in the dataset, the response-only loss mask, the warm start and a simple best-validation checkpoint. Full-run Hub sync and resume can reuse the pretraining helpers when the scaled run is launched.

## 5a. Running it on Kaggle

The scaled run needs one free T4 for roughly 1 to 1.5 hours and follows the same pattern as
pretraining ([ADR-0013](adr/0013-thin-notebook-pinned-tag.md)):

1. Put `HF_TOKEN` in Kaggle Secrets (never in a notebook cell). Credentials are documented in
   [`SECURITY.md`](../SECURITY.md).
2. The notebook clones the repository at a pinned tag and installs it.
3. It pulls the pretrained weights (`best.pt`) from the runs repo. Source windows for data generation
   come from the tokenized shards, pulled from the private dataset repo.
4. It builds the data and trains:
   ```bash
   python -m sarthllm.sft.build_data --config configs/sft.yaml
   python -m sarthllm.sft.train --config configs/sft.yaml
   ```
5. It evaluates and saves the results JSON and the best SFT checkpoint to the Hub.

The step-by-step procedure, including how to launch from your machine with the Kaggle API
(`KAGGLE_USERNAME`, `KAGGLE_KEY`), is in the Kaggle runbook, [`runbooks/kaggle.md`](runbooks/kaggle.md)
(maintained alongside the Kaggle scripts; index in [`runbooks/README.md`](runbooks/README.md)).

## 6. Evaluation

Decoding is greedy (temperature 0), stopping at `<|endoftext|>`, with a maximum length of 1.3 x input length + 20 tokens.

| Metric | Meaning |
|---|---|
| Exact match | output equals the target exactly (higher is better) |
| Character error rate (CER) | edit distance divided by target length (lower is better) |
| Over-edit rate | on `identity` examples, the share where the output differs from the input (lower is better) |
| Number preservation | digits in the output equal the digits in the input (higher is better) |
| Failure rate | no `<|endoftext|>` in time, repetition loops, or length ratio outside 0.9 to 1.1 |

Baselines, so the numbers mean something: **copy the input** (CER of doing nothing) and a **simple rule-based fixer** per task (for example regex whitespace cleanup).

**Real-world check:** 20 hand-collected messy texts (real dictation or OCR output) judged by hand, because synthetic noise is never exactly real noise.

Report standard errors. With 2,000 test examples per task, differences under about 2 points are noise.

## 7. Ablations

1. **Pretrained vs random init:** the same SFT from random weights shows what 14.5 hours of pretraining bought.
2. **With vs without `identity` examples:** shows the effect on over-editing.
3. **Single-task vs multi-task:** does mixing tasks help or hurt each one?
4. **Data size:** 10k, 30k and 100k examples, as a learning curve.

Priority: 1 and 2 first (cheap and informative).

## 8. Planned files

```
configs/sft.yaml            tasks, noise ranges, mix, sizes, training settings (single source of truth)
src/sarthllm/sft/
  noise.py                  pure, seeded corruption functions            (done)
  build_data.py             shards -> train / val / test JSONL           (done)
  format.py                 prompt template, tokenization, loss mask     (done)
  dataset.py                SftDataset and collate function             (done)
  train.py                  SFT loop (warm start, optim/schedule, best)  (done)
  metrics.py                exact match, CER, over-edit, preservation    (done)
scripts/evaluate_sft.py     runs all metrics and baselines, writes JSON (done)
```

## 9. Release checklist

- [ ] Scaled run completed on Kaggle (section 5a)
- [ ] Evaluation results JSON and a few before/after examples saved
- [ ] `sarthllm-instruct` weights pushed to the Hugging Face Hub with a model card (tasks, prompt format, metrics, limits)
- [ ] SFT dataset pushed to a private dataset repo, then made public if the base data license allows it
- [ ] Git tag for the code version (for example `sft-001`)
- [ ] CLI command `sarthllm clean` (chunks long input, never edits files in place)
- [ ] This document updated with the final numbers

## 10. Known risks and limits

- The model may rewrite names, numbers or technical terms. The number-preservation metric watches this, and the CLI shows a diff.
- Long inputs can drift or loop. The CLI chunks the input and stops on repetition.
- English only. The GPT-2 tokenizer and the training data do not cover other scripts.
- Synthetic noise differs from real noise. Always check real examples.

## 11. Results

### Full run (Kaggle T4)

| | Value |
|---|---|
| Steps / examples | 12,500 / 100,000 (batch 8, one epoch) |
| Validation loss | 1.67 (step 50), best 0.919 (step 750), 0.938 (end) |
| Train loss | about 2.6 at the start, about 0.84 at the end |

The loss flattened after about 750 steps, so most of the 100,000 examples added little. A much
smaller run (about 20,000 examples) would likely reach the same loss.

### Evaluation (n = 20: 4 per task, CPU, greedy)

| | SFT model | Copy input | Rule baseline |
|---|---|---|---|
| CER (lower is better) | 0.40 | 0.04 | 0.03 |
| Exact match | 5% | 20% | 20% |
| Failure rate | 35% | 0% | 0% |
| Over-edit rate | 75% | 0% | 0% |

By task, CER: punctuation 0.25, typos 0.23, spacing 0.46, combined 1.06, identity 0.01.

**A bug was found while diagnosing this.** The first evaluation (n = 10) reported a 100% failure rate.
The decoder's token budget was about 30% of the prompt plus 40, which is *below* the input length, so
any longer output was cut off before the end-of-text token and counted as a failure. The budget now
allows a full copy of the input plus headroom (`decode_budget`, with a regression test). Re-running
dropped the failure rate from 100% to 35%, and a sample output that was previously cut off now ends
cleanly. The first run is kept as `artifacts/eval/sft_eval_n10_capped.json`.

**What is still wrong is the model.** Outputs fix some punctuation but miss others, and sometimes
invent words ("heultaneously"). The 124M base model, trained on about 0.5B tokens, is weak at copying
long text exactly, and the loss flattened after step 750. Likely next steps: more or better base
pretraining, a shorter-text task, or a smaller fine-tune with a larger eval on a GPU.

### Run 2: fine-tuned from the continued-pretraining base (2026-12-12)

Same data, same hyperparameters, a different starting point: the run-2 base (test loss 3.59) from
[ADR-0020](adr/0020-continued-pretraining-and-editor-guard.md). The run is in its own Hub repo
(`sarthllm-sft2-runs`).

| | Run 1 (run-1 base) | Run 2 (run-2 base) |
|---|---|---|
| Validation loss at step 50 | 1.67 | 1.32 |
| Best validation loss (step) | 0.919 (750) | **0.713 (1,050)** |
| Validation loss at the end (step 12,500) | 0.938 | 0.802 |

The better base starts lower and reaches a clearly lower best loss, but validation loss then **rises**
(0.71 to 0.80), so the run overfits after about 1,000 steps and `best.pt` (not the last step) is the model.
A rerun can stop near step 1,500.

Evaluation on 200 test examples (40 per task, greedy, KV-cache decoder, same examples for every row):

| | Run-1 Editor | Run-2 Editor | Run-2 with safety check | Copy input | Rule baseline |
|---|---|---|---|---|---|
| CER (lower is better) | 0.431 | 0.385 | 0.089 | 0.033 | 0.030 |
| Exact match | 1.0% | 5.5% | 7.5% | 20% | 20% |
| Number preservation | 76% | 77.5% | 87.5% | 100% | 100% |
| Failure rate | 41.5% | 38.5% | n/a | 0.5% | 0.5% |
| Over-edit rate | 95% | 72.5% | 62.5% | 0% | 0% |

By task, run-2 CER: punctuation 0.23, typos 0.48, spacing 0.43, combined 0.64, identity 0.15.

**Reading it honestly.** The better base improved every metric a little, but the Editor is still far from
copying the input (CER 0.385 against 0.033), and it fails on about 38% of examples. The safety check (`guard_edit`)
returns the input unchanged when the draft never stops, loops, changes size wildly or rewrites most characters. It
stepped in for 25% of the examples and cut the CER to 0.089, which is a guarantee against the worst failures, not
a better Editor. The evaluation is on synthetic corruption only. Next options: more pretraining tokens (the base
is still under 8 tokens per parameter), a smaller task such as spacing only, or a formulation that predicts edits
instead of rewriting the whole text.

Files: `artifacts/eval/sft_eval_run1_n200.json`, `sft_eval_run2_n200.json`, and the earlier 20-example result
`sft_eval_real.json`. Reproduce with
`uv run python scripts/evaluate_sft.py --cached --limit 40 --weights <best.pt> --output <file>`.

### Smoke run (kept for history)

The pipeline was smoke-tested on 120 train / 20 val / 40 test examples for 2 optimizer steps. It
proved the data builder, prompt formatting, response-only mask, warm start, checkpointing, greedy
generation and metric computation all work. An undertrained 2-step model predictably fails the
quality metrics, so those numbers are not recorded as results.

| Task | Baseline CER (copy input) | Rule-based CER | SarthLLM-Editor CER | Exact match |
|---|---|---|---|---|
| punctuation | TBD | TBD | TBD | TBD |
| typos | TBD | TBD | TBD | TBD |
| spacing | TBD | TBD | TBD | TBD |
| combined | TBD | TBD | TBD | TBD |

Over-edit rate: TBD. Number preservation: TBD. Failure rate: TBD.

To produce the real table:

```bash
uv run python -m sarthllm.sft.build_data --config configs/sft.yaml   # full 100k examples
uv run python -m sarthllm.sft.train --config configs/sft.yaml        # GPU
uv run python scripts/evaluate_sft.py --limit 0                      # all test examples
```

The metrics code already reports the copy-input and rule-based baselines next to the model, so the
results file is directly comparable to the table above.