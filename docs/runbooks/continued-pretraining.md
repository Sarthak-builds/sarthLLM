# Continued pretraining (stage `pretrain2`)

Why: the first run saw 495M tokens (4 per parameter) and stopped with the loss still falling
(test loss 3.85, HellaSwag 0.31 +- 0.02). Reproductions of this model size use 7-10B tokens. The other
five shards were already built and never trained on.

## What it does
- Starts from `Sarthakhq/sarthllm-runs` `best.pt` (`init_from` in `configs/train_continue.yaml`).
- Trains only on tokens after the first 500M (`fresh_data_after_tokens`), about 1,900 steps.
- Re-warms the learning rate to 3e-4 (run 1 peaked at 6e-4) and cosine-decays to 3e-5.
- Scores on the same held-out windows as run 1, so the test losses are comparable.
- Writes to `artifacts/runs/pretrain2` and the private Hub repo `Sarthakhq/sarthllm-pretrain2-runs`.

## Run it
```bash
uv run python scripts/kaggle_run.py push pretrain2     # needs a Kaggle token and the HF_TOKEN secret
uv run python scripts/kaggle_run.py status pretrain2
uv run python scripts/kaggle_run.py pull pretrain2     # metrics.jsonl and best.pt into artifacts/
```
About 15 hours on one T4, so push it twice: the second session resumes from the Hub checkpoint.
Local smoke test: `uv run python -m sarthllm.train.pretrain --config configs/train_continue.yaml --set max_steps=2`.

## Result (completed 2026-12-11)
| | Run 1 | Run 2 |
|---|---|---|
| Steps | 1,888 | 1,907 |
| Tokens (this run / total) | 495M | 500M / 995M |
| Test loss, full split in-run | 3.852 | **3.592** |
| Test loss, 200 windows | 3.891 | **3.628** |
| Perplexity, 200 windows | 48.9 | **37.6** |
| HellaSwag acc / acc_norm (500) | 0.310 / 0.312 | 0.320 / 0.306 |

Two sessions on a T4: the first stopped at its time limit after step 994, the second resumed from the Hub
and finished (about 16 GPU-hours). Loss was still falling at the end. HellaSwag is inside its noise
(standard error 0.02), so the gain is in loss and perplexity, not that benchmark.

Start each session from the Kaggle editor (Save & Run All) with the `HF_TOKEN` secret toggled on: a kernel
started with `kaggle kernels push` does not get the secret.

## Afterwards
1. Evaluate: `uv run python scripts/evaluate.py` (point it at the new `best.pt`).
2. Redo SFT from the new base (`base_weights` in `configs/sft.yaml`) and score it on at least 500 examples.
3. Add the run to `build_site_data.py` once the numbers are in.

## Not done yet
Multi-GPU (DDP on two T4s, about 2x speed) and `torch.compile` are untested here, since there is no GPU
in this environment. The Editor guard and the base-mode repetition penalty (1.1) in the server are in
([ADR-0020](../adr/0020-continued-pretraining-and-editor-guard.md)). More tokens would help further:
2.5B is compute-optimal for this size.
