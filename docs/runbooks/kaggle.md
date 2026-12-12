# Runbook: training on Kaggle

GPU work (pretraining, SFT, evaluation) runs on Kaggle's free GPU. `scripts/kaggle_run.py` pushes
four kernels (`sarthllm-pretrain`, `sarthllm-pretrain2`, `sarthllm-sft`, `sarthllm-eval`) built from the template
`kaggle/kernel.py`. Each kernel clones `https://github.com/Sarthak-builds/sarthLLM`, installs it,
pulls data/checkpoints from the Hugging Face Hub, trains, and pushes results back.

Existing reference notebook: <https://www.kaggle.com/code/sarthakshiroty21/sarthllm-v1>.

## One-time setup

1. **Kaggle API token.** kaggle.com -> Settings -> API -> *Create New Token*. This downloads
   `kaggle.json` containing your username and key. Put the values in `.env` (gitignored):
   ```
   KAGGLE_USERNAME=...
   KAGGLE_KEY=...
   ```
   Never commit them. The script reads them from the environment first, then `.env`.
2. **Install the CLI** (an optional extra, intentionally not in `pyproject.toml`):
   `uv pip install kaggle` (or `pip install kaggle`).
3. **HF_TOKEN as a Kaggle Secret.** Create a Hugging Face token with write access, then in the
   kernel editor: Add-ons -> Secrets -> add `HF_TOKEN` and attach it to the kernel. The kernel reads
   it via `UserSecretsClient`; it is never embedded in code. (Secrets attach per notebook: after the
   first push, open each kernel once in the web UI and toggle `HF_TOKEN` on.)
4. **GPU.** Kernel metadata requests a GPU (`enable_gpu: true`). In the web UI under Settings ->
   Accelerator, choose **GPU T4 x2** or **P100**; T4 is the default free option. Phone-verify your
   Kaggle account if the GPU option is greyed out. Internet must be on (it is in the metadata).

## Everyday use

```
python scripts/kaggle_run.py --dry-run push sft   # show what would run
python scripts/kaggle_run.py push pretrain        # render + `kaggle kernels push`
python scripts/kaggle_run.py status               # status of all three kernels
python scripts/kaggle_run.py pull sft             # download outputs into artifacts/
```

`pull` copies kernel outputs to the paths the repo expects:

| Stage | Files |
|-------|-------|
| pretrain | `artifacts/runs/pretrain/metrics.jsonl`, `best.pt` |
| pretrain2 | `artifacts/runs/pretrain2/metrics.jsonl`, `best.pt` (continued pretraining, see [continued-pretraining.md](continued-pretraining.md)) |
| sft | `artifacts/runs/sft/metrics.jsonl`, `best.pt`, `artifacts/sft/*.jsonl` |
| eval | `artifacts/eval/*.json` |

Order: `pretrain` -> `pretrain2` -> `sft` -> `eval`. The eval kernel attaches the SFT kernel's output
(`kernel_sources`) so it can score the SFT weights; run it after the SFT kernel completes.

## Limits

- A session lasts about **9 hours**; the weekly GPU quota is about **30 hours** (check the Kaggle
  profile). `configs/train.yaml` sets `max_runtime_minutes: 500` so pretraining stops cleanly before
  the limit.
- Outputs from `/kaggle/working` are kept only when the session finishes (or is saved). The kernel
  copies only `best.pt`, metrics and eval JSONs there; periodic checkpoints go to the Hub.

## Resume after a session dies

Pretraining syncs checkpoints to the private Hub repo `hf_runs_repo` (`Sarthakhq/sarthllm-runs`)
every `upload_every_minutes` through `sarthllm.train.hub_sync`. On start, `pull_latest` downloads the
newest `ckpt_*.pt` and training resumes from it. So after a crash, quota stop or timeout:

1. `python scripts/kaggle_run.py push pretrain` again. No other change is needed.
2. If it fails at start with a Hub error, the token is bad or read-only; fix the Kaggle Secret.

At most `upload_every_minutes` of progress is lost.

## After training: update the website data

```
python scripts/kaggle_run.py pull pretrain
python scripts/kaggle_run.py pull sft
python scripts/kaggle_run.py pull eval
uv run python scripts/build_site_data.py
```

`build_site_data.py` reads `artifacts/runs/pretrain/metrics.jsonl` and `artifacts/eval/*.json` into
the JSON the frontend consumes.

## Troubleshooting

- `missing KAGGLE_USERNAME / KAGGLE_KEY`: set them in `.env` or the shell.
- `kaggle` not found: install the CLI (setup step 2).
- `pull` warns that no outputs were found: the kernel has not finished (check `status`) or failed;
  open its log on kaggle.com.
- `HF_TOKEN missing` in the kernel log: the secret is not attached to that kernel.
- `HF_TOKEN missing ... (BackendError)` or `(ConnectionError)`: the same cause. Secrets are attached
  per notebook in the web editor (Add-ons -> Secrets, toggle on); a `kaggle kernels push` never
  attaches them. Attach it, then use Save Version and Save & Run All in the editor. Pushing again
  resets the attachment.
- `401 Unauthorized ... Invalid username or password` from the Hub: the secret is attached but holds the
  wrong value (an old or revoked token, or a stray space). Re-add `HF_TOKEN` under Add-ons -> Secrets.
  The token needs write access: the run creates its own private repos.
- A kernel that stops on a missing token can still show as "complete" on its page. Check the log,
  or `kaggle kernels status`, which reports `ERROR`.
- `kaggle kernels output` needs the log to be fetched first; large `best.pt` downloads can take a
  few minutes, so run it in the background.

## Lessons from the SFT runs

- Second SFT run (from the continued base): best validation loss 0.713 at step 1,050, then it overfit
  (0.80 by step 12,500). Stop near 1,500 steps; the rest of the 12 GPU-hours bought nothing.

- Validation loss stopped improving after about 750 steps. `sizes.train: 100000` was far more than
  needed; 20,000 gives the same loss and finishes much faster.
- `train.max_minutes` must stay below the roughly 9-hour session limit (use about 500).
- Evaluate on a GPU. `scripts/evaluate_sft.py` decodes without a KV cache, so a CPU run of even a few
  dozen examples takes tens of minutes.
