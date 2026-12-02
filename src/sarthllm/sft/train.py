# Instruction fine-tuning loop: warm start from the base model, response-only loss, gradient
# accumulation, resumable checkpoints (local + Hugging Face Hub), runtime limit, SIGTERM-safe save.
import argparse
import json
import math
import os
import signal
import threading
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from sarthllm.model.config import cfg as base_model_cfg
from sarthllm.model.llm import SarthLLM
from sarthllm.sft.dataset import SftDataset, collate_batch
from sarthllm.train.checkpoint import load_latest_checkpoint, save_checkpoint
from sarthllm.train.hub_sync import pull_latest, push_run
from sarthllm.train.optim import build_optimizer, get_lr, set_lr

# settings that define the schedule and data order: they must not change between a run and its resume
LOCKED_KEYS = [
    "epochs",
    "batch_size",
    "grad_accum_steps",
    "lr",
    "min_lr",
    "warmup_ratio",
    "weight_decay",
    "max_steps",
    "seed",
]


def load_sft_config(path, overrides):
    config = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        if key not in config["train"]:
            raise SystemExit(f"unknown training setting '{key}'")
        value = yaml.safe_load(value)
        default = config["train"][key]
        if isinstance(value, str) and isinstance(default, (int, float)):
            value = float(value)
            if isinstance(default, int):
                value = int(value)
        config["train"][key] = value
    return config


def resolve_model_cfg(config):
    """GPT-2 small config, optionally overridden by a top-level `model:` block (tiny test models)."""
    return {**base_model_cfg, **(config.get("model") or {})}


def compute_loss(model, input_ids, labels, device):
    logits = model(input_ids.to(device))
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten().to(device), ignore_index=-100)


def amp_context(device, enabled):
    return torch.autocast(device_type=device, dtype=torch.float16, enabled=enabled)


@torch.no_grad()
def evaluate_loss(model, batches, device, use_amp=False):
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    for input_ids, labels in batches:
        with amp_context(device, use_amp):
            total += compute_loss(model, input_ids, labels, device).item()
        count += 1
    model.train(was_training)
    return total / count if count else float("nan")


def load_base_model(tc, model_cfg, device):
    model = SarthLLM(model_cfg)
    weights = tc["base_weights"]
    if weights and Path(weights).exists():
        checkpoint = torch.load(weights, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        print(f"warm start from {weights} (step {checkpoint.get('step')})")
    elif tc.get("base_repo"):
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(tc["base_repo"], "best.pt", repo_type="model")
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        print(f"warm start from {tc['base_repo']} (step {checkpoint.get('step')})")
    else:
        print("WARNING: no base weights found, training from random initialization")
    return model.to(device)


def warmup_steps_for(total_steps, warmup_ratio):
    """At least one step, at most half the run: a 3-step smoke run must still reach its peak lr."""
    return max(1, min(int(total_steps * warmup_ratio), max(1, total_steps // 2)))


def batch_indices(num_examples, batch_size, epoch, seed):
    """Shuffled full batches of one epoch; a fixed function of (epoch, seed) so resume can skip ahead."""
    order = torch.randperm(num_examples, generator=torch.Generator().manual_seed(seed + epoch))
    order = order.tolist()
    return [order[i : i + batch_size] for i in range(0, num_examples - batch_size + 1, batch_size)]


def micro_batches(dataset, batch_size, epochs, seed, start_micro=0):
    """Yields collated micro-batches over all epochs, skipping the first `start_micro` of them."""
    per_epoch = len(dataset) // batch_size
    first_epoch = start_micro // per_epoch
    for epoch in range(first_epoch, epochs):
        skip = start_micro - epoch * per_epoch if epoch == first_epoch else 0
        for indices in batch_indices(len(dataset), batch_size, epoch, seed)[skip:]:
            yield collate_batch([dataset[i] for i in indices])


def raise_keyboard_interrupt(signum, frame):
    # a SIGTERM (session being stopped) takes the same save-and-exit path as Ctrl+C
    raise KeyboardInterrupt


def check_resume_compatible(checkpoint, tc, model_cfg):
    if checkpoint["model_cfg"] != model_cfg:
        raise SystemExit("checkpoint was trained with a different model config")
    for key in LOCKED_KEYS:
        if checkpoint["sft_cfg"].get(key) != tc.get(key):
            raise SystemExit(
                f"cannot resume: '{key}' changed ({checkpoint['sft_cfg'].get(key)} -> {tc.get(key)}). "
                "Revert it, or use a new out_dir to start a fresh run."
            )


def append_jsonl(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def trim_metrics(path, last_step):
    """Drops records past the resumed step: those steps are about to be trained and logged again."""
    if not path.exists():
        return
    kept = [
        line
        for line in path.read_text().splitlines()
        if line.strip() and json.loads(line)["step"] <= last_step
    ]
    path.write_text("".join(line + "\n" for line in kept))


def finite_or_none(value):
    return value if math.isfinite(value) else None  # strict JSON has no Infinity/NaN


def save_best(model, out_dir, step, val_loss, model_cfg, tc):
    path = Path(out_dir) / "best.pt"
    tmp = Path(str(path) + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "step": step,
            "val_loss": val_loss,
            "model_cfg": model_cfg,
            "sft_cfg": tc,
        },
        tmp,
    )
    os.replace(tmp, path)
    return path


def main(config_path, overrides):
    previous = None
    in_main_thread = threading.current_thread() is threading.main_thread()
    if in_main_thread:
        previous = signal.signal(signal.SIGTERM, raise_keyboard_interrupt)
    try:
        run(config_path, overrides)
    finally:
        if in_main_thread:
            signal.signal(signal.SIGTERM, previous)


def run(config_path, overrides):
    config = load_sft_config(config_path, overrides)
    tc = config["train"]
    model_cfg = resolve_model_cfg(config)
    deadline = time.monotonic() + tc["max_minutes"] * 60 if tc.get("max_minutes") else None
    torch.manual_seed(tc["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    data_dir = Path(config.get("output_dir", "artifacts/sft"))
    out_dir = Path(tc["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    # the Hub token only ever comes from the environment (HF_TOKEN); without it, sync is skipped
    hub_repo = tc.get("hf_runs_repo")
    if hub_repo and not (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")):
        print("HF_TOKEN not set: Hub sync disabled for this run")
        hub_repo = None
    if hub_repo:
        pull_latest(out_dir, hub_repo)

    context = model_cfg["context_length"]
    train_ds = SftDataset(data_dir / "train.jsonl", max_length=context)
    val_ds = SftDataset(data_dir / "val.jsonl", max_length=context)
    if not len(train_ds):
        raise SystemExit("the SFT training split is empty; run build_data first")
    batch_size, accum = tc["batch_size"], tc.get("grad_accum_steps", 1)
    per_epoch = len(train_ds) // batch_size
    if per_epoch < accum:
        raise SystemExit("not enough training examples for one optimizer step")

    total_steps = max(1, per_epoch * tc["epochs"] // accum)
    if tc.get("max_steps"):
        total_steps = min(total_steps, tc["max_steps"])
    warmup_steps = warmup_steps_for(total_steps, tc["warmup_ratio"])
    val_batches = [
        collate_batch(val_ds.rows_slice(i, i + batch_size))
        for i in range(0, len(val_ds), batch_size)
    ]

    start_step, best_val = 0, float("inf")
    checkpoint = load_latest_checkpoint(out_dir, device)
    if checkpoint is not None:
        check_resume_compatible(checkpoint, tc, model_cfg)
        model = SarthLLM(model_cfg).to(device)
        model.load_state_dict(checkpoint["model"])
    else:
        model = load_base_model(tc, model_cfg, device)
    optimizer = build_optimizer(
        model, tc["lr"], tc["weight_decay"], (tc["beta1"], tc["beta2"]), fused=use_amp
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_step, best_val = checkpoint["step"], checkpoint["best_val_loss"]
        del checkpoint
        if not (out_dir / "best.pt").exists():
            # fresh disk (e.g. a new Kaggle session): the old best weights are gone, so a restored
            # best_val would mislabel whatever best.pt gets written next
            best_val = float("inf")
        trim_metrics(metrics_path, start_step)
        print(f"resumed from step {start_step}")
    if start_step >= total_steps:
        print("training already finished")
        return
    print(
        f"device {device} | train {len(train_ds)} | val {len(val_ds)} | accumulation {accum} | "
        f"steps {start_step} -> {total_steps}"
    )

    train_iter = micro_batches(train_ds, batch_size, tc["epochs"], tc["seed"], start_step * accum)

    def checkpoint_state(completed_steps):
        return {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "step": completed_steps,
            "best_val_loss": best_val,
            "model_cfg": model_cfg,
            "sft_cfg": tc,
        }

    completed = start_step
    last_save, last_upload = time.monotonic(), time.monotonic()
    model.train()
    try:
        for step in range(start_step, total_steps):
            lr = get_lr(step, tc["lr"], tc["min_lr"], warmup_steps, total_steps)
            set_lr(optimizer, lr)
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(accum):
                input_ids, labels = next(train_iter)
                with amp_context(device, use_amp):
                    loss = compute_loss(model, input_ids, labels, device)
                scaler.scale(loss / accum).backward()
                step_loss += loss.item() / accum
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"]))
            scaler.step(optimizer)
            scaler.update()
            completed = (
                step + 1
            )  # weights just changed: count the step before anything can interrupt

            if not math.isfinite(step_loss):
                raise SystemExit(f"loss is {step_loss} at step {completed}: stopping")
            is_eval = completed % tc["eval_every"] == 0 or completed == total_steps
            is_log = completed % tc["log_every"] == 0 or is_eval
            record = {
                "step": completed,
                "train_loss": step_loss,
                "lr": lr,
                "grad_norm": finite_or_none(grad_norm),
            }
            if is_eval and len(val_ds):
                record["val_loss"] = evaluate_loss(model, val_batches, device, use_amp)
                if record["val_loss"] < best_val:
                    best_val = record["val_loss"]
                    save_best(model, out_dir, completed, best_val, model_cfg, tc)
                    print(f"  >> saved {out_dir / 'best.pt'}")
            if is_log:
                append_jsonl(metrics_path, record)
                print(
                    f"step {completed}/{total_steps} | loss {step_loss:.4f} | lr {lr:.2e} | "
                    f"grad {grad_norm:.2f}"
                )
            if "val_loss" in record:
                print(f"  >> val loss {record['val_loss']:.4f}")

            time_is_up = deadline is not None and time.monotonic() > deadline
            every_steps = tc.get("checkpoint_every_steps")
            save_due = (time.monotonic() - last_save) / 60 > tc.get(
                "checkpoint_every_minutes", 10
            ) or bool(every_steps and completed % every_steps == 0)
            if save_due or completed == total_steps or time_is_up:
                save_checkpoint(checkpoint_state(completed), out_dir, completed)
                last_save = time.monotonic()
                upload_due = (time.monotonic() - last_upload) / 60 > tc.get(
                    "upload_every_minutes", 20
                )
                if hub_repo and upload_due:
                    push_run(out_dir, hub_repo)  # never raises
                    last_upload = time.monotonic()
            if time_is_up:
                print(
                    f"time limit reached after step {completed}: stopping so the next session can resume"
                )
                break
    except KeyboardInterrupt:
        print(f"interrupted: saving checkpoint at step {completed}")
        save_checkpoint(checkpoint_state(completed), out_dir, completed)

    if not (out_dir / "best.pt").exists():
        save_best(model, out_dir, completed, best_val, model_cfg, tc)
    if hub_repo:
        push_run(out_dir, hub_repo, include_best=True)
    print(f"done: {completed} steps, best val loss {best_val:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sft.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    main(args.config, args.set)
