# Instruction fine-tuning loop: warm start from the base model, response-only loss, resumable best checkpoint.
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from sarthllm.model.config import cfg
from sarthllm.model.llm import SarthLLM
from sarthllm.sft.dataset import SftDataset, collate_batch
from sarthllm.train.optim import build_optimizer, get_lr, set_lr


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


def compute_loss(model, input_ids, labels, device):
    logits = model(input_ids.to(device))
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten().to(device), ignore_index=-100)


@torch.no_grad()
def evaluate_loss(model, loader, device):
    was_training = model.training
    model.eval()
    total, batches = 0.0, 0
    for input_ids, labels in loader:
        total += compute_loss(model, input_ids, labels, device).item()
        batches += 1
    model.train(was_training)
    return total / batches if batches else float("nan")


def load_base_model(tc, device):
    model = SarthLLM(cfg)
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


def collate(batch):
    return collate_batch(batch)


def main(config_path, overrides):
    config = load_sft_config(config_path, overrides)
    tc = config["train"]
    torch.manual_seed(tc["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    data_dir = Path(config.get("output_dir", "artifacts/sft"))
    out_dir = Path(tc["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = SftDataset(data_dir / "train.jsonl")
    val_ds = SftDataset(data_dir / "val.jsonl")
    if not len(train_ds):
        raise SystemExit("the SFT training split is empty; run build_data first")
    pin = device == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=tc["batch_size"], shuffle=True, drop_last=True,
        collate_fn=collate, pin_memory=pin,
        generator=torch.Generator().manual_seed(tc["seed"]),
    )
    val_loader = DataLoader(
        val_ds, batch_size=tc["batch_size"], shuffle=False, collate_fn=collate, pin_memory=pin
    )

    total_steps = max(1, len(train_loader) * tc["epochs"])
    if tc.get("max_steps"):
        total_steps = min(total_steps, tc["max_steps"])
    warmup_steps = max(1, int(total_steps * tc["warmup_ratio"]))

    model = load_base_model(tc, device)
    optimizer = build_optimizer(
        model, tc["lr"], tc["weight_decay"], (tc["beta1"], tc["beta2"]), fused=use_amp
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"device {device} | train {len(train_ds)} | val {len(val_ds)} | steps {total_steps}")

    best_val, completed, step = float("inf"), 0, 0
    model.train()
    while completed < total_steps:
        for input_ids, labels in train_loader:
            if completed >= total_steps:
                break
            lr = get_lr(step, tc["lr"], tc["min_lr"], warmup_steps, total_steps)
            set_lr(optimizer, lr)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                loss = compute_loss(model, input_ids, labels, device)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            completed += 1
            step += 1

            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise SystemExit(f"loss is {loss_value} at step {completed}: stopping")
            if completed % tc["log_every"] == 0 or completed == total_steps:
                print(f"step {completed}/{total_steps} | loss {loss_value:.4f} | "
                      f"lr {lr:.2e} | grad {float(grad_norm):.2f}")

            is_eval = completed % tc["eval_every"] == 0 or completed == total_steps
            if is_eval and len(val_ds):
                val_loss = evaluate_loss(model, val_loader, device)
                print(f"  >> val loss {val_loss:.4f}")
                record = {"step": completed, "train_loss": loss_value, "val_loss": val_loss,
                          "lr": lr, "grad_norm": float(grad_norm)}
                with open(out_dir / "metrics.jsonl", "a") as f:
                    f.write(json.dumps(record) + "\n")
                if val_loss < best_val:
                    best_val = val_loss
                    torch.save(
                        {"model": model.state_dict(), "step": completed, "val_loss": val_loss,
                         "model_cfg": cfg, "sft_cfg": tc},
                        out_dir / "best.pt",
                    )
                    print(f"  >> saved {out_dir / 'best.pt'}")
    if not (out_dir / "best.pt").exists():
        torch.save(
            {"model": model.state_dict(), "step": completed, "val_loss": best_val,
             "model_cfg": cfg, "sft_cfg": tc},
            out_dir / "best.pt",
        )
    print(f"done: {completed} steps, best val loss {best_val:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sft.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    main(args.config, args.set)
