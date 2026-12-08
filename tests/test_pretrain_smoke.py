# Tiny CPU pretraining runs through the real main(): metrics, checkpoints, resume, locked settings.
import json
from itertools import pairwise

import numpy as np
import pytest
import yaml

from sarthllm.model.llm import SarthLLM
from sarthllm.train import pretrain
from sarthllm.train.checkpoint import list_checkpoints, load_latest_checkpoint, save_checkpoint
from sarthllm.train.optim import build_optimizer, get_lr

TINY = {
    "vocab_size": 50257,
    "context_length": 16,
    "emb_dim": 32,
    "n_heads": 4,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": True,
}


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Returns (config_path, out_dir); the model config is swapped for a tiny one."""
    monkeypatch.setattr(pretrain, "cfg", TINY)
    data = tmp_path / "data"
    data.mkdir()
    tokens = np.random.default_rng(0).integers(0, 1000, size=2000).astype(np.uint16)
    tokens.tofile(data / "shard_000.bin")
    meta = {
        "tokenizer": "gpt2",
        "dtype": "uint16",
        "eot_id": 50256,
        "docs_consumed": 0,
        "shards": [{"file": "shard_000.bin", "tokens": 2000}],
        "total_tokens": 2000,
    }
    (data / "meta.json").write_text(json.dumps(meta))
    out_dir = tmp_path / "run"
    config = {
        "data_dir": str(data),
        "max_tokens": 2000,
        "test_ratio": 0.1,
        "micro_batch_size": 2,
        "tokens_per_step": 64,
        "peak_lr": 1e-3,
        "min_lr": 1e-4,
        "warmup_steps": 2,
        "weight_decay": 0.1,
        "beta1": 0.9,
        "beta2": 0.95,
        "grad_clip": 1.0,
        "eval_every": 3,
        "eval_batches": 2,
        "checkpoint_every_minutes": 1000,
        "sample_prompt": "Hello",
        "seed": 7,
        "out_dir": str(out_dir),
        "log_every": 1,
        "max_steps": 6,
        "hf_runs_repo": None,
        "upload_every_minutes": 60,
        "max_runtime_minutes": 10,
    }
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(config))
    return path, out_dir


def read_metrics(out_dir):
    lines = (out_dir / "metrics.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_run_writes_metrics_best_and_final_checkpoint(run):
    config_path, out_dir = run
    pretrain.main(config_path, [])
    metrics = read_metrics(out_dir)
    assert [m["step"] for m in metrics] == [1, 2, 3, 4, 5, 6]
    assert all(np.isfinite(m["train_loss"]) for m in metrics)
    assert metrics[-1]["tokens_seen"] == 6 * 64
    assert "test_loss" in metrics[2] and "test_loss" in metrics[5] and "test_loss" not in metrics[0]
    assert (out_dir / "best.pt").exists()
    assert [p.name for p in list_checkpoints(out_dir)] == ["ckpt_000006.pt"]


def test_warmup_lr_is_logged(run):
    config_path, out_dir = run
    pretrain.main(config_path, ["max_steps=3"])
    lrs = [m["lr"] for m in read_metrics(out_dir)]
    assert lrs[0] == pytest.approx(0.5e-3)
    assert lrs[1] == pytest.approx(1e-3)


def test_resume_continues_from_saved_step(run):
    config_path, out_dir = run
    pretrain.main(
        config_path, ["max_runtime_minutes=0"]
    )  # time is up after step 1: saves and stops
    assert load_latest_checkpoint(out_dir, "cpu")["step"] == 1
    pretrain.main(config_path, [])
    steps = [m["step"] for m in read_metrics(out_dir)]
    assert steps == [1, 2, 3, 4, 5, 6]  # no step repeated, none skipped
    assert load_latest_checkpoint(out_dir, "cpu")["step"] == 6


def test_resume_matches_uninterrupted_run(run, tmp_path):
    config_path, out_dir = run
    pretrain.main(config_path, [])
    straight = [m["train_loss"] for m in read_metrics(out_dir)]

    other = tmp_path / "other"
    pretrain.main(config_path, [f"out_dir={other}", "max_runtime_minutes=0"])
    pretrain.main(config_path, [f"out_dir={other}"])
    resumed = [m["train_loss"] for m in read_metrics(other)]
    assert resumed == pytest.approx(straight, rel=1e-4)


@pytest.mark.parametrize(
    "override", ["peak_lr=0.002", "max_steps=5", "seed=8", "tokens_per_step=32"]
)
def test_resume_refuses_changed_locked_setting(run, override):
    config_path, _ = run
    pretrain.main(config_path, ["max_runtime_minutes=0"])
    with pytest.raises(SystemExit, match="cannot resume"):
        pretrain.main(config_path, [override])


def test_resume_refuses_different_model_config(run, monkeypatch):
    config_path, _ = run
    pretrain.main(config_path, ["max_runtime_minutes=0"])
    monkeypatch.setattr(pretrain, "cfg", {**TINY, "n_layers": 1})
    with pytest.raises(SystemExit, match="different model config"):
        pretrain.main(config_path, [])


def test_finished_run_is_not_retrained(run, capsys):
    config_path, out_dir = run
    pretrain.main(config_path, [])
    before = read_metrics(out_dir)
    pretrain.main(config_path, [])
    assert "already finished" in capsys.readouterr().out
    assert read_metrics(out_dir) == before


def test_unknown_override_is_rejected(run):
    config_path, _ = run
    with pytest.raises(SystemExit, match="unknown setting"):
        pretrain.main(config_path, ["no_such_key=1"])


def test_indivisible_batch_math_raises(run):
    config_path, _ = run
    with pytest.raises(ValueError, match="divisible"):
        pretrain.main(config_path, ["micro_batch_size=3"])


def test_hub_pulls_before_training_and_pushes_at_end(run, monkeypatch):
    config_path, _ = run
    calls = []
    monkeypatch.setattr(pretrain, "pull_latest", lambda out, repo: calls.append(("pull", repo)))
    monkeypatch.setattr(
        pretrain,
        "push_run",
        lambda out, repo, include_best=False: calls.append(("push", include_best)),
    )
    pretrain.main(config_path, ["hf_runs_repo=me/runs", "max_steps=2", "upload_every_minutes=1000"])
    assert calls == [("pull", "me/runs"), ("push", True)]  # no mid-run upload before the cadence


def test_hub_mid_run_upload_follows_cadence(run, monkeypatch):
    config_path, _ = run
    pushes = []
    monkeypatch.setattr(pretrain, "pull_latest", lambda out, repo: None)
    monkeypatch.setattr(
        pretrain, "push_run", lambda out, repo, include_best=False: pushes.append(include_best)
    )
    pretrain.main(config_path, ["hf_runs_repo=me/runs", "max_steps=2", "upload_every_minutes=-1"])
    assert pushes == [False, True]  # one after the final-step checkpoint, then the final upload


# --- LR schedule edges -------------------------------------------------------------------------


def test_lr_schedule_edges():
    peak, low, warmup, total = 1.0, 0.1, 10, 110
    assert get_lr(0, peak, low, warmup, total) == pytest.approx(0.1)  # first warmup step
    assert get_lr(warmup - 1, peak, low, warmup, total) == pytest.approx(
        peak
    )  # warmup ends at peak
    assert get_lr(warmup, peak, low, warmup, total) == pytest.approx(peak)  # cosine starts at peak
    assert get_lr(60, peak, low, warmup, total) == pytest.approx((peak + low) / 2)  # midpoint
    assert get_lr(total, peak, low, warmup, total) == low
    assert get_lr(total + 50, peak, low, warmup, total) == low


def test_lr_without_warmup_starts_at_peak():
    assert get_lr(0, 1.0, 0.1, 0, 100) == pytest.approx(1.0)


def test_lr_decreases_monotonically_after_warmup():
    lrs = [get_lr(s, 1.0, 0.1, 5, 50) for s in range(5, 51)]
    assert all(a >= b for a, b in pairwise(lrs))


# --- weight-decay grouping ---------------------------------------------------------------------


def test_weight_decay_applies_only_to_matrices():
    model = SarthLLM(TINY)
    optimizer = build_optimizer(model, 1e-3, 0.1)
    decay, no_decay = optimizer.param_groups
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay["params"])
    assert all(p.dim() < 2 for p in no_decay["params"])
    assert len(decay["params"]) + len(no_decay["params"]) == len(list(model.parameters()))
    assert no_decay["params"]  # biases / norm scales exist and are excluded


# --- checkpoint retention ----------------------------------------------------------------------


def test_checkpoint_retention_keeps_newest_two(tmp_path):
    for step in (10, 20, 30, 40):
        save_checkpoint({"step": step}, tmp_path, step)
    assert [p.name for p in list_checkpoints(tmp_path)] == ["ckpt_000030.pt", "ckpt_000040.pt"]
    assert not list(tmp_path.glob("*.tmp"))


def test_load_latest_skips_corrupt_newest(tmp_path):
    save_checkpoint({"step": 10}, tmp_path, 10)
    (tmp_path / "ckpt_000020.pt").write_bytes(b"not a checkpoint")
    assert load_latest_checkpoint(tmp_path, "cpu") == {"step": 10}


def test_load_latest_without_checkpoints_is_none(tmp_path):
    assert load_latest_checkpoint(tmp_path, "cpu") is None


def test_sigterm_handler_raises_keyboard_interrupt():
    with pytest.raises(KeyboardInterrupt):
        pretrain.raise_keyboard_interrupt(15, None)


def continued_config(config_path, tmp_path, init_path):
    config = yaml.safe_load(config_path.read_text())
    config.update(
        fresh_data_after_tokens=1000,
        init_from=str(init_path),
        out_dir=str(tmp_path / "run2"),
        max_steps=3,
    )
    path = tmp_path / "continue.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_fresh_data_trains_after_the_first_runs_tokens_and_keeps_its_test_set(run, tmp_path):
    config_path, _ = run
    tc = pretrain.load_train_config(continued_config(config_path, tmp_path, "unused.pt"), [])
    train_ds, test_ds = pretrain.build_datasets(tc)
    context = TINY["context_length"]
    test_starts = [test_ds.dataset.start + i * context for i in test_ds.indices]
    assert max(test_starts) + context < 1000  # held-out text comes from the first run's tokens
    assert train_ds.start >= 1000 - context  # training starts where the first run stopped
    assert train_ds.start % context == 0 and len(train_ds) > 0
    # identical to the split the first run used, so test losses are comparable
    first = pretrain.load_train_config(config_path, [])
    first.update(max_tokens=1000)
    _, first_test = pretrain.build_datasets(first)
    assert list(first_test.indices) == list(test_ds.indices)


def test_init_from_warm_starts_a_new_run(run, tmp_path, capsys):
    config_path, _ = run
    torch_model = SarthLLM(TINY)
    init_path = tmp_path / "init.pt"
    import torch

    torch.save({"model": torch_model.state_dict(), "step": 99}, init_path)
    path = continued_config(config_path, tmp_path, init_path)
    pretrain.main(path, [])
    assert "initialised from" in capsys.readouterr().out
    assert (tmp_path / "run2" / "metrics.jsonl").exists()
