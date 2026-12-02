# CPU tests for the SFT pipeline: tiny model, tiny data, no network, no GPU.
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from sarthllm.data.tokenizer import encode, encode_doc
from sarthllm.model.llm import SarthLLM
from sarthllm.sft import build_data, train
from sarthllm.sft.dataset import SftDataset, collate_batch
from sarthllm.sft.decode import greedy_clean, greedy_clean_batch
from sarthllm.train.checkpoint import list_checkpoints

TINY_MODEL = {
    "vocab_size": 50257,
    "context_length": 256,
    "emb_dim": 16,
    "n_heads": 2,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": True,
}

SENTENCES = [
    "The river carried the small boat past the old mill.",
    "Farmers in the valley plant wheat in early spring.",
    "A careful student reads every question twice before answering.",
    "The museum opens its doors at nine every morning.",
    "Clouds gathered over the hills as the afternoon wore on.",
    "Engineers tested the bridge with heavy trucks last week.",
]


def make_rows(count, split, seed=0):
    rng = random.Random(seed)
    rows = []
    for i in range(count):
        text = " ".join(rng.sample(SENTENCES, 2))
        rows.append(
            {
                "task": "spacing",
                "instruction": "Clean up the spacing.",
                "input": text.replace(" ", "  ", 1),
                "output": text,
                "noise": {},
                "seed": i,
                "split": split,
            }
        )
    return rows


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def write_config(path, config):
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


@pytest.fixture
def sft_setup(tmp_path):
    """A tiny model + 24 train / 4 val examples: 12 micro-batches, accumulation 2, max 3 steps."""
    data_dir = tmp_path / "sft"
    data_dir.mkdir()
    write_jsonl(data_dir / "train.jsonl", make_rows(24, "train"))
    write_jsonl(data_dir / "val.jsonl", make_rows(4, "val", seed=99))
    train_cfg = {
        "base_weights": None,
        "base_repo": None,
        "out_dir": str(tmp_path / "run"),
        "epochs": 1,
        "batch_size": 2,
        "grad_accum_steps": 2,
        "lr": 1e-3,
        "min_lr": 1e-4,
        "warmup_ratio": 0.05,
        "weight_decay": 0.1,
        "beta1": 0.9,
        "beta2": 0.95,
        "grad_clip": 1.0,
        "eval_every": 2,
        "log_every": 1,
        "checkpoint_every_steps": 1,
        "checkpoint_every_minutes": 60,
        "upload_every_minutes": 60,
        "max_minutes": None,
        "hf_runs_repo": None,
        "seed": 7,
        "max_steps": 3,
    }
    config = {"output_dir": str(data_dir), "model": TINY_MODEL, "train": train_cfg}
    return write_config(tmp_path / "sft.yaml", config), Path(train_cfg["out_dir"])


def read_metrics(out_dir):
    return [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text().splitlines()]


def with_out_dir(config_path, out_dir):
    data = yaml.safe_load(config_path.read_text())
    data["train"]["out_dir"] = str(out_dir)
    return write_config(config_path.with_name(f"{out_dir.name}.yaml"), data)


# --- end-to-end run, resume, limits --------------------------------------------------------


def test_short_run_writes_checkpoints_best_and_train_metrics(sft_setup):
    config, out_dir = sft_setup
    train.main(config, [])
    assert [p.name for p in list_checkpoints(out_dir)] == ["ckpt_000002.pt", "ckpt_000003.pt"]
    assert torch.load(out_dir / "best.pt", weights_only=True)["model_cfg"] == TINY_MODEL
    metrics = read_metrics(out_dir)
    assert [m["step"] for m in metrics] == [1, 2, 3]  # train loss is logged on non-eval steps too
    assert all("train_loss" in m for m in metrics)
    assert "val_loss" in metrics[1] and "val_loss" not in metrics[0]


def test_steps_count_optimizer_steps_not_micro_batches(sft_setup):
    config, out_dir = sft_setup
    train.main(config, ["max_steps=null"])  # 24 rows / batch 2 = 12 micro-batches / accum 2
    assert read_metrics(out_dir)[-1]["step"] == 6


def test_resume_reproduces_uninterrupted_run(sft_setup, tmp_path, capsys):
    config, full_dir = sft_setup
    train.main(config, [])
    full = torch.load(list_checkpoints(full_dir)[-1], weights_only=True)

    resumed_dir = tmp_path / "resumed"
    config2 = with_out_dir(config, resumed_dir)
    train.main(config2, ["max_minutes=0.0000001"])  # stops after step 1, checkpoint saved
    assert list_checkpoints(resumed_dir)[-1].name == "ckpt_000001.pt"
    capsys.readouterr()
    train.main(config2, [])
    assert "resumed from step 1" in capsys.readouterr().out
    resumed = torch.load(list_checkpoints(resumed_dir)[-1], weights_only=True)
    assert resumed["step"] == full["step"] == 3
    for name, tensor in full["model"].items():
        assert torch.allclose(resumed["model"][name], tensor, atol=1e-6), name
    assert [m["step"] for m in read_metrics(resumed_dir)] == [1, 2, 3]


def test_finished_run_is_not_retrained(sft_setup, capsys):
    config, _ = sft_setup
    train.main(config, [])
    capsys.readouterr()
    train.main(config, [])
    assert "training already finished" in capsys.readouterr().out


def test_resume_refuses_changed_schedule(sft_setup):
    config, _ = sft_setup
    train.main(config, [])
    with pytest.raises(SystemExit, match="cannot resume"):
        train.main(config, ["lr=0.01"])


def test_time_limit_saves_checkpoint_and_stops(sft_setup, capsys):
    config, out_dir = sft_setup
    train.main(config, ["max_minutes=0.0000001"])
    assert "time limit reached after step 1" in capsys.readouterr().out
    assert list_checkpoints(out_dir)[-1].name == "ckpt_000001.pt"


def test_interrupt_mid_step_saves_last_completed_step(sft_setup, monkeypatch, capsys):
    config, out_dir = sft_setup
    real = train.compute_loss
    calls = {"n": 0}

    def interrupting(model, *args, **kwargs):
        if model.training:
            calls["n"] += 1
            if calls["n"] == 5:  # first micro-batch of step 3 (two micro-batches per step)
                raise KeyboardInterrupt
        return real(model, *args, **kwargs)

    monkeypatch.setattr(train, "compute_loss", interrupting)
    train.main(config, ["max_steps=null"])
    assert "interrupted: saving checkpoint at step 2" in capsys.readouterr().out
    assert list_checkpoints(out_dir)[-1].name == "ckpt_000002.pt"


def test_hub_failure_never_crashes_run(sft_setup, monkeypatch, capsys):
    import sarthllm.train.hub_sync as hub

    config, out_dir = sft_setup
    monkeypatch.setenv("HF_TOKEN", "dummy-token-for-test")  # never sent anywhere: all calls fail
    monkeypatch.setattr(train, "pull_latest", lambda *args, **kwargs: None)

    def offline(*args, **kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr(hub, "_push_run", offline)
    data = yaml.safe_load(config.read_text())
    data["train"].update({"hf_runs_repo": "someone/private-sft-runs", "upload_every_minutes": -1})
    write_config(config, data)
    train.main(config, [])
    assert "upload to someone/private-sft-runs failed" in capsys.readouterr().out
    assert (out_dir / "best.pt").exists()


def test_hub_sync_is_skipped_without_token(sft_setup, monkeypatch, capsys):
    config, _ = sft_setup
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    data = yaml.safe_load(config.read_text())
    data["train"]["hf_runs_repo"] = "someone/private-sft-runs"
    write_config(config, data)
    train.main(config, [])
    assert "Hub sync disabled" in capsys.readouterr().out


def test_unknown_override_is_rejected(sft_setup):
    config, _ = sft_setup
    with pytest.raises(SystemExit, match="unknown training setting"):
        train.main(config, ["nope=1"])


# --- schedule and data order ---------------------------------------------------------------


def test_warmup_is_sane_for_short_runs():
    assert train.warmup_steps_for(1, 0.05) == 1
    assert train.warmup_steps_for(3, 0.05) == 1
    assert train.warmup_steps_for(2, 0.9) == 1
    assert train.warmup_steps_for(10, 0.9) == 5  # capped at half the run
    assert train.warmup_steps_for(10000, 0.05) == 500


def test_skipping_micro_batches_matches_the_uninterrupted_order(tmp_path):
    write_jsonl(tmp_path / "t.jsonl", make_rows(10, "train"))
    ds = SftDataset(tmp_path / "t.jsonl", max_length=256)
    full = list(train.micro_batches(ds, 2, 2, seed=3))
    assert len(full) == 10  # 5 batches per epoch, 2 epochs
    for skip in (0, 3, 5, 7):
        tail = list(train.micro_batches(ds, 2, 2, seed=3, start_micro=skip))
        assert len(tail) == len(full) - skip
        for got, want in zip(tail, full[skip:]):
            assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


# --- loss mask -----------------------------------------------------------------------------


def test_collate_masks_prompt_and_padding(tmp_path):
    write_jsonl(tmp_path / "t.jsonl", make_rows(3, "train"))
    ds = SftDataset(tmp_path / "t.jsonl", max_length=256)
    ids, labels = collate_batch([ds[0], ds[1], ds[2]])
    for row in range(3):
        length = len(ds.rows[row]["input_ids"])
        assert (labels[row, length:] == -100).all()
        assert (ids[row, length:] == 0).all()
        masked = (labels[row, :length] == -100).sum().item()
        assert 0 < masked < length  # prompt masked, response supervised


def test_loss_is_the_mean_over_unmasked_positions_only():
    torch.manual_seed(0)
    model = SarthLLM(TINY_MODEL)
    ids = torch.tensor([[5, 6, 7, 8, 9, 10]])
    labels = torch.tensor([[-100, -100, 8, 9, 10, 11]])
    logits = model(ids)[0]
    log_probs = torch.log_softmax(logits, dim=-1)
    expected = -sum(log_probs[i, labels[0, i]] for i in range(2, 6)) / 4
    assert torch.allclose(train.compute_loss(model, ids, labels, "cpu"), expected, atol=1e-5)
    all_masked = torch.full_like(labels, -100)
    assert train.compute_loss(model, ids, all_masked, "cpu").isnan()  # nothing supervised


# --- batched decoding ----------------------------------------------------------------------


def test_batched_greedy_matches_unbatched():
    torch.manual_seed(1)
    model = SarthLLM(TINY_MODEL).eval()
    items = [
        ("Clean up the spacing.", "short  text"),
        ("Fix the typos.", "The quick brwn fox jumps ovr the lazy dog and runs far away."),
        ("Clean up this text.", "a"),
        ("Fix the typos.", "Another  longer input with doubled  spaces and so on, to vary length."),
    ]
    expected = [greedy_clean(model, i, t, "cpu", TINY_MODEL["context_length"]) for i, t in items]
    for batch_size in (1, 3, 16):
        assert (
            greedy_clean_batch(model, items, "cpu", TINY_MODEL["context_length"], batch_size)
            == expected
        )


def test_batched_greedy_reports_end_of_text(monkeypatch):
    # force the model to emit EOT right away: output is empty and saw_eos is True on both paths
    from sarthllm.data.tokenizer import EOT_ID

    class AlwaysEot(torch.nn.Module):
        def forward(self, ids):
            logits = torch.zeros(*ids.shape, 50257)
            logits[..., EOT_ID] = 5.0
            return logits

    model = AlwaysEot()
    single = greedy_clean(model, "Fix.", "text", "cpu", 256)
    assert single == ("", True)
    assert greedy_clean_batch(model, [("Fix.", "text")], "cpu", 256) == [single]


def test_decode_respects_context_window():
    torch.manual_seed(2)
    model = SarthLLM(TINY_MODEL).eval()
    long_text = "word " * 400  # longer than the 256-token context: no room to generate
    assert greedy_clean_batch(model, [("x", long_text)], "cpu", 256) == [("", False)]


# --- build_data: disjoint splits and max_input_tokens ---------------------------------------

CORPUS_SENTENCES = [
    f"In year {i} the {noun} of the northern province {verb} across the {place} with great care."
    for i, (noun, verb, place) in enumerate(
        (n, v, p)
        for n in ("farmers", "sailors", "scholars", "builders", "weavers")
        for v in ("walked", "travelled", "marched")
        for p in ("valley", "coast", "mountains", "plains")
    )
]


@pytest.fixture
def corpus_dir(tmp_path):
    """Token shards with enough text for many 1024-token windows (the real context length)."""
    rng = random.Random(5)
    tokens = []
    for _ in range(8):
        words = [rng.choice(CORPUS_SENTENCES) for _ in range(400)]
        tokens += encode_doc(" ".join(words))
    data = np.array(tokens, dtype=np.uint16)
    directory = tmp_path / "corpus"
    directory.mkdir()
    (directory / "shard_000.bin").write_bytes(data.tobytes())
    (directory / "meta.json").write_text(
        json.dumps(
            {
                "tokenizer": "gpt2",
                "dtype": "uint16",
                "eot_id": 50256,
                "docs_consumed": 8,
                "shards": [{"file": "shard_000.bin", "tokens": len(data)}],
                "total_tokens": len(data),
            }
        )
    )
    return directory


def build_config(tmp_path, corpus_dir, max_input_tokens):
    config = yaml.safe_load(Path("configs/sft.yaml").read_text())
    config["source"].update(
        {
            "data_dir": str(corpus_dir),
            "max_tokens": 10**9,
            "test_ratio": 0.2,
            "chunk_min_words": 15,
            "chunk_max_words": 30,
            "max_input_tokens": max_input_tokens,
        }
    )
    config["sizes"] = {"train": 40, "val": 10, "test_per_task": 3, "test_identity": 3}
    config["output_dir"] = str(tmp_path / "out")
    return write_config(tmp_path / "build.yaml", config), Path(config["output_dir"])


def read_split(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_train_val_test_share_no_source_text(tmp_path, corpus_dir):
    config, out = build_config(tmp_path, corpus_dir, max_input_tokens=200)
    build_data.main(config, [])
    sources = [
        {row["output"].lower() for row in read_split(out / f"{name}.jsonl")}
        for name in ("train", "val", "test")
    ]
    assert all(sources)
    assert not sources[0] & sources[1]
    assert not sources[0] & sources[2]
    assert not sources[1] & sources[2]


def test_max_input_tokens_is_enforced(tmp_path, corpus_dir):
    config, out = build_config(tmp_path, corpus_dir, max_input_tokens=45)
    build_data.main(config, [])
    for name in ("train", "val", "test"):
        for row in read_split(out / f"{name}.jsonl"):
            assert len(encode(row["input"])) <= 45
            assert len(encode(row["output"])) <= 45


def test_max_input_tokens_too_small_fails_loudly(tmp_path, corpus_dir):
    config, _ = build_config(tmp_path, corpus_dir, max_input_tokens=3)
    with pytest.raises(SystemExit, match="no usable chunks"):
        build_data.main(config, [])


def test_resume_on_fresh_disk_resets_best_and_trims_metrics(sft_setup, tmp_path):
    config, out_dir = sft_setup
    train.main(config, ["max_minutes=0.0000001"])  # checkpoint at step 1
    (out_dir / "metrics.jsonl").write_text(
        json.dumps({"step": 1}) + "\n" + json.dumps({"step": 2}) + "\n"
    )  # stale future record
    train.main(config, [])
    assert [m["step"] for m in read_metrics(out_dir)] == [1, 2, 3]
    best = torch.load(out_dir / "best.pt", weights_only=True)
    assert best["step"] in (2, 3)
