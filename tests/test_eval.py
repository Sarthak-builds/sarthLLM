import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

from sarthllm.eval import hellaswag
from sarthllm.model.llm import SarthLLM

SMALL = {
    "vocab_size": 50257,
    "context_length": 8,
    "emb_dim": 16,
    "n_heads": 2,
    "n_layers": 1,
    "drop_rate": 0.0,
    "qkv_bias": True,
}
LONG_SMALL = {**SMALL, "context_length": 64}
EXAMPLES = [
    {
        "ctx": "A man is sitting on a roof.",
        "label": 1,
        "endings": ["he cooks", "he starts pulling up roofing", "he sleeps", "he flies away now"],
    },
    {
        "ctx": "A woman walks a dog.",
        "label": 0,
        "endings": ["the dog runs", "it rains", "a bird sings loudly today", "x"],
    },
]


def _load_script():
    path = Path(__file__).resolve().parent.parent / "scripts" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("evaluate_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def model():
    torch.manual_seed(0)
    return SarthLLM(SMALL).eval()


@pytest.fixture
def long_model():
    torch.manual_seed(0)
    return SarthLLM(LONG_SMALL).eval()


def test_hellaswag_reports_all_three_accuracies(long_model):
    result = hellaswag.evaluate_hellaswag(long_model, EXAMPLES, "cpu")
    assert set(result) == {"acc", "acc_norm", "acc_norm_token", "acc_norm_bytes", "n_examples"}
    assert result["acc_norm"] == result["acc_norm_token"]  # backward-compatible alias
    assert result["n_examples"] == 2
    for key in ("acc", "acc_norm_token", "acc_norm_bytes"):
        assert result[key] in (0.0, 0.5, 1.0)


def test_byte_normalisation_prefers_the_longer_ending_on_equal_totals(model, monkeypatch):
    monkeypatch.setattr(hellaswag, "score_endings", lambda m, e, d: ([-4.0] * 4, [-1.0] * 4))
    example = {"ctx": "c", "label": 3, "endings": ["a", "bb", "ccc", "dddddddd"]}
    assert hellaswag.evaluate_hellaswag(model, [example], "cpu")["acc_norm_bytes"] == 1.0


def test_load_examples_reads_cache_without_network(tmp_path, monkeypatch):
    path = tmp_path / "hs.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in EXAMPLES))
    monkeypatch.setattr(
        hellaswag, "_download_examples", lambda p: pytest.fail("must not hit the network")
    )
    assert len(hellaswag.load_examples(path)) == 2
    assert len(hellaswag.load_examples(path, limit=1)) == 1


def test_load_examples_downloads_when_missing(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(hellaswag, "_download_examples", lambda p: called.append(p) or EXAMPLES)
    assert hellaswag.load_examples(tmp_path / "missing.jsonl") == EXAMPLES
    assert called


def test_subset_label_and_default_config_path():
    script = _load_script()
    assert script.subset_label(200) == "first_200_windows"
    assert script.subset_label(0) == "full_test_split"
    assert script.DEFAULT_TRAIN_CONFIG.is_absolute()  # independent of the working directory
    assert script.DEFAULT_TRAIN_CONFIG.exists()


def test_test_loss_subsets(tiny_shards, model):
    script = _load_script()
    tc = {"data_dir": str(tiny_shards), "max_tokens": 45, "test_ratio": 0.5, "seed": 1}
    one, n1 = script.test_loss(model, tc, "cpu", 1, 1)
    full, n_full = script.test_loss(model, tc, "cpu", 0, 1)
    assert n1 == 1 and n_full >= n1
    assert math.isfinite(one) and math.isfinite(full)


def test_main_writes_results_with_subset_and_compat_keys(
    tmp_path, monkeypatch, tiny_shards, long_model
):
    script = _load_script()
    config = tmp_path / "train.yaml"
    config.write_text(
        f"data_dir: {tiny_shards.as_posix()}\nmax_tokens: 45\ntest_ratio: 0.5\nseed: 1\n"
        "hf_runs_repo: fake/repo\n"
    )
    monkeypatch.setattr(script, "load_weights", lambda tc, device, weights: long_model)
    monkeypatch.setattr(script, "test_loss", lambda m, tc, d, windows, bs: (3.0, windows or 5))
    monkeypatch.setattr(script, "load_examples", lambda path, limit=None: EXAMPLES)
    out = tmp_path / "res.json"
    script.main([1, 0], 0, 1, out, train_config=config)
    res = json.loads(out.read_text())
    assert res["test_subset"] == "first_1_windows"
    assert [s["subset"] for s in res["test_subsets"]] == ["first_1_windows", "full_test_split"]
    for key in (
        "test_loss",
        "perplexity",
        "test_windows",
        "hellaswag_acc",
        "hellaswag_acc_norm",
        "hellaswag_stderr",
        "hellaswag_examples",
        "hellaswag_acc_norm_token",
        "hellaswag_acc_norm_bytes",
    ):
        assert key in res
