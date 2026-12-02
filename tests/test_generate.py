import time

import pytest
import torch

from sarthllm.model.generate import generate, generate_text
from sarthllm.model.llm import SarthLLM
from sarthllm.model.load import build_from_checkpoint, load_model

SMALL = {
    "vocab_size": 101,
    "context_length": 32,
    "emb_dim": 32,
    "n_heads": 4,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": True,
}


@pytest.fixture
def model():
    torch.manual_seed(0)
    return SarthLLM(SMALL).eval()


def test_cached_logits_match_full_forward(model):
    ids = torch.randint(0, 101, (2, 12))
    full = model(ids)
    prefix_logits, past = model(ids[:, :7], use_cache=True)
    parts = [prefix_logits]
    for t in range(7, 12):  # one token at a time
        step, past = model(ids[:, t : t + 1], past_kv=past, use_cache=True)
        parts.append(step)
    torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=1e-5, rtol=1e-5)
    # a multi-token chunk on top of a cache exercises the causal-mask path
    _, past = model(ids[:, :5], use_cache=True)
    chunk, _ = model(ids[:, 5:12], past_kv=past, use_cache=True)
    torch.testing.assert_close(chunk, full[:, 5:], atol=1e-5, rtol=1e-5)


def test_cache_does_not_change_parameters(model):
    keys = list(model.state_dict())
    assert keys == list(SarthLLM(SMALL).state_dict())
    assert sum(p.numel() for p in model.parameters()) == sum(
        p.numel() for p in SarthLLM(SMALL).parameters()
    )


def test_context_overflow_with_cache_raises(model):
    _, past = model(torch.randint(0, 101, (1, 32)), use_cache=True)
    with pytest.raises(ValueError):
        model(torch.randint(0, 101, (1, 1)), past_kv=past, use_cache=True)


def test_greedy_cache_equals_recompute(model):
    prompt = torch.randint(0, 101, (3, 5))
    fast = generate(model, prompt, 20, use_cache=True)
    slow = generate(model, prompt, 20, use_cache=False)
    assert torch.equal(fast, slow)
    assert fast.shape == (3, 25)


def test_falls_back_to_sliding_window_past_context(model):
    prompt = torch.randint(0, 101, (1, 20))
    out = generate(model, prompt, 30)  # 50 > context 32
    assert out.shape == (1, 50)
    assert torch.equal(out, generate(model, prompt, 30, use_cache=False))


def test_eos_stops_each_row_and_pads(model):
    prompt = torch.randint(0, 101, (3, 4))
    free = generate(model, prompt, 10)
    eos = int(free[0, 6])  # a token row 0 emits at its 3rd new position
    out = generate(model, prompt, 10, eos_id=eos)
    first = (out[0, 4:] == eos).nonzero()[0].item()
    assert first <= 2
    assert (out[0, 4 + first :] == eos).all()  # padded after stopping
    assert torch.equal(out[0, : 4 + first], free[0, : 4 + first])


def test_all_rows_stopped_ends_early(model):
    prompt = torch.randint(0, 101, (1, 4))
    eos = int(generate(model, prompt, 1)[0, -1])
    out = generate(model, prompt, 10, eos_id=eos)
    assert out.shape[1] == 5  # eos kept, loop ended


def test_repetition_penalty_changes_greedy_output(model):
    prompt = torch.randint(0, 101, (1, 4))
    plain = generate(model, prompt, 25)
    penalised = generate(model, prompt, 25, repetition_penalty=5.0)
    assert not torch.equal(plain, penalised)
    assert len(set(penalised[0, 4:].tolist())) >= len(set(plain[0, 4:].tolist()))
    assert torch.equal(plain, generate(model, prompt, 25, repetition_penalty=1.0))


def test_sampling_is_reproducible_with_cache(model):
    prompt = torch.randint(0, 101, (2, 4))
    torch.manual_seed(1)
    a = generate(model, prompt, 10, temperature=0.9, top_k=5)
    torch.manual_seed(1)
    b = generate(model, prompt, 10, temperature=0.9, top_k=5, use_cache=False)
    assert torch.equal(a, b)


def test_generate_text_runs():
    torch.manual_seed(0)
    model = SarthLLM({**SMALL, "vocab_size": 50257})
    assert isinstance(generate_text(model, "Hello", max_new_tokens=3, temperature=0.0), str)


def test_cache_matches_recompute_on_longer_run():
    torch.manual_seed(0)
    cfg = {**SMALL, "context_length": 96, "emb_dim": 64, "n_layers": 4}
    model = SarthLLM(cfg).eval()
    prompt = torch.randint(0, 101, (1, 8))
    generate(model, prompt, 2)  # warm up
    t0 = time.perf_counter()
    slow = generate(model, prompt, 80, use_cache=False)
    t_slow = time.perf_counter() - t0
    t0 = time.perf_counter()
    fast = generate(model, prompt, 80, use_cache=True)
    t_fast = time.perf_counter() - t0
    assert torch.equal(fast, slow)
    print(f"recompute {t_slow:.3f}s, kv cache {t_fast:.3f}s, speedup {t_slow / t_fast:.1f}x")
    # speed is reported, not asserted: wall-clock asserts are flaky on shared CI runners


def test_load_honours_checkpoint_model_cfg():
    ckpt = {"model": SarthLLM(SMALL).state_dict(), "model_cfg": SMALL, "step": 3}
    model = build_from_checkpoint(ckpt, "cpu")
    assert model.context_length == SMALL["context_length"]
    assert not model.training


def test_load_falls_back_to_default_cfg_when_missing(monkeypatch):
    import sarthllm.model.load as load_mod

    monkeypatch.setattr(load_mod, "cfg", SMALL)  # stand-in "default" so the test stays tiny
    ckpt = {"model": SarthLLM(SMALL).state_dict(), "step": 1}  # pretrain-style: no model_cfg
    assert build_from_checkpoint(ckpt, "cpu").context_length == SMALL["context_length"]


def test_load_model_uses_mocked_hub_download(tmp_path, monkeypatch):
    import sarthllm.model.load as load_mod

    path = tmp_path / "best.pt"
    torch.save({"model": SarthLLM(SMALL).state_dict(), "model_cfg": SMALL, "step": 7}, path)
    monkeypatch.setattr(load_mod, "hf_hub_download", lambda *a, **k: str(path))
    assert load_model("fake/repo", "cpu").context_length == SMALL["context_length"]
