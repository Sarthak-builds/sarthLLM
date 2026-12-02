import math

import pytest
import torch
from torch import nn

from sarthllm.model.config import SARTHLLM_CONFIG, cfg
from sarthllm.model.layers import GELU, FeedForward, LayerNorm, Residual
from sarthllm.model.llm import SarthLLM
from sarthllm.model.multi_head_attention import MultiHeadAttention

SMALL = {
    "vocab_size": 101,
    "context_length": 16,
    "emb_dim": 32,
    "n_heads": 4,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": True,
}


def test_config_is_gpt2_small():
    assert cfg is SARTHLLM_CONFIG
    assert cfg["vocab_size"] == 50257
    assert cfg["context_length"] == 1024
    assert cfg["emb_dim"] == 768
    assert cfg["n_layers"] == 12
    assert cfg["n_heads"] == 12
    assert cfg["emb_dim"] // cfg["n_heads"] == 64


def test_full_parameter_count():
    model = SarthLLM(SARTHLLM_CONFIG)
    assert sum(p.numel() for p in model.parameters()) == 124_439_808
    assert model.out_head.weight is model.tok_emb.weight  # tied embeddings


def test_forward_shape_and_context_guard():
    model = SarthLLM(SMALL)
    ids = torch.randint(0, SMALL["vocab_size"], (2, 8))
    assert model(ids).shape == (2, 8, SMALL["vocab_size"])
    with pytest.raises(ValueError):
        model(torch.randint(0, SMALL["vocab_size"], (1, 17)))


def test_attention_is_causal():
    torch.manual_seed(0)
    model = SarthLLM(SMALL).eval()
    ids = torch.randint(0, SMALL["vocab_size"], (1, 10))
    changed = ids.clone()
    changed[0, -1] = (changed[0, -1] + 1) % SMALL["vocab_size"]
    with torch.no_grad():
        first, second = model(ids), model(changed)
    assert torch.allclose(first[0, :-1], second[0, :-1])
    assert not torch.allclose(first[0, -1], second[0, -1])


def test_layernorm_matches_pytorch():
    torch.manual_seed(0)
    ours, reference = LayerNorm(32), nn.LayerNorm(32)
    with torch.no_grad():
        reference.weight.copy_(ours.weight)
        reference.bias.copy_(ours.bias)
    x = torch.randn(4, 7, 32) * 50
    assert torch.allclose(ours(x), reference(x), atol=1e-6)


def test_gelu_is_tanh_approximation():
    x = torch.linspace(-6, 6, 101)
    assert torch.allclose(GELU()(x), nn.GELU(approximate="tanh")(x), atol=1e-6)


def test_residual_and_feedforward_shapes():
    x = torch.randn(2, 4, 32)
    assert Residual(nn.Linear(32, 32))(x).shape == x.shape
    ff = FeedForward(32)
    assert ff(x).shape == x.shape
    assert sum(p.numel() for p in ff.parameters()) == 32 * 128 + 128 + 128 * 32 + 32


def test_attention_parameter_count_and_head_split():
    mha = MultiHeadAttention(768, 12, 0.0, qkv_bias=True)
    assert mha.head_dim == 64
    assert sum(p.numel() for p in mha.parameters()) == 2_362_368
    assert MultiHeadAttention._merge_heads(mha, mha._split_heads(torch.randn(2, 5, 768))).shape == (
        2,
        5,
        768,
    )
    with pytest.raises(ValueError):
        MultiHeadAttention(100, 12, 0.0)


def test_attention_dropout_is_eval_deterministic():
    torch.manual_seed(0)
    mha = MultiHeadAttention(32, 4, 0.5, qkv_bias=True)
    x = torch.randn(2, 6, 32)
    mha.train()
    assert not torch.allclose(mha(x), mha(x))
    mha.eval()
    assert torch.allclose(mha(x), mha(x))


def test_lr_schedule_warmup_and_decay():
    from sarthllm.train.optim import get_lr

    assert get_lr(0, 1e-3, 1e-4, 10, 100) == pytest.approx(1e-4)
    assert get_lr(5, 1e-3, 1e-4, 10, 100) == pytest.approx(6e-4)
    assert get_lr(100, 1e-3, 1e-4, 10, 100) == pytest.approx(1e-4)
    assert math.isclose(get_lr(55, 1e-3, 1e-4, 10, 100), 5.5e-4, rel_tol=1e-6)
