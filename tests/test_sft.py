import random

import pytest

from sarthllm.data.tokenizer import EOT_ID, decode, encode
from sarthllm.sft.format import build_prompt, encode_example
from sarthllm.sft.metrics import (
    char_error_rate,
    digits,
    evaluate_rows,
    has_repetition_loop,
    levenshtein,
    rule_based_fix,
    summarize,
)
from sarthllm.sft.noise import corrupt


def test_prompt_contains_all_sections():
    prompt = build_prompt("Fix it.", "helo world")
    assert "### Instruction:\nFix it." in prompt
    assert "### Input:\nhelo world" in prompt
    assert prompt.endswith("### Response:\n")


def test_loss_mask_only_covers_response():
    instruction, source, target = "Fix it.", "helo world", "hello world"
    input_ids, labels = encode_example(instruction, source, target)
    prompt_len = len(encode(build_prompt(instruction, source)))
    assert len(input_ids) == len(labels)
    assert labels[: prompt_len - 1] == [-100] * (prompt_len - 1)
    assert labels[prompt_len - 1 :] == encode(target) + [EOT_ID]
    # the unmasked labels are exactly the shifted continuation
    full = encode(build_prompt(instruction, source)) + encode(target) + [EOT_ID]
    unmasked = [i for i, label in enumerate(labels) if label != -100]
    assert [full[i + 1] for i in unmasked] == [labels[i] for i in unmasked]
    assert decode(labels[prompt_len - 1 : -1]) == target


def test_encode_example_rejects_long_sequences():
    assert encode_example("x", "y", "z" * 5000, max_length=1024) is None


NOISE_CONFIG = {
    "punctuation": {"variants": {"lower_only": 0.2, "punct_only": 0.3, "both": 0.5}},
    "typos": {
        "rate": [0.01, 0.08],
        "ops": {
            "swap": 0.25,
            "delete": 0.25,
            "insert": 0.15,
            "substitute": 0.25,
            "duplicate": 0.10,
        },
    },
    "spacing": {
        "strength": [0.05, 0.30],
        "ops": {
            "merge": 0.35,
            "split": 0.25,
            "double_space": 0.15,
            "line_break": 0.15,
            "hyphen_break": 0.10,
        },
    },
    "combined": {"num_ops": [2, 3]},
}


def test_noise_is_seeded_and_changes_text():
    text = "The quick brown fox jumps over the lazy dog, and it runs far away."
    first = corrupt(text, "combined", random.Random(3), NOISE_CONFIG)
    second = corrupt(text, "combined", random.Random(3), NOISE_CONFIG)
    assert first == second
    assert first is not None and first[0] != text


def test_noise_preserves_digits():
    text = "In 1969 the price was 3.14 dollars and 1,000 people came at 10:30."
    for task in ("punctuation", "typos", "spacing", "combined"):
        for seed in range(20):
            result = corrupt(text, task, random.Random(seed), NOISE_CONFIG)
            if result is not None:
                assert digits(result[0]) == digits(text)


def test_identity_is_unchanged():
    text = "A clean sentence."
    assert corrupt(text, "identity", random.Random(0), NOISE_CONFIG) == (text, {})


def test_levenshtein_and_cer():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert char_error_rate("abc", "abc") == 0
    assert char_error_rate("abd", "abc") == pytest.approx(1 / 3)


def test_failure_detection():
    assert has_repetition_loop("a b c a b c a b c")
    assert not has_repetition_loop("the cat sat on the mat")
    assert (
        summarize(
            [
                {
                    "prediction": "x",
                    "reference": "y",
                    "source": "y",
                    "task": "typos",
                    "saw_eos": False,
                }
            ]
        )["failure_rate"]
        == 1.0
    )


def test_rule_based_spacing_fix():
    assert rule_based_fix("spacing", "hello   world\n\nagain") == "hello world again"
    assert rule_based_fix("spacing", "split-\nword") == "splitword"
    assert rule_based_fix("typos", "teh cat") == "teh cat"


def test_evaluate_rows_has_baselines():
    rows = [
        {"task": "identity", "input": "clean text", "output": "clean text"},
        {"task": "spacing", "input": "clean  text", "output": "clean text"},
    ]
    predictions = ["clean text", "clean text"]
    results = evaluate_rows(rows, predictions)
    assert results["model"]["exact_match"] == 1.0
    assert results["model"]["over_edit_rate"] == 0.0
    assert results["baseline_copy"]["exact_match"] == 0.5
    assert results["baseline_rule"]["exact_match"] == 1.0


def test_guard_edit_keeps_good_edits_and_reverts_bad_ones():
    from sarthllm.sft.metrics import guard_edit

    source = "teh cat sat on the mat"
    assert guard_edit(source, "the cat sat on the mat", True) == ("the cat sat on the mat", False)
    assert guard_edit(source, "the cat sat on the mat", False) == (source, True)  # never stopped
    assert guard_edit(source, "", True) == (source, True)
    assert guard_edit(source, "the cat the cat the cat the cat the cat", True)[1] is True
    assert guard_edit(source, "zzzzzzzzzzzzzzzzzzzzzz", True) == (
        source,
        True,
    )  # rewrote everything


def test_cached_decode_matches_the_reference_decoder():
    import torch

    from sarthllm.model.llm import SarthLLM
    from sarthllm.sft.decode import greedy_clean, greedy_clean_cached

    tiny = {
        "vocab_size": 50257,
        "context_length": 128,
        "emb_dim": 32,
        "n_heads": 4,
        "n_layers": 2,
        "drop_rate": 0.0,
        "qkv_bias": True,
    }
    torch.manual_seed(0)
    model = SarthLLM(tiny).eval()
    args = ("Fix the text.", "teh cat sat", "cpu", tiny["context_length"])
    assert greedy_clean_cached(model, *args) == greedy_clean(model, *args)
