from sarthllm.sft.decode import decode_budget


def test_budget_covers_a_full_copy_of_the_prompt():
    # the response is an edited copy of the input, so it can be as long as the prompt itself
    for prompt_len in (30, 124, 400, 800):
        assert decode_budget(prompt_len, 1024) >= min(prompt_len, 1024 - prompt_len)


def test_budget_never_passes_the_context_window():
    assert decode_budget(1000, 1024) == 24
    assert decode_budget(1024, 1024) == 0
