# Greedy decoding for the cleanup task: one example at a time, or batched with identical results.
import torch

from sarthllm.data.tokenizer import EOT_ID, decode, encode
from sarthllm.model.generate import generate
from sarthllm.sft.format import build_prompt


def decode_budget(prompt_len, max_length):
    """New tokens allowed for a prompt, never past the context window.

    The response is an edited copy of the input, which is part of the prompt, so the budget must be
    at least the prompt length (plus headroom for added punctuation). A tighter cap truncated long
    outputs before the end-of-text token and counted correct outputs as failures.
    """
    return max(0, min(max_length - prompt_len, int(prompt_len * 1.2) + 40))


@torch.no_grad()
def greedy_clean(model, instruction, text, device, max_length):
    """Reference path: returns (cleaned text, saw_eos). Stops at the end-of-text token."""
    was_training = model.training
    model.eval()
    prompt_ids = encode(build_prompt(instruction, text))
    ids = torch.tensor([prompt_ids], device=device)
    saw_eos = False
    for _ in range(decode_budget(len(prompt_ids), max_length)):
        next_id = model(ids)[0, -1].argmax()
        if next_id.item() == EOT_ID:
            saw_eos = True
            break
        ids = torch.cat([ids, next_id.view(1, 1)], dim=1)
    model.train(was_training)
    return decode(ids[0, len(prompt_ids) :].tolist()).strip(), saw_eos


@torch.no_grad()
def greedy_clean_cached(model, instruction, text, device, max_length):
    """Same result as `greedy_clean`, but reuses attention keys/values: one forward over the prompt, then
    one cheap step per new token. Much faster on CPU for long outputs."""
    prompt_ids = encode(build_prompt(instruction, text))
    ids = torch.tensor([prompt_ids], device=device)
    budget = decode_budget(len(prompt_ids), max_length)
    output = generate(model, ids, budget, temperature=0.0, eos_id=EOT_ID)
    new_ids = output[0, len(prompt_ids) :].tolist()
    saw_eos = EOT_ID in new_ids
    if saw_eos:
        new_ids = new_ids[: new_ids.index(EOT_ID)]
    return decode(new_ids).strip(), saw_eos


@torch.no_grad()
def greedy_clean_batch(model, items, device, max_length, batch_size=16):
    """Greedy-decodes (instruction, text) pairs in padded batches; same output as `greedy_clean`.

    The model is causal, so right padding cannot leak into earlier positions: each row reads its
    next-token logits at its own last real position and writes the new token right after it.
    Rows are length-sorted to waste little padding; results come back in the input order.
    """
    was_training = model.training
    model.eval()
    prompts = [encode(build_prompt(instruction, text)) for instruction, text in items]
    results = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(prompts[i]))
    for start in range(0, len(order), batch_size):
        group = order[start : start + batch_size]
        prompt_lens = torch.tensor([len(prompts[i]) for i in group], device=device)
        budgets = torch.tensor(
            [decode_budget(len(prompts[i]), max_length) for i in group], device=device
        )
        buffer = torch.zeros(
            (len(group), int((prompt_lens + budgets).max())), dtype=torch.long, device=device
        )
        for row, i in enumerate(group):
            buffer[row, : len(prompts[i])] = torch.tensor(prompts[i], device=device)
        lengths = prompt_lens.clone()
        active = budgets > 0
        saw_eos = torch.zeros_like(active)
        rows = torch.arange(len(group), device=device)
        for _ in range(int(budgets.max())):
            if not active.any():
                break
            logits = model(buffer[:, : int(lengths.max())])
            next_ids = logits[rows, lengths - 1].argmax(dim=-1)
            stop = active & (next_ids == EOT_ID)
            write = active & ~stop
            buffer[rows[write], lengths[write]] = next_ids[write]
            lengths = lengths + write.long()
            saw_eos |= stop
            active = write & (lengths - prompt_lens < budgets)
        for row, i in enumerate(group):
            new_ids = buffer[row, prompt_lens[row] : lengths[row]].tolist()
            results[i] = (decode(new_ids).strip(), bool(saw_eos[row]))
    model.train(was_training)
    return results
