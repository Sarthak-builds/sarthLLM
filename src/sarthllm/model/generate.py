import torch

from sarthllm.data.tokenizer import EOT_ID, decode, encode


def _apply_repetition_penalty(logits, seen_ids, penalty):
    """CTRL-style: tokens already in the row get less likely (logit / penalty or logit * penalty)."""
    scores = logits.gather(1, seen_ids)
    scores = torch.where(scores > 0, scores / penalty, scores * penalty)
    return logits.scatter(1, seen_ids, scores)


def _pick_next(logits, input_ids, temperature, top_k, repetition_penalty):
    if repetition_penalty != 1.0:
        logits = _apply_repetition_penalty(logits, input_ids, repetition_penalty)
    if top_k is not None:
        top_scores, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
        logits = logits.masked_fill(logits < top_scores[:, -1:], float("-inf"))
    if temperature > 0.0:
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, num_samples=1)
    return torch.argmax(logits, dim=-1, keepdim=True)


@torch.no_grad()
def generate(
    model,
    input_ids,
    max_new_tokens,
    temperature=0.0,
    top_k=None,
    eos_id=None,
    repetition_penalty=1.0,
    use_cache=True,
):
    """Appends up to max_new_tokens tokens to every row of input_ids.

    eos_id: a row stops at its first eos (the eos is kept, later positions are padded with eos, so callers trim at the
        first eos; this differs from the old code, which dropped the final eos);
        the loop ends early once every row has stopped.
    repetition_penalty: > 1 discourages tokens already in the row (1.0 = off).
    use_cache: reuse attention keys/values (same output, much faster). Only used while prompt +
        new tokens fit in the context window; otherwise the sliding-window recompute path runs,
        because cached positions cannot slide.
    """
    was_training = model.training
    model.eval()
    cached = use_cache and input_ids.shape[1] + max_new_tokens <= model.context_length
    finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
    past_kv, step_input = None, input_ids
    for _ in range(max_new_tokens):
        if cached:
            logits, past_kv = model(step_input, past_kv=past_kv, use_cache=True)
        else:
            logits = model(input_ids[:, -model.context_length :])
        next_id = _pick_next(logits[:, -1, :], input_ids, temperature, top_k, repetition_penalty)

        if eos_id is not None:
            next_id = torch.where(finished.unsqueeze(1), torch.full_like(next_id, eos_id), next_id)
            finished = finished | (next_id.squeeze(1) == eos_id)
        input_ids = torch.cat([input_ids, next_id], dim=1)
        step_input = next_id
        if eos_id is not None and finished.all():
            break

    model.train(was_training)
    return input_ids


def generate_text(
    model, prompt, max_new_tokens=50, temperature=0.8, top_k=50, repetition_penalty=1.0
):
    device = next(model.parameters()).device
    input_ids = torch.tensor([encode(prompt)], device=device)
    output_ids = generate(
        model,
        input_ids,
        max_new_tokens,
        temperature,
        top_k,
        eos_id=EOT_ID,
        repetition_penalty=repetition_penalty,
    )
    prompt_len = input_ids.shape[1]
    tokens = output_ids[0].tolist()
    if EOT_ID in tokens[prompt_len:]:
        tokens = tokens[: prompt_len + tokens[prompt_len:].index(EOT_ID)]
    return decode(tokens)
