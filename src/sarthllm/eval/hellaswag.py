# HellaSwag evaluation: pick the most likely ending for each example (random guessing = 25%).
import json
from pathlib import Path

import torch

from sarthllm.data.tokenizer import encode

HELLASWAG_REPO = "Rowan/hellaswag"
HELLASWAG_PARQUET = "data/validation-00000-of-00001.parquet"


def _download_examples(path):
    """Fetches the official validation split from the Hugging Face dataset and caches it as JSONL."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    parquet = hf_hub_download(HELLASWAG_REPO, HELLASWAG_PARQUET, repo_type="dataset")
    rows = pq.read_table(parquet).to_pylist()
    examples = [
        {
            "ctx": row["ctx"],
            "endings": row["endings"],
            "label": int(row["label"]),
            "activity_label": row["activity_label"],
            "source_id": row["source_id"],
        }
        for row in rows
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(example, ensure_ascii=False) + "\n" for example in examples)
    return examples


def load_examples(path, limit=None):
    path = Path(path)
    if path.exists():
        with open(path, encoding="utf-8") as f:
            examples = [json.loads(line) for line in f]
    else:
        examples = _download_examples(path)
    return examples[:limit] if limit else examples


@torch.no_grad()
def score_endings(model, example, device):
    # one row per ending: context + ending, right-padded (padding cannot affect earlier tokens)
    context_ids = encode(example["ctx"])
    ending_ids_list = [encode(" " + ending) for ending in example["endings"]]
    sequences = [context_ids + ending_ids for ending_ids in ending_ids_list]
    input_ids = torch.zeros(len(sequences), max(len(s) for s in sequences), dtype=torch.long)
    for row, sequence in enumerate(sequences):
        input_ids[row, : len(sequence)] = torch.tensor(sequence)

    log_probs = torch.log_softmax(model(input_ids.to(device)).float(), dim=-1)  # [4, tokens, vocab]
    total_scores, mean_scores = [], []
    start = len(context_ids)
    for row, ending_ids in enumerate(ending_ids_list):
        positions = torch.arange(
            start - 1, start - 1 + len(ending_ids), device=device
        )  # position t predicts token t+1
        targets = torch.tensor(ending_ids, device=device)
        token_log_probs = log_probs[row, positions, targets]
        total_scores.append(token_log_probs.sum().item())
        mean_scores.append(token_log_probs.mean().item())  # per-token average: fair to long endings
    return total_scores, mean_scores


def evaluate_hellaswag(model, examples, device):
    """Three scorings per example (random guessing = 25%):

    acc             - highest total log-likelihood of the ending
    acc_norm_token  - highest per-token mean log-likelihood (this repo's original "acc_norm")
    acc_norm_bytes  - total log-likelihood / UTF-8 bytes of the ending: the standard lm-eval
                      style acc_norm, comparable with published numbers
    "acc_norm" is kept as an alias of acc_norm_token so old results files stay comparable.
    """
    correct = correct_token = correct_bytes = 0
    for example in examples:
        total_scores, mean_scores = score_endings(model, example, device)
        byte_lengths = [len((" " + ending).encode("utf-8")) for ending in example["endings"]]
        byte_scores = [total / length for total, length in zip(total_scores, byte_lengths)]
        label = int(example["label"])
        correct += int(max(range(4), key=total_scores.__getitem__) == label)
        correct_token += int(max(range(4), key=mean_scores.__getitem__) == label)
        correct_bytes += int(max(range(4), key=byte_scores.__getitem__) == label)
    n = len(examples)
    return {
        "acc": correct / n,
        "acc_norm": correct_token / n,
        "acc_norm_token": correct_token / n,
        "acc_norm_bytes": correct_bytes / n,
        "n_examples": n,
    }
