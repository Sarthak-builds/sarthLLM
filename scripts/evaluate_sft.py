# Evaluates the SarthLLM cleanup model: exact match, CER, over-editing, number preservation and rule baselines.
import argparse
import json
from pathlib import Path

import torch
import yaml

from sarthllm.model.config import cfg
from sarthllm.model.llm import SarthLLM
from sarthllm.sft.decode import greedy_clean_batch, greedy_clean_cached
from sarthllm.sft.metrics import evaluate_rows, guard_edit


def load_weights(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = SarthLLM(checkpoint.get("model_cfg", cfg))
    model.load_state_dict(checkpoint["model"])
    print(f"loaded {path} from step {checkpoint.get('step')}")
    return model.to(device).eval()


def main(config_path, data_path, limit, output, weights, batch_size=16, cached=False):
    if batch_size < 1:
        raise SystemExit("--batch-size must be at least 1")
    config = yaml.safe_load(Path(config_path).read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # default: <train.out_dir>/best.pt, i.e. the checkpoint the SFT run writes
    weights = weights or str(Path(config["train"].get("out_dir", "artifacts/runs/sft")) / "best.pt")
    model = load_weights(weights, device)
    with open(data_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if limit:
        by_task = {}
        selected = []
        for row in rows:
            if by_task.get(row["task"], 0) < limit:
                by_task[row["task"]] = by_task.get(row["task"], 0) + 1
                selected.append(row)
        rows = selected

    items = [(row["instruction"], row["input"]) for row in rows]
    if cached:  # one example at a time with a KV cache: far faster on CPU than padded batches
        outputs = [
            greedy_clean_cached(model, instruction, text, device, model.context_length)
            for instruction, text in items
        ]
    else:
        outputs = greedy_clean_batch(
            model, items, device, model.context_length, batch_size=batch_size
        )
    predictions = [prediction for prediction, _ in outputs]
    flags = [saw_eos for _, saw_eos in outputs]

    results = evaluate_rows(rows, predictions, flags)
    # what the playground returns: a draft that looks unreliable is replaced by the unchanged input
    guarded = [
        guard_edit(row["input"], prediction, flag)
        for row, prediction, flag in zip(rows, predictions, flags, strict=True)
    ]
    results["model_guarded"] = evaluate_rows(rows, [text for text, _ in guarded], flags)["model"]
    results["guarded_share"] = sum(was_guarded for _, was_guarded in guarded) / len(guarded)
    results["n"] = len(rows)
    results["weights"] = weights
    results["device"] = device
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(results, indent=2))
    examples = [
        {
            "task": row["task"],
            "input": row["input"],
            "target": row["output"],
            "prediction": prediction,
            "saw_eos": flag,
        }
        for row, prediction, flag in zip(rows[:30], predictions[:30], flags[:30])
    ]
    Path(output).with_name("sft_examples.json").write_text(json.dumps(examples, indent=2))
    print(json.dumps(results["model"], indent=2))
    print(f"saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sft.yaml")
    parser.add_argument("--data", default="artifacts/sft/test.jsonl")
    parser.add_argument("--limit", type=int, default=50, help="examples per task; 0 = all")
    parser.add_argument("--output", default="artifacts/eval/sft_results.json")
    parser.add_argument(
        "--weights",
        default=None,
        help="SFT checkpoint (default: <train.out_dir>/best.pt from the config)",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="examples decoded at once")
    parser.add_argument(
        "--cached",
        action="store_true",
        help="decode with a KV cache, one example at a time (fast on CPU)",
    )
    args = parser.parse_args()
    main(
        args.config, args.data, args.limit, args.output, args.weights, args.batch_size, args.cached
    )
