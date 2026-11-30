# Evaluates the SarthLLM cleanup model: exact match, CER, over-editing, number preservation and rule baselines.
import argparse
import json
from pathlib import Path

import torch
import yaml

from sarthllm.data.tokenizer import EOT_ID, decode, encode
from sarthllm.model.config import cfg
from sarthllm.model.generate import generate
from sarthllm.model.llm import SarthLLM
from sarthllm.sft.format import build_prompt
from sarthllm.sft.metrics import evaluate_rows


def load_weights(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = SarthLLM(cfg)
    model.load_state_dict(checkpoint["model"])
    print(f"loaded {path} from step {checkpoint.get('step')}")
    return model.to(device).eval()


def greedy_clean(model, instruction, text, device, max_length):
    prompt = build_prompt(instruction, text)
    input_ids = torch.tensor([encode(prompt)], device=device)
    budget = min(max_length - input_ids.shape[1], int(input_ids.shape[1] * 0.3) + 40)
    budget = max(8, budget)
    output = generate(model, input_ids, budget, temperature=0.0, eos_id=EOT_ID)
    new_ids = output[0, input_ids.shape[1]:].tolist()
    saw_eos = EOT_ID in new_ids
    if saw_eos:
        new_ids = new_ids[: new_ids.index(EOT_ID)]
    return decode(new_ids).strip(), saw_eos


def main(config_path, data_path, limit, output, weights):
    config = yaml.safe_load(Path(config_path).read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = weights or config["train"].get("weights", "artifacts/runs/sft/best.pt")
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

    predictions, flags = [], []
    for index, row in enumerate(rows, 1):
        prediction, saw_eos = greedy_clean(
            model, row["instruction"], row["input"], device, cfg["context_length"]
        )
        predictions.append(prediction)
        flags.append(saw_eos)
        if index % 20 == 0:
            print(f"  {index}/{len(rows)}")

    results = evaluate_rows(rows, predictions, flags)
    results["n"] = len(rows)
    results["weights"] = weights
    results["device"] = device
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(results, indent=2))
    examples = [
        {"task": row["task"], "input": row["input"], "target": row["output"],
         "prediction": prediction, "saw_eos": flag}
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
    parser.add_argument("--weights", default=None, help="SFT checkpoint (default: train.base_weights)")
    args = parser.parse_args()
    main(args.config, args.data, args.limit, args.output, args.weights)
