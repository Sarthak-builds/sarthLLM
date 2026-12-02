# Generates text from the trained base model so you can see what it learned.
import argparse
import json
from pathlib import Path

import torch
import yaml

from sarthllm.model.generate import generate_text
from sarthllm.model.load import load_checkpoint_file, load_model

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS = [
    "The capital of France is",
    "Photosynthesis is the process by which",
    "In 1969, the first humans",
    "To make a good cup of tea, you should",
    "The main difference between a virus and a bacterium is",
]


def load_any(weights, repo, device):
    if weights:
        return load_checkpoint_file(weights, device)
    return load_model(repo, device)


def main(
    prompt,
    max_new_tokens,
    temperature,
    top_k,
    seed,
    weights=None,
    output=None,
    train_config=REPO_ROOT / "configs" / "train.yaml",
    repetition_penalty=1.0,
):
    tc = yaml.safe_load(Path(train_config).read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_any(weights, tc["hf_runs_repo"], device)
    torch.manual_seed(seed)
    results = []
    for text in [prompt] if prompt else PROMPTS:
        print(f"\nPROMPT: {text}")
        greedy = generate_text(
            model, text, max_new_tokens, temperature=0.0, repetition_penalty=repetition_penalty
        )
        sampled = generate_text(
            model, text, max_new_tokens, temperature, top_k, repetition_penalty=repetition_penalty
        )
        print("greedy :", greedy)
        print("sampled:", sampled)
        results.append({"prompt": text, "greedy": greedy, "sampled": sampled})
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(
            json.dumps(
                {
                    "weights": weights or "hf:" + tc["hf_runs_repo"],
                    "temperature": temperature,
                    "top_k": top_k,
                    "seed": seed,
                    "samples": results,
                },
                indent=2,
            )
        )
        print(f"saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default=None, help="one prompt instead of the built-in list")
    parser.add_argument("--max-new-tokens", type=int, default=60)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2104)
    parser.add_argument("--weights", default=None, help="local checkpoint path")
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="> 1 discourages repeated tokens (1.0 = off)",
    )
    parser.add_argument("--train-config", default=str(REPO_ROOT / "configs" / "train.yaml"))
    parser.add_argument("--output", default=None, help="write the samples to this JSON file")
    args = parser.parse_args()
    main(
        args.prompt,
        args.max_new_tokens,
        args.temperature,
        args.top_k,
        args.seed,
        args.weights,
        args.output,
        args.train_config,
        args.repetition_penalty,
    )
