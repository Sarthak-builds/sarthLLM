# Generates text from the trained base model so you can see what it learned.
import argparse
import json
from pathlib import Path

import torch
import yaml

from sarthllm.model.generate import generate_text
from sarthllm.model.load import load_model

PROMPTS = [
    "The capital of France is",
    "Photosynthesis is the process by which",
    "In 1969, the first humans",
    "To make a good cup of tea, you should",
    "The main difference between a virus and a bacterium is",
]


def load_any(weights, repo, device):
    if weights:
        from sarthllm.model.config import cfg
        from sarthllm.model.llm import SarthLLM
        checkpoint = torch.load(weights, map_location=device, weights_only=True)
        model = SarthLLM(cfg)
        model.load_state_dict(checkpoint["model"])
        print(f"loaded {weights} from step {checkpoint.get('step')}")
        return model.to(device).eval()
    return load_model(repo, device)


def main(prompt, max_new_tokens, temperature, top_k, seed, weights=None, output=None):
    tc = yaml.safe_load(Path("configs/train.yaml").read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_any(weights, tc["hf_runs_repo"], device)
    torch.manual_seed(seed)
    results = []
    for text in [prompt] if prompt else PROMPTS:
        print(f"\nPROMPT: {text}")
        greedy = generate_text(model, text, max_new_tokens, temperature=0.0)
        sampled = generate_text(model, text, max_new_tokens, temperature, top_k)
        print("greedy :", greedy)
        print("sampled:", sampled)
        results.append({"prompt": text, "greedy": greedy, "sampled": sampled})
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps(
            {"weights": weights or "hf:" + tc["hf_runs_repo"], "temperature": temperature,
             "top_k": top_k, "seed": seed, "samples": results}, indent=2))
        print(f"saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default=None, help="one prompt instead of the built-in list")
    parser.add_argument("--max-new-tokens", type=int, default=60)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2104)
    parser.add_argument("--weights", default=None, help="local checkpoint path")
    parser.add_argument("--output", default=None, help="write the samples to this JSON file")
    args = parser.parse_args()
    main(args.prompt, args.max_new_tokens, args.temperature, args.top_k, args.seed,
         args.weights, args.output)