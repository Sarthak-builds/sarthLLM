# Evaluates the trained base model: held-out test loss and HellaSwag. Writes the results to a JSON file.
import argparse
import json
import math
from pathlib import Path

import torch
import yaml
from torch.utils.data import Subset

from sarthllm.data.dataset import Sarthllm_Dataset, create_dataloader, train_test_split
from sarthllm.data.shards import TokenShards
from sarthllm.eval.hellaswag import evaluate_hellaswag, load_examples
from sarthllm.model.load import load_checkpoint_file, load_model
from sarthllm.train.loss import calc_loss_loader

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_CONFIG = REPO_ROOT / "configs" / "train.yaml"


def subset_label(max_windows):
    return f"first_{max_windows}_windows" if max_windows else "full_test_split"


def test_loss(model, tc, device, max_windows, batch_size):
    """Loss on the held-out test split: its first max_windows windows (0 = the whole split)."""
    shards = TokenShards(tc["data_dir"], max_tokens=tc["max_tokens"])
    dataset = Sarthllm_Dataset(shards, max_length=model.context_length)
    _, test_ds = train_test_split(
        dataset, tc["test_ratio"], tc["seed"]
    )  # windows training never saw
    num_windows = min(max_windows, len(test_ds)) if max_windows else len(test_ds)
    loader = create_dataloader(Subset(test_ds, range(num_windows)), batch_size, shuffle=False)
    return calc_loss_loader(loader, model, device), num_windows


def load_weights(tc, device, weights):
    if weights:
        return load_checkpoint_file(weights, device)
    return load_model(tc["hf_runs_repo"], device)


def main(
    test_windows,
    hellaswag_limit,
    batch_size,
    output,
    weights=None,
    train_config=DEFAULT_TRAIN_CONFIG,
):
    """test_windows: list of subset sizes, each evaluated and reported (0 = whole test split)."""
    tc = yaml.safe_load(Path(train_config).read_text())
    if not Path(tc["data_dir"]).is_absolute():
        tc["data_dir"] = str(REPO_ROOT / tc["data_dir"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_weights(tc, device, weights)

    subsets = []
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
        for max_windows in test_windows:
            loss, num_windows = test_loss(model, tc, device, max_windows, batch_size)
            label = subset_label(max_windows)
            print(
                f"test loss [{label}] {loss:.3f} | perplexity {math.exp(loss):.1f} | "
                f"{num_windows} windows"
            )
            subsets.append(
                {
                    "subset": label,
                    "test_loss": loss,
                    "perplexity": math.exp(loss),
                    "test_windows": num_windows,
                }
            )
        examples = load_examples(
            REPO_ROOT / "artifacts/eval/hellaswag_val.jsonl", hellaswag_limit or None
        )
        hellaswag = evaluate_hellaswag(model, examples, device)

    n = hellaswag["n_examples"]
    p, p_bytes = hellaswag["acc_norm_token"], hellaswag["acc_norm_bytes"]
    stderr = math.sqrt(p * (1 - p) / n)
    stderr_bytes = math.sqrt(p_bytes * (1 - p_bytes) / n)
    print(
        f"HellaSwag acc {hellaswag['acc']:.3f} | acc_norm_token {p:.3f} (+/- {stderr:.3f}) | "
        f"acc_norm_bytes {p_bytes:.3f} (+/- {stderr_bytes:.3f}) | {n} examples | random = 0.250"
    )

    first = subsets[0]  # top-level test_* keys stay as before and describe the first subset
    results = {
        "test_loss": first["test_loss"],
        "perplexity": first["perplexity"],
        "test_windows": first["test_windows"],
        "test_subset": first["subset"],
        "test_subsets": subsets,
        "hellaswag_acc": hellaswag["acc"],
        "hellaswag_acc_norm": p,
        "hellaswag_acc_norm_token": p,
        "hellaswag_acc_norm_bytes": p_bytes,
        "hellaswag_stderr": stderr,
        "hellaswag_stderr_bytes": stderr_bytes,
        "hellaswag_examples": n,
        "device": device,
        "weights": weights or "hf:" + tc["hf_runs_repo"],
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(results, indent=2))
    print(f"saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test-windows",
        type=int,
        nargs="+",
        default=[200],
        help="test-loss subset size(s), one report each; 0 = the whole test split "
        "(e.g. --test-windows 200 0)",
    )
    parser.add_argument(
        "--train-config",
        default=str(DEFAULT_TRAIN_CONFIG),
        help="train.yaml (default: configs/train.yaml at the repo root)",
    )
    parser.add_argument("--hellaswag-limit", type=int, default=500, help="0 = all 10,042 examples")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--output", default=str(REPO_ROOT / "artifacts" / "eval" / "base_results.json")
    )
    parser.add_argument(
        "--weights", default=None, help="local checkpoint path (default: best.pt from the Hub)"
    )
    args = parser.parse_args()
    main(
        args.test_windows,
        args.hellaswag_limit,
        args.batch_size,
        args.output,
        args.weights,
        args.train_config,
    )
