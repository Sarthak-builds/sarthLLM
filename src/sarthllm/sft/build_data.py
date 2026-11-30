# Builds the SFT JSONL splits from the pretraining shards, using the seeded noise functions.
import argparse
import json
import random
import re
from pathlib import Path

import yaml

from sarthllm.data.dataset import Sarthllm_Dataset, train_test_split
from sarthllm.data.shards import TokenShards
from sarthllm.data.tokenizer import decode
from sarthllm.model.config import cfg
from sarthllm.sft.noise import corrupt

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
TASKS = ["punctuation", "typos", "spacing", "combined"]
ODD_CHARS = set("\u200b\u00a0\ufffd")


def clean_text(text):
    return " ".join(text.replace("\r", " ").replace("\n", " ").split())


def chunk_text(text, min_words, max_words):
    chunks, current = [], []
    for sentence in SENTENCE_SPLIT.split(text):
        words = sentence.split()
        if not words:
            continue
        if len(current) + len(words) > max_words and len(current) >= min_words:
            chunks.append(" ".join(current))
            current = []
        current.extend(words)
        if len(current) >= max_words:
            chunks.append(" ".join(current))
            current = []
    if len(current) >= min_words:
        chunks.append(" ".join(current))
    return chunks


def collect_chunks(shards, indices, rng, min_words, max_words, needed, max_windows):
    """Decodes random windows and cuts them into sentence-aligned clean chunks."""
    chunks, seen = [], set()
    if not indices:
        return chunks
    order = list(indices)
    rng.shuffle(order)
    for window in order[:max_windows]:
        start = window * cfg["context_length"]
        token_ids = shards.read(start, start + cfg["context_length"]).tolist()
        text = clean_text(decode(token_ids))
        if "<|endoftext|>" in text or any(char in ODD_CHARS for char in text):
            continue
        for chunk in chunk_text(text, min_words, max_words):
            key = chunk.lower()
            if key in seen or any(char in ODD_CHARS for char in chunk):
                continue
            seen.add(key)
            chunks.append(chunk)
            if len(chunks) >= needed:
                return chunks
    return chunks


def make_example(task, instruction, chunk, rng, noise_cfg, seed):
    if task == "identity":
        return {"task": task, "instruction": instruction, "input": chunk,
                "output": chunk, "noise": {}, "seed": seed}
    result = corrupt(chunk, task, rng, noise_cfg)
    if result is None:
        return None
    corrupted, params = result
    return {"task": task, "instruction": instruction, "input": corrupted,
            "output": chunk, "noise": params, "seed": seed}


def generate_examples(count, task_weights, chunks, instructions, noise_cfg, rng, split):
    examples = []
    tasks = list(task_weights)
    weights = [task_weights[task] for task in tasks]
    attempts = 0
    while len(examples) < count:
        attempts += 1
        if attempts > count * 50:
            raise RuntimeError("could not generate enough changed examples; check the noise settings")
        task = rng.choices(tasks, weights=weights)[0]
        instruction_key = "combined" if task == "identity" else task
        instruction = rng.choice(instructions[instruction_key])
        chunk = rng.choice(chunks)
        seed = rng.randrange(2**31)
        example = make_example(task, instruction, chunk, random.Random(seed), noise_cfg, seed)
        if example is not None:
            example["split"] = split
            examples.append(example)
    return examples


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    return len(rows)


def main(config_path, overrides):
    config = yaml.safe_load(Path(config_path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        if key not in config["sizes"]:
            raise SystemExit(f"unknown size override '{key}'")
        config["sizes"][key] = int(value)

    source = config["source"]
    sizes = config["sizes"]
    rng = random.Random(config["seed"])
    out_dir = Path(config.get("output_dir", "artifacts/sft"))
    out_dir.mkdir(parents=True, exist_ok=True)

    shards = TokenShards(source["data_dir"], max_tokens=source["max_tokens"])
    dataset = Sarthllm_Dataset(shards, max_length=cfg["context_length"])
    train_ds, test_ds = train_test_split(dataset, source["test_ratio"], source["split_seed"])

    train_needed = max(sizes["train"], sizes["val"])
    train_chunks = collect_chunks(
        shards, list(train_ds.indices), rng, source["chunk_min_words"],
        source["chunk_max_words"], train_needed, max_windows=20000,
    )
    test_needed = sizes["test_per_task"] * len(TASKS) + sizes["test_identity"]
    test_chunks = collect_chunks(
        shards, list(test_ds.indices), rng, source["chunk_min_words"],
        source["chunk_max_words"], test_needed, max_windows=20000,
    )
    if not train_chunks or not test_chunks:
        raise SystemExit("no usable chunks found in the shard data")

    train_rows = generate_examples(
        sizes["train"], config["mix"], train_chunks, config["instructions"],
        config["noise"], rng, "train",
    )
    val_rows = generate_examples(
        sizes["val"], config["mix"], train_chunks, config["instructions"],
        config["noise"], rng, "val",
    )
    test_rows = []
    for task in TASKS:
        test_rows += generate_examples(
            sizes["test_per_task"], {task: 1.0}, test_chunks, config["instructions"],
            config["noise"], rng, f"test/{task}",
        )
    test_rows += generate_examples(
        sizes["test_identity"], {"identity": 1.0}, test_chunks, config["instructions"],
        config["noise"], rng, "test/identity",
    )

    counts = {
        "train": write_jsonl(out_dir / "train.jsonl", train_rows),
        "val": write_jsonl(out_dir / "val.jsonl", val_rows),
        "test": write_jsonl(out_dir / "test.jsonl", test_rows),
    }
    meta = {
        "source": source, "sizes": sizes, "mix": config["mix"],
        "counts": counts, "train_chunks": len(train_chunks),
        "test_chunks": len(test_chunks), "seed": config["seed"],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {counts} to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sft.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    main(args.config, args.set)
