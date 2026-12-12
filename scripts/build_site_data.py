# Collects configs, metrics and evaluation artifacts into one JSON file for the frontend.
import json
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def read_json(path, default=None):
    path = ROOT / path
    if not path.exists():
        return default
    return json.loads(path.read_text())


def read_yaml(path):
    return yaml.safe_load((ROOT / path).read_text())


def read_metrics(path):
    path = ROOT / path
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def parameter_breakdown(cfg):
    vocab, emb = cfg["vocab_size"], cfg["emb_dim"]
    hidden = cfg["feed_forward"] if "feed_forward" in cfg else emb * 4
    token_embedding = vocab * emb
    position_embedding = cfg["context_length"] * emb
    attention = 4 * (emb * emb + emb)
    feed_forward = 2 * emb * hidden + hidden + emb
    norms = 4 * emb
    block = attention + feed_forward + norms
    total = token_embedding + position_embedding + cfg["n_layers"] * block + 2 * emb
    return {
        "token_embedding": token_embedding,
        "position_embedding": position_embedding,
        "attention_per_block": attention,
        "feed_forward_per_block": feed_forward,
        "block": block,
        "all_blocks": cfg["n_layers"] * block,
        "final_norm": 2 * emb,
        "total": total,
        "tied_savings": token_embedding,
    }


def summarize_sft_run(runs, train_cfg):
    """Headline numbers of the SFT run, derived from metrics.jsonl (never typed by hand)."""
    evals = [r for r in runs if "val_loss" in r]
    if not runs:
        return {"steps": 0, "is_full": False}
    best = min(evals, key=lambda r: r["val_loss"]) if evals else None
    steps = runs[-1]["step"]
    per_step = train_cfg.get("batch_size", 1) * train_cfg.get("grad_accum_steps", 1)
    return {
        "steps": steps,
        "examples_seen": steps * per_step,
        "first_val_loss": evals[0]["val_loss"] if evals else None,
        "final_val_loss": evals[-1]["val_loss"] if evals else None,
        "best_val_loss": best["val_loss"] if best else None,
        "best_step": best["step"] if best else None,
        "final_train_loss": runs[-1]["train_loss"],
        "is_full": steps >= 1000,
    }


def summarize_pretrain_run(metrics, cfg, start_tokens=0):
    """Headline numbers of a pretraining run, derived from its metrics.jsonl."""
    final = metrics[-1]
    evals = [r for r in metrics if "test_loss" in r]
    speeds = [r["tokens_per_sec"] for r in metrics[-50:]]
    tokens_per_sec = round(sum(speeds) / len(speeds))
    return {
        "steps": final["step"],
        "total_steps": final["step"],
        "tokens_seen": final["tokens_seen"],
        "tokens_total": start_tokens + final["tokens_seen"],
        "train_loss": final["train_loss"],
        "test_loss": final["test_loss"],
        "perplexity": math.exp(final["test_loss"]),
        "first_test_loss": evals[0]["test_loss"],
        "tokens_per_sec": tokens_per_sec,
        "hours": round(final["tokens_seen"] / tokens_per_sec / 3600, 1),
        "sessions": 2,
        "gpu": "NVIDIA Tesla T4 (16 GB)",
        "precision": "fp16 autocast + GradScaler",
        "optimizer": "AdamW, betas (0.9, 0.95), weight decay 0.1 on matrices",
        "schedule": (
            f"{cfg['warmup_steps']}-step warmup + cosine decay to 10% "
            f"(peak {cfg['peak_lr']:g}, floor {cfg['min_lr']:g})"
        ),
        "tokens_per_step": cfg["tokens_per_step"],
        "grad_accumulation": cfg["tokens_per_step"] // 1024 // cfg["micro_batch_size"],
    }


def main():
    train_cfg = read_yaml("configs/train.yaml")
    data_cfg = read_yaml("configs/data.yaml")
    sft_cfg = read_yaml("configs/sft.yaml")
    meta = read_json("artifacts/data/fineweb_edu/meta.json", {})
    metrics = read_metrics("artifacts/runs/pretrain/metrics.jsonl")
    base_results = read_json("artifacts/eval/base_results.json", {})
    samples = read_json("artifacts/eval/samples.json", {})
    sft_smoke = read_json("artifacts/eval/sft_smoke_results.json", {})
    sft_final = read_json("artifacts/eval/sft_eval_real.json", {})
    sft_meta = read_json("artifacts/sft/meta.json", {})
    cont_cfg = read_yaml("configs/train_continue.yaml")
    cont_metrics = read_metrics("artifacts/runs/pretrain2/metrics.jsonl")
    base_continued = read_json("artifacts/eval/base_results_pretrain2.json", {})
    # the current Editor is the run fine-tuned from the continued base; the first run is kept for comparison
    sft2_runs = read_metrics("artifacts/runs/sft2/metrics.jsonl")
    sft_prev_runs = read_metrics("artifacts/runs/sft/metrics.jsonl")
    sft_runs = sft2_runs or sft_prev_runs
    sft_eval_new = read_json("artifacts/eval/sft_eval_run2_n200.json", {})
    sft_eval_old = read_json("artifacts/eval/sft_eval_run1_n200.json", {})

    from sarthllm.model.config import cfg

    params = parameter_breakdown(cfg)
    eval_points = [r for r in metrics if "test_loss" in r]
    final = metrics[-1] if metrics else {}
    speeds = [r["tokens_per_sec"] for r in metrics[-50:]]

    steps = len(metrics)
    total_steps = final.get("step", 1888) if final else 1888
    max_tokens = train_cfg["max_tokens"]
    windows = (max_tokens - cfg["context_length"] - 1) // cfg["context_length"] + 1
    test_windows = int(windows * train_cfg["test_ratio"])
    sequences_per_step = train_cfg["tokens_per_step"] // cfg["context_length"]

    project = {
        "name": "SarthLLM",
        "tagline": "A 124M-parameter GPT-2-style language model built from scratch.",
        "summary": (
            "SarthLLM is a decoder-only transformer written from first principles in PyTorch: "
            "FineWeb-Edu data, tiktoken tokenizer, uint16 shards, a GPT-2 small architecture, "
            "fp16 training on a single free Kaggle T4 in two runs (about 995M tokens), resumable checkpoints, "
            "standard evaluation, "
            "and an instruction-tuning path for a text-cleanup editor."
        ),
        "links": {
            "github": "https://github.com/Sarthak-builds/sarthLLM",
            "hf_runs": "https://huggingface.co/Sarthakhq/sarthllm-runs",
            "hf_data": "https://huggingface.co/datasets/Sarthakhq/sarthllm-fineweb-edu-1b",
            "hf_sft_runs": "https://huggingface.co/Sarthakhq/sarthllm-sft-runs",
            "hf_space": "https://huggingface.co/spaces/Sarthakhq/sarthllm",
            "run_locally": "https://github.com/Sarthak-builds/sarthLLM/blob/main/docs/runbooks/docker.md",
            "live_site": "https://sarthllm.vercel.app",
            "author_github": "https://github.com/Sarthak-builds",
            "author_twitter": "https://x.com/sarthakhq",
            "author_portfolio": "https://sarthakbuilds.in",
        },
        "status": [
            {
                "stage": "Data pipeline",
                "state": "done",
                "detail": "4.01 GB parquet to 1.003B uint16 tokens in 10 shards",
            },
            {
                "stage": "Base model",
                "state": "done",
                "detail": "124,439,808 parameters, 12 layers, tied embeddings",
            },
            {
                "stage": "Pretraining, run 1",
                "state": "done",
                "detail": "1,888 steps, 494.9M tokens, 2 Kaggle sessions",
            },
            {
                "stage": "Continued pretraining",
                "state": "done" if cont_metrics else "next",
                "detail": (
                    f"Run 2: {cont_metrics[-1]['step']:,} more steps on the 500M unseen tokens (all 10 shards, "
                    f"{(final.get('tokens_seen', 0) + cont_metrics[-1]['tokens_seen']) / 1e6:.0f}M trained on in total), "
                    f"test loss {metrics[-1]['test_loss']:.2f} to {cont_metrics[-1]['test_loss']:.2f}"
                    if cont_metrics
                    else "Train on the other 500M tokens already built"
                ),
            },
            {
                "stage": "Evaluation",
                "state": "done",
                "detail": "Held-out loss, perplexity, HellaSwag, qualitative samples",
            },
            {
                "stage": "SFT pipeline",
                "state": "done",
                "detail": "Data builder, masked-loss trainer, metrics, evaluator; smoke-tested",
            },
            {
                "stage": "Web frontend",
                "state": "done",
                "detail": "This dashboard plus an optional local generation playground",
            },
            {
                "stage": "Scaled SFT run",
                "state": "next",
                "detail": "Full 100k-example run needs GPU time",
            },
            {
                "stage": "Release",
                "state": "next",
                "detail": "Public model card, CLI, Docker, run-001 tag",
            },
        ],
    }

    model = {
        "config": cfg,
        "parameters": params,
        "architecture": [
            "Token embedding + learned absolute position embedding (768-d each)",
            "12 pre-norm transformer blocks",
            "Causal multi-head self-attention: 12 heads x 64 dimensions, fused SDPA",
            "Feed-forward: 768 -> 3,072 -> GELU(tanh) -> 768",
            "Final LayerNorm and a vocabulary head tied to the token embedding",
            "1,024-token context, 50,257-token GPT-2 vocabulary, dropout 0.0",
        ],
        "parameter_total": 124_439_808,
        "parameter_table": [
            {"part": "Token embedding (tied output head)", "value": params["token_embedding"]},
            {"part": "Position embedding", "value": params["position_embedding"]},
            {"part": "One transformer block", "value": params["block"]},
            {"part": "Twelve transformer blocks", "value": params["all_blocks"]},
            {"part": "Final LayerNorm", "value": params["final_norm"]},
        ],
    }

    # run 1 read the first max_tokens of the stream; run 2 continued on the rest, up to its own budget
    total_budget = cont_cfg["max_tokens"] if cont_metrics else max_tokens
    tokens_trained = final.get("tokens_seen", 0) + (
        cont_metrics[-1]["tokens_seen"] if cont_metrics else 0
    )
    windows_total = (total_budget - cfg["context_length"] - 1) // cfg["context_length"] + 1
    data = {
        "config": data_cfg,
        "source": "HuggingFaceFW/fineweb-edu, sample-10BT",
        "license": "ODC-By 1.0",
        "docs_consumed": meta.get("docs_consumed"),
        "total_tokens_built": meta.get("total_tokens"),
        "shards": meta.get("shards", []),
        "tokens_used": total_budget,
        "tokens_used_run1": max_tokens,
        "tokens_trained": tokens_trained,
        "windows_run2": windows_total - windows if cont_metrics else 0,
        "windows": windows,
        "train_windows": windows - test_windows,
        "test_windows": test_windows,
        "dtype": meta.get("dtype", "uint16"),
        "tokenizer": meta.get("tokenizer", "gpt2"),
        "flow": [
            "Download the first 2 parquet files (4.01 GB) from FineWeb-Edu",
            "Drop documents under 200 characters",
            "Tokenize with tiktoken GPT-2, append <|endoftext|> after every document",
            "Store uint16 token ids in 10 x ~100M-token shards plus meta.json",
            "Memory-map the stream and cut non-overlapping 1,024-token windows",
            "Split the first run's windows 99/1 with seed 2104: 483,399 train / 4,882 test",
            "Run 2 trains on the 488,281 windows after those tokens; the 4,882 test windows stay the same",
        ],
    }

    training = {
        "config": train_cfg,
        "metrics": metrics,
        "eval_points": eval_points,
        "final": final,
        "summary": {
            "steps": final.get("step"),
            "tokens_seen": final.get("tokens_seen"),
            "train_loss": final.get("train_loss"),
            "test_loss": final.get("test_loss"),
            "perplexity": math.exp(final["test_loss"]) if final.get("test_loss") else None,
            "tokens_per_sec": round(sum(speeds) / len(speeds)) if speeds else None,
            "hours": 14.5,
            "sessions": 2,
            "gpu": "NVIDIA Tesla T4 (16 GB)",
            "precision": "fp16 autocast + GradScaler",
            "optimizer": "AdamW, betas (0.9, 0.95), weight decay 0.1 on matrices",
            "schedule": "100-step warmup + cosine decay to 10%",
            "tokens_per_step": train_cfg["tokens_per_step"],
            "sequences_per_step": sequences_per_step,
            "grad_accumulation": sequences_per_step // train_cfg["micro_batch_size"],
            "total_steps": total_steps,
            "max_tokens": max_tokens,
        },
    }

    if cont_metrics:
        training["continued"] = {
            "config": cont_cfg,
            "metrics": cont_metrics,
            "eval_points": [r for r in cont_metrics if "test_loss" in r],
            "final": cont_metrics[-1],
            "summary": {
                **summarize_pretrain_run(cont_metrics, cont_cfg, final.get("tokens_seen", 0)),
                "start_test_loss": final.get("test_loss"),
            },
        }

    evaluation = {
        "base": base_results,
        "base_continued": base_continued,
        "sft_smoke": sft_smoke,
        # the current Editor (fine-tuned from the continued base) when it has been scored, else the first run
        "sft_final": sft_eval_new or sft_final,
        "sft_previous": (sft_eval_old or sft_final) if sft_eval_new else {},
        "standard": [
            "Held-out next-token cross-entropy on windows the model never trained on",
            "Perplexity = exp(loss), the effective number of equally likely next tokens",
            "HellaSwag validation: pick 1 of 4 endings; report acc and length-normalised acc_norm",
            "Standard error for HellaSwag: sqrt(p(1-p)/n)",
        ],
        "caveat": (
            "Full split is 4,882 test windows and 10,042 HellaSwag examples; the values shown "
            "were measured on a CPU-sized subset. Metrics are computed with the same definitions "
            "as the full run, so they can be refreshed on a GPU without changing the code."
        ),
    }

    sft_run = summarize_sft_run(sft_runs, sft_cfg.get("train", {}))
    scored = sft_eval_new or sft_final
    editor_cer = scored.get("model", {}).get("cer")
    copy_cer = scored.get("baseline_copy", {}).get("cer")
    if editor_cer is None or copy_cer is None:
        verdict = "not scored yet"
    elif editor_cer < copy_cer:
        verdict = "it beats copying the input"
    else:
        verdict = "it does not yet beat copying the input"
    if sft_run["is_full"]:
        for item in project["status"]:
            if item["stage"] == "Scaled SFT run":
                item["state"] = "done"
                item["detail"] = (
                    f"{sft_run['steps']:,} steps, val loss {sft_run['first_val_loss']:.2f} to "
                    f"{sft_run['best_val_loss']:.2f}; {verdict} (see Evaluation)"
                )
            elif item["stage"] == "Release":
                item["state"] = "done"
                item["detail"] = (
                    "Dashboard on Vercel, project page on Hugging Face, Docker image, CI"
                )
    previous = (
        {"run": summarize_sft_run(sft_prev_runs, sft_cfg.get("train", {})), "runs": sft_prev_runs}
        if sft2_runs and sft_prev_runs
        else None
    )
    sft = {
        "previous": previous,
        "run": sft_run,
        "config": sft_cfg,
        "meta": sft_meta,
        "runs": sft_runs,
        "smoke": sft_smoke,
        "tasks": [
            {
                "task": "punctuation",
                "input": "lowercased and/or punctuation removed",
                "target": "original text",
            },
            {
                "task": "typos",
                "input": "character swaps, deletes, inserts, keyboard neighbours",
                "target": "original text",
            },
            {
                "task": "spacing",
                "input": "merged/split words, double spaces, hard breaks",
                "target": "original text",
            },
            {"task": "combined", "input": "2-3 corruptions stacked", "target": "original text"},
            {"task": "identity", "input": "already-clean text", "target": "unchanged text"},
        ],
        "status": (
            "The full SFT code path exists: seeded corruption, JSONL split builder, response-only "
            "loss mask, warm-start trainer, exact match / CER / over-edit / number-preservation "
            "metrics, rule baselines, and an evaluator. "
            + (
                "A full Kaggle run has completed; see the run summary for its validation loss."
                if sft_run["is_full"]
                else "A 120-example / 2-step smoke run proved the pipeline end to end; it is not a quality result and is labelled as such."
            )
        ),
    }

    frontend_data = {
        "project": project,
        "model": model,
        "data": data,
        "training": training,
        "evaluation": evaluation,
        "samples": samples,
        "sft": sft,
        "generated_from": {
            "metrics_records": steps,
            "has_eval": bool(base_results),
            "has_samples": bool(samples),
        },
    }
    out = ROOT / "apps" / "web" / "src" / "data" / "project.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(frontend_data, indent=2)
    out.write_text(payload)
    (out.parent / "project.js").write_text("window.PROJECT_DATA = " + payload + ";\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
