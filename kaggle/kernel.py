# Kaggle kernel template for SarthLLM. scripts/kaggle_run.py renders it per stage (pretrain, sft, eval)
# by replacing the STAGE line below, then pushes it with `kaggle kernels push`.
# Secrets: HF_TOKEN is read from Kaggle Secrets (Add-ons -> Secrets). It is never written to a file or printed.
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

STAGE = "__STAGE__"
REPO_URL = "https://github.com/Sarthak-builds/sarthLLM"
REPO_REF = "main"
REPO_DIR = Path("/tmp/sarthLLM")
WORKING = Path("/kaggle/working")
DATA_REPO = "Sarthakhq/sarthllm-fineweb-edu-1b"
DATA_DIR = "artifacts/data/fineweb_edu"
# files copied into /kaggle/working so `kaggle kernels output` returns them (checkpoints stay on the Hub)
OUTPUTS = {
    "pretrain": ["runs/pretrain/metrics.jsonl", "runs/pretrain/best.pt"],
    "pretrain2": ["runs/pretrain2/metrics.jsonl", "runs/pretrain2/best.pt"],
    "sft": ["runs/sft/metrics.jsonl", "runs/sft/best.pt", "sft/*.jsonl", "sft/meta.json"],
    "eval": ["eval/*.json"],
}


def run(cmd, **kwargs):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO_DIR, check=True, **kwargs)


def load_hf_token():
    try:
        from kaggle_secrets import UserSecretsClient

        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as error:  # noqa: BLE001
        if not os.environ.get("HF_TOKEN"):
            raise SystemExit(
                f"HF_TOKEN missing: add it under Add-ons -> Secrets ({type(error).__name__})"
            ) from error


def install():
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    subprocess.run(
        ["git", "clone", "--depth", "1", "--branch", REPO_REF, REPO_URL, str(REPO_DIR)], check=True
    )
    run([sys.executable, "-m", "pip", "install", "-q", "-e", "."])


def pull_data():
    run(
        [
            sys.executable,
            "-m",
            "sarthllm.data.pipeline.hub_io",
            DATA_REPO,
            "--pull",
            "--folder",
            DATA_DIR,
        ]
    )


def find_sft_weights():
    # only the SFT kernel's mount, so an unrelated attached input can never be scored by mistake
    hits = sorted(glob.glob("/kaggle/input/sarthllm-sft/**/best.pt", recursive=True))
    if len(hits) > 1:
        raise SystemExit(f"expected one SFT best.pt, found {hits}")
    return hits[0] if hits else None


def stage_pretrain():
    pull_data()
    run([sys.executable, "-m", "sarthllm.train.pretrain", "--config", "configs/train.yaml"])


def stage_pretrain2():
    # continued pretraining: warm start from the first run, train on the shards it never saw
    pull_data()
    run(
        [sys.executable, "-m", "sarthllm.train.pretrain", "--config", "configs/train_continue.yaml"]
    )


def stage_sft():
    pull_data()
    run([sys.executable, "-m", "sarthllm.sft.build_data", "--config", "configs/sft.yaml"])
    run([sys.executable, "-m", "sarthllm.sft.train", "--config", "configs/sft.yaml"])


def stage_eval():
    run([sys.executable, "scripts/evaluate.py"])
    weights = find_sft_weights()  # attached SFT kernel output (kernel_sources in the metadata)
    if weights:
        pull_data()
        run([sys.executable, "-m", "sarthllm.sft.build_data", "--config", "configs/sft.yaml"])
        run([sys.executable, "scripts/evaluate_sft.py", "--weights", weights])
    else:
        print("no SFT weights attached: skipping the SFT evaluation")


def collect_outputs():
    for pattern in OUTPUTS[STAGE]:
        for source in glob.glob(str(REPO_DIR / "artifacts" / pattern)):
            target = WORKING / "artifacts" / Path(source).relative_to(REPO_DIR / "artifacts")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            print(f"output: {target}")


if __name__ == "__main__":
    load_hf_token()
    install()
    try:
        {
            "pretrain": stage_pretrain,
            "pretrain2": stage_pretrain2,
            "sft": stage_sft,
            "eval": stage_eval,
        }[STAGE]()
    finally:
        try:
            collect_outputs()
        except Exception as error:  # noqa: BLE001 - must not hide the real failure
            print(f"could not collect outputs: {error!r}")
