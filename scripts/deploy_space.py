# Publishes the Docker image sources to a Hugging Face Space (the live API + dashboard).
#   uv run python scripts/deploy_space.py --space Sarthakhq/sarthllm --cors https://sarthllm.vercel.app
# The Space builds the repo Dockerfile. Weights are not uploaded: the container downloads the base
# model from the private runs repo with the HF_TOKEN secret set here (read from the environment).
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
FRONT_MATTER = """---
title: SarthLLM
emoji: 🧠
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
license: mit
short_description: GPT-2 small built from scratch - dashboard and playground
---

"""
# only what the Dockerfile copies; never data, artifacts, screenshots or secrets
INCLUDE = ("Dockerfile", "pyproject.toml", "package.json", "package-lock.json", "LICENSE")
INCLUDE_DIRS = ("src", "configs", "scripts", "apps/web")
SKIP_PARTS = (
    "__screenshots__",
    "node_modules",
    "dist",
    "__pycache__",
    "playwright-report",
    "test-results",
)


def tracked_files():
    out = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.splitlines()
    for rel in out:
        wanted = rel in INCLUDE or rel.startswith(tuple(d + "/" for d in INCLUDE_DIRS))
        if wanted and not any(part in rel.split("/") for part in SKIP_PARTS):
            yield rel


def main(space, cors, private):
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set")
    api = HfApi(token=token)
    api.create_repo(space, repo_type="space", space_sdk="docker", private=private, exist_ok=True)
    api.add_space_secret(space, "HF_TOKEN", token)
    if cors:
        api.add_space_variable(space, "SARTHLLM_CORS_ORIGIN", cors)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for rel in tracked_files():
            target = stage / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / rel).read_bytes())
        # the Dockerfile copies README.md into the build; the Space page needs the front matter
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        (stage / "README.md").write_text(FRONT_MATTER + readme, encoding="utf-8")
        api.upload_folder(
            folder_path=str(stage),
            repo_id=space,
            repo_type="space",
            commit_message="Deploy SarthLLM dashboard and playground",
            delete_patterns=["*"],
        )
    print(f"https://huggingface.co/spaces/{space}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--space", default="Sarthakhq/sarthllm")
    parser.add_argument("--cors", default="https://sarthllm.vercel.app")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()
    main(args.space, args.cors, args.private)
