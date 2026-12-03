# Publishes a static project page to a Hugging Face Space (free tier).
#   uv run python scripts/deploy_space.py --space Sarthakhq/sarthllm
# Docker Spaces (which could run the model) need a PRO plan, so this Space is a landing page that
# links to the dashboard, the code, the weights and the run-locally instructions.
import argparse
import os
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

README = """---
title: SarthLLM
emoji: 🧠
colorFrom: indigo
colorTo: blue
sdk: static
pinned: false
license: mit
short_description: GPT-2 small (124M) built from scratch in PyTorch
---

# SarthLLM

A 124M-parameter GPT-2-style model built from scratch in PyTorch, pretrained on FineWeb-Edu and
instruction-tuned as a text-cleanup Editor. See the links on the page.
"""

INDEX = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SarthLLM</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:40rem;margin:3rem auto;padding:0 1rem;line-height:1.5;color:#111}
 a{color:#2563eb} li{margin:.4rem 0} @media(prefers-color-scheme:dark){body{background:#0b0f19;color:#e5e7eb}a{color:#7aa2ff}}
</style></head><body>
<h1 style="display:flex;align-items:center;gap:.6rem;margin-bottom:.2rem">
<svg viewBox="0 0 64 64" width="40" height="40" aria-hidden="true"><rect width="64" height="64" rx="14" fill="#fff" stroke="#16a34a" stroke-opacity=".35"/>
<rect x="10.5" y="10.5" width="11" height="11" rx="2.5" fill="#16a34a"/><rect x="26.5" y="26.5" width="11" height="11" rx="2.5" fill="#16a34a"/>
<rect x="42.5" y="42.5" width="11" height="11" rx="2.5" fill="#16a34a"/><rect x="10.5" y="26.5" width="11" height="11" rx="2.5" fill="#16a34a" fill-opacity=".45"/>
<rect x="10.5" y="42.5" width="11" height="11" rx="2.5" fill="#16a34a" fill-opacity=".45"/><rect x="26.5" y="42.5" width="11" height="11" rx="2.5" fill="#16a34a" fill-opacity=".7"/></svg>
Sarth<span style="color:#16a34a">LLM</span></h1>
<p id="status" style="margin:.2rem 0 1rem;font-size:.95rem">Checking whether the model is online...</p>
<p>A 124M-parameter GPT-2-style language model built from scratch in PyTorch: FineWeb-Edu data, uint16 shards,
pretraining on a free Kaggle T4, evaluation, and an instruction-tuned text-cleanup Editor.</p>
<ul>
<li><a href="https://sarthllm.vercel.app">Dashboard</a>: architecture, data, training, evaluation</li>
<li><a href="https://github.com/Sarthak-builds/sarthLLM">GitHub</a>: code, docs and decision records</li>
<li><a href="https://github.com/Sarthak-builds/sarthLLM/blob/main/docs/runbooks/docker.md">Run the playground locally</a> (Docker)</li>
<li><a href="https://huggingface.co/Sarthakhq/sarthllm-runs">Pretraining runs</a> and
<a href="https://huggingface.co/Sarthakhq/sarthllm-sft-runs">SFT runs</a> (private)</li>
<li><a href="https://huggingface.co/datasets/Sarthakhq/sarthllm-fineweb-edu-1b">Dataset</a></li>
</ul>
<p>Built by Sarthak: <a href="https://sarthakbuilds.in">portfolio</a>, <a href="https://github.com/Sarthak-builds">GitHub</a>, <a href="https://x.com/sarthakhq">Twitter / X</a>.</p>
<p>The model needs PyTorch and a 0.5 GB checkpoint, so generation runs locally rather than on this page.</p>
<script>
fetch("api.json",{cache:"no-store"}).then(r=>r.json()).then(d=>{
  if(!d.url) throw 0;
  return fetch(d.url+"/api/health",{cache:"no-store"}).then(r=>r.json()).then(h=>{if(!h.ok) throw 0; return d.url})
}).then(u=>{document.getElementById("status").innerHTML='● <b>Model online</b> - <a href="https://sarthllm.vercel.app/playground">open the playground</a>'})
.catch(()=>{document.getElementById("status").textContent="○ Model offline - it runs on the maintainer's PC during live sessions."});
</script>
</body></html>
"""


def main(space):
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set")
    api = HfApi(token=token)
    api.create_repo(space, repo_type="space", space_sdk="static", exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "README.md").write_text(README, encoding="utf-8")
        (Path(tmp) / "index.html").write_text(INDEX, encoding="utf-8")
        api.upload_folder(
            folder_path=tmp,
            repo_id=space,
            repo_type="space",
            commit_message="Project landing page",
        )
    print(f"https://huggingface.co/spaces/{space}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--space", default="Sarthakhq/sarthllm")
    main(parser.parse_args().space)
