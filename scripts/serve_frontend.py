# Serves the frontend and a tiny JSON API: /api/project and /api/generate.
import argparse
import json
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
import yaml

from sarthllm.data.tokenizer import EOT_ID, decode, encode
from sarthllm.model.config import cfg
from sarthllm.model.generate import generate
from sarthllm.model.llm import SarthLLM

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "apps" / "web" / "dist"
PROJECT_JSON = ROOT / "apps" / "web" / "src" / "data" / "project.json"
STATE = {}


def load_model(weights):
    if "model" in STATE:
        return STATE["model"], STATE.get("step")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SarthLLM(cfg)
    step = None
    if weights and Path(weights).exists():
        checkpoint = torch.load(weights, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        step = checkpoint.get("step")
        print(f"loaded {weights} (step {step}) on {device}")
    else:
        from sarthllm.model.load import load_model as load_from_hub

        repo = yaml.safe_load((ROOT / "configs/train.yaml").read_text())["hf_runs_repo"]
        model = load_from_hub(repo, device)
    model.to(device).eval()
    STATE.update({"model": model, "device": device, "step": step})
    return model, step


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONTEND), **kwargs)

    def do_GET(self):
        if self.path.startswith("/api/project"):
            payload = PROJECT_JSON.read_bytes()
            self._json(payload)
            return
        if self.path.startswith("/api/health"):
            self._json(json.dumps({"ok": True, "model_loaded": "model" in STATE}).encode())
            return
        # SPA fallback: unknown non-asset paths serve index.html for client-side routing.
        target = FRONTEND / self.path.split("?")[0].lstrip("/")
        if not target.exists() and "." not in target.name:
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self):
        if not self.path.startswith("/api/generate"):
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            prompt = str(body.get("prompt", ""))[:800]
            max_new_tokens = max(1, min(64, int(body.get("max_new_tokens", 20))))
            temperature = max(0.0, min(1.5, float(body.get("temperature", 0.8))))
            top_k = max(1, min(200, int(body.get("top_k", 50))))
            if not prompt.strip():
                raise ValueError("prompt is empty")
        except (ValueError, json.JSONDecodeError) as error:
            self.send_error(400, str(error))
            return

        started = time.perf_counter()
        weights = STATE.get("weights")
        model, step = load_model(weights)
        device = next(model.parameters()).device
        input_ids = torch.tensor([encode(prompt)], device=device)
        if input_ids.shape[1] >= cfg["context_length"]:
            input_ids = input_ids[:, -cfg["context_length"]:]
        output = generate(
            model, input_ids, max_new_tokens, temperature=temperature, top_k=top_k, eos_id=EOT_ID
        )
        new_ids = output[0, input_ids.shape[1]:].tolist()
        if EOT_ID in new_ids:
            new_ids = new_ids[: new_ids.index(EOT_ID)]
        elapsed = time.perf_counter() - started
        payload = {
            "prompt": prompt,
            "completion": decode(new_ids),
            "new_tokens": len(new_ids),
            "seconds": elapsed,
            "tokens_per_sec": len(new_ids) / elapsed if elapsed else None,
            "device": str(device),
            "step": step,
        }
        self._json(json.dumps(payload).encode())

    def _json(self, payload, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args):
        print(f"[web] {self.address_string()} {format % args}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--weights", default="artifacts/runs/pretrain/best.pt")
    args = parser.parse_args()
    STATE["weights"] = args.weights if Path(args.weights).exists() else None
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"SarthLLM dashboard: http://{args.host}:{args.port}")
    print(f"weights: {args.weights if STATE['weights'] else 'Hub (best.pt)'}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
        server.shutdown()


if __name__ == "__main__":
    main()
