# Serves the frontend and a tiny JSON API: /api/project, /api/health and /api/generate.
import argparse
import json
import os
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import torch
import yaml

from sarthllm.data.tokenizer import EOT_ID, decode, encode
from sarthllm.model.config import cfg as DEFAULT_CFG
from sarthllm.model.generate import generate
from sarthllm.model.llm import SarthLLM
from sarthllm.sft.decode import decode_budget
from sarthllm.sft.format import build_prompt
from sarthllm.sft.metrics import guard_edit

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "apps" / "web" / "dist"
PROJECT_JSON = ROOT / "apps" / "web" / "src" / "data" / "project.json"

MAX_BODY_BYTES = 16 * 1024
MAX_PROMPT_CHARS = 800
MODES = ("pretrain", "sft")
TASKS = ("punctuation", "typos", "spacing", "combined", "identity")
DEFAULT_WEIGHTS = {
    # the current models: run 2 of pretraining, and the Editor fine-tuned from it
    "pretrain": "artifacts/runs/pretrain2/best.pt",
    "sft": "artifacts/runs/sft2/best.pt",
}

# Server-wide settings and the per-weights model cache.
STATE = {"weights": dict(DEFAULT_WEIGHTS), "cors_origin": None, "cfg": DEFAULT_CFG}
MODELS = {}
LOAD_LOCK = threading.Lock()
GENERATE_LOCK = threading.Lock()


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


def _resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_model(mode):
    """Lazily loads and caches the model for `mode`. Returns (model, step, source)."""
    with LOAD_LOCK:
        if mode in MODELS:
            return MODELS[mode]
        cfg = STATE["cfg"]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        weights = STATE["weights"].get(mode)
        if weights and _resolve(weights).exists():
            checkpoint = torch.load(_resolve(weights), map_location=device, weights_only=True)
            model = SarthLLM(cfg)
            model.load_state_dict(checkpoint["model"])
            step, source = checkpoint.get("step"), "local"
            print(f"loaded {mode} weights {weights} (step {step}) on {device}")
        elif mode == "pretrain":
            from sarthllm.model.load import load_model as load_from_hub

            repo = yaml.safe_load((ROOT / "configs/train_continue.yaml").read_text())[
                "hf_runs_repo"
            ]
            model, step, source = load_from_hub(repo, device), None, "hub"
        elif mode == "sft" and os.environ.get("HF_TOKEN"):
            from sarthllm.model.load import load_model as load_from_hub

            repo = yaml.safe_load((ROOT / "configs/sft.yaml").read_text())["train"]["hf_runs_repo"]
            model, step, source = load_from_hub(repo, device), None, "hub"
        else:
            raise ApiError(503, f"No weights available for mode '{mode}'. Train the model first.")
        model.to(device).eval()
        MODELS[mode] = (model, step, source)
        return MODELS[mode]


def _sft_instruction(task):
    config = json.loads(PROJECT_JSON.read_text(encoding="utf-8"))["sft"]["config"]
    # identity examples reuse the "combined" wording at build time
    return config["instructions"]["combined" if task == "identity" else task][0]


def _number(body, key, default, low, high, cast):
    try:
        value = cast(body.get(key, default))
    except (TypeError, ValueError):
        raise ApiError(400, f"{key} must be a number") from None
    if value != value:  # NaN
        raise ApiError(400, f"{key} must be a number")
    if not low <= value <= high:
        raise ApiError(400, f"{key} must be between {low} and {high}")
    return value


def parse_request(body):
    """Validates a /api/generate body. Returns (mode, text_prompt, params)."""
    if not isinstance(body, dict):
        raise ApiError(400, "body must be a JSON object")
    mode = body.get("mode", "pretrain")
    if mode not in MODES:
        raise ApiError(400, f"mode must be one of {', '.join(MODES)}")
    max_new_tokens = _number(body, "max_new_tokens", 20, 1, 64, int)
    temperature = _number(body, "temperature", 0.8, 0.0, 1.5, float)
    top_k = _number(body, "top_k", 50, 1, 200, int)
    # base text loops without a mild penalty; the Editor must copy most tokens, so it gets none
    repetition_penalty = _number(
        body, "repetition_penalty", 1.0 if mode == "sft" else 1.1, 1.0, 2.0, float
    )
    if mode == "sft":
        task = body.get("task", "combined")
        if task not in TASKS:
            raise ApiError(400, f"task must be one of {', '.join(TASKS)}")
        text = body.get("input", body.get("prompt", ""))
        if not isinstance(text, str):
            raise ApiError(400, "input must be a string")
        if not text.strip():
            raise ApiError(400, "input is empty")
        if len(text) > MAX_PROMPT_CHARS:
            raise ApiError(400, f"input must be at most {MAX_PROMPT_CHARS} characters")
        prompt = build_prompt(_sft_instruction(task), text)
    else:
        prompt = body.get("prompt", "")
        if not isinstance(prompt, str):
            raise ApiError(400, "prompt must be a string")
        if not prompt.strip():
            raise ApiError(400, "prompt is empty")
        if len(prompt) > MAX_PROMPT_CHARS:
            raise ApiError(400, f"prompt must be at most {MAX_PROMPT_CHARS} characters")
    return (
        mode,
        prompt,
        {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "repetition_penalty": repetition_penalty,
            "source_text": text if mode == "sft" else None,
        },
    )


def run_generation(mode, prompt, params):
    model, step, source = load_model(mode)
    device = next(model.parameters()).device
    ids = encode(prompt)
    context = STATE["cfg"]["context_length"]
    if mode == "sft":  # truncating the head would cut off the instruction
        if len(ids) >= context:
            raise ApiError(400, "input is too long for the model context window")
        # an edit is a copy of the input: size the budget to it, and decode greedily
        max_new_tokens = decode_budget(len(ids), context)
        temperature = 0.0
    else:
        max_new_tokens = params["max_new_tokens"]
        temperature = params["temperature"]
        budget = context - max_new_tokens
        if len(ids) > budget:
            ids = ids[-max(1, budget) :]
    input_ids = torch.tensor([ids], device=device)
    top_k = min(params["top_k"], STATE["cfg"]["vocab_size"])
    with GENERATE_LOCK:
        started = time.perf_counter()
        output = generate(
            model,
            input_ids,
            max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            eos_id=EOT_ID,
            repetition_penalty=params["repetition_penalty"],
        )
    new_ids = output[0, input_ids.shape[1] :].tolist()
    saw_eos = EOT_ID in new_ids
    if saw_eos:
        new_ids = new_ids[: new_ids.index(EOT_ID)]
    elapsed = time.perf_counter() - started
    completion, guarded = decode(new_ids), False
    if mode == "sft":
        completion, guarded = guard_edit(params["source_text"], completion.strip(), saw_eos)
    return {
        "mode": mode,
        "completion": completion,
        "guarded": guarded,
        "new_tokens": len(new_ids),
        "seconds": elapsed,
        "tokens_per_sec": len(new_ids) / elapsed if elapsed else None,
        "device": str(device),
        "step": step,
        "source": source,
    }


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONTEND), **kwargs)

    def _route(self):
        return urlsplit(self.path).path

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Allow", "GET, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        route = self._route()
        if route == "/api/project":
            self._send(PROJECT_JSON.read_bytes())
        elif route == "/api/health":
            loaded = {mode: model[1] for mode, model in MODELS.items()}
            available = {
                mode: bool(STATE["weights"].get(mode) and _resolve(STATE["weights"][mode]).exists())
                for mode in MODES
            }
            self._json(
                {
                    "ok": True,
                    "model_loaded": bool(MODELS),
                    "loaded": sorted(loaded),
                    "steps": loaded,
                    "local_weights": available,
                }
            )
        elif route.startswith("/api/"):
            self._error(404, "unknown API route")
        else:
            self._static(route)

    def _static(self, route):
        # Resolve inside FRONTEND only; anything escaping it is rejected.
        relative = unquote(route).lstrip("/")
        if "\x00" in relative or "\\" in relative:
            self._error(400, "bad path")
            return
        root = FRONTEND.resolve()
        target = (root / relative).resolve()
        if target != root and root not in target.parents:
            self._error(400, "bad path")
            return
        is_file = target.is_file()
        if target == root:
            self.path = "/index.html"
        elif is_file:
            self.path = "/" + target.relative_to(root).as_posix()
        elif "." not in target.name:
            self.path = "/index.html"  # SPA fallback; never list directories
        else:
            self._error(404, "not found")
            return
        super().do_GET()

    def do_POST(self):
        if self._route() != "/api/generate":
            self._error(404, "unknown API route")
            return
        try:
            if (
                self.headers.get("Content-Type", "").split(";")[0].strip().lower()
                != "application/json"
            ):
                # also forces a CORS preflight from browsers, which this server refuses
                raise ApiError(415, "Content-Type must be application/json")
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                raise ApiError(411, "Content-Length required") from None
            if length < 0:
                raise ApiError(400, "bad Content-Length")
            if length > MAX_BODY_BYTES:
                raise ApiError(413, f"body must be at most {MAX_BODY_BYTES} bytes")
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise ApiError(400, "body must be valid JSON") from None
            mode, prompt, params = parse_request(body)
            self._json(run_generation(mode, prompt, params))
        except ApiError as error:
            self._error(error.status, error.message)
        except Exception as error:  # keep the server alive; never leak internals
            print(f"[web] generate failed: {type(error).__name__}: {error}")
            self._error(500, "generation failed")

    def _cors(self):
        allowed = [o.strip() for o in (STATE.get("cors_origin") or "").split(",") if o.strip()]
        origin = self.headers.get("Origin", "")
        if origin and origin in allowed:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Vary", "Origin")

    def _json(self, data, status=200):
        self._send(json.dumps(data).encode(), status)

    def _error(self, status, message):
        self._send(json.dumps({"error": message}).encode(), status)

    def _send(self, payload, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        self.wfile.write(payload)

    def send_error(self, code, message=None, explain=None):
        # JSON errors for everything, including SimpleHTTPRequestHandler's 404s.
        self._send(
            json.dumps({"error": message or self.responses.get(code, ("error",))[0]}).encode(), code
        )

    def log_message(self, format, *args):
        print(f"[web] {self.address_string()} {format % args}")


def make_server(host, port):
    return ThreadingHTTPServer((host, port), Handler)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--weights", default=DEFAULT_WEIGHTS["pretrain"], help="pretrain checkpoint"
    )
    parser.add_argument("--sft-weights", default=DEFAULT_WEIGHTS["sft"], help="SFT checkpoint")
    parser.add_argument(
        "--cors-origin",
        default=os.environ.get("SARTHLLM_CORS_ORIGIN"),
        help="allow these origins via CORS (comma-separated; env SARTHLLM_CORS_ORIGIN), "
        "e.g. http://localhost:5173 or the Vercel site",
    )
    parser.add_argument(
        "--tiny-config",
        action="store_true",
        help="DEV/TEST ONLY: build a tiny model config to load randomly-initialised fixtures",
    )
    args = parser.parse_args()
    STATE["weights"] = {"pretrain": args.weights, "sft": args.sft_weights}
    STATE["cors_origin"] = args.cors_origin
    if args.tiny_config:
        STATE["cfg"] = {
            **DEFAULT_CFG,
            "context_length": 256,
            "emb_dim": 32,
            "n_heads": 2,
            "n_layers": 2,
        }
    server = make_server(args.host, args.port)
    print(f"SarthLLM dashboard: http://{args.host}:{args.port}")
    for mode in MODES:
        print(f"{mode} weights: {STATE['weights'][mode]}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
        server.shutdown()


if __name__ == "__main__":
    main()
