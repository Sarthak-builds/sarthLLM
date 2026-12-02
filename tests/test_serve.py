# Starts the real HTTP handler on an ephemeral port with a tiny random model.
import importlib.util
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import torch

from sarthllm.model.llm import SarthLLM

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "serve_frontend.py"
TINY = {
    "vocab_size": 50257,
    "context_length": 128,
    "emb_dim": 16,
    "n_heads": 2,
    "n_layers": 1,
    "drop_rate": 0.0,
    "qkv_bias": True,
}


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("serve_frontend", SCRIPT)
    serve = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serve)

    root = tmp_path_factory.mktemp("site")
    dist = root / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>spa</html>")
    (dist / "assets" / "app.js").write_text("console.log(1)")
    (root / "secret.txt").write_text("top secret")

    torch.manual_seed(0)
    checkpoint = {"model": SarthLLM(TINY).state_dict(), "step": 7}
    torch.save(checkpoint, root / "pre.pt")
    torch.save({**checkpoint, "step": 9}, root / "sft.pt")

    serve.FRONTEND = dist
    serve.STATE.update(
        {
            "cfg": TINY,
            "cors_origin": None,
            "weights": {"pretrain": str(root / "pre.pt"), "sft": str(root / "sft.pt")},
        }
    )
    httpd = serve.make_server("127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", serve
    httpd.shutdown()


def call(base, path, body=None, raw=None, headers=None):
    headers = {"Content-Type": "application/json", **(headers or {})}
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    request = urllib.request.Request(base + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, response.read(), response.headers
    except urllib.error.HTTPError as error:
        return error.code, error.read(), error.headers


def generate(base, **body):
    status, payload, _ = call(base, "/api/generate", body)
    return status, json.loads(payload)


def test_health_before_loading(server):
    base, _ = server
    status, payload, _ = call(base, "/api/health")
    data = json.loads(payload)
    assert status == 200 and data["ok"] is True
    assert data["local_weights"] == {"pretrain": True, "sft": True}


def test_generate_pretrain_and_sft_modes(server):
    base, _ = server
    status, data = generate(base, prompt="Hello", max_new_tokens=4, temperature=0)
    assert status == 200 and data["mode"] == "pretrain" and data["step"] == 7
    assert 0 <= data["new_tokens"] <= 4 and data["device"]
    status, data = generate(base, mode="sft", task="typos", input="helo wrld", max_new_tokens=3)
    assert status == 200 and data["mode"] == "sft" and data["step"] == 9
    health = json.loads(call(base, "/api/health")[1])
    assert health["loaded"] == ["pretrain", "sft"] and health["steps"] == {"pretrain": 7, "sft": 9}


def test_sft_prompt_uses_alpaca_template(server):
    _, serve = server
    mode, prompt, _ = serve.parse_request(
        {"mode": "sft", "task": "identity", "input": "Clean text."}
    )
    assert mode == "sft"
    assert "### Instruction:\n" in prompt and "### Input:\nClean text.\n\n### Response:\n" in prompt


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": ""},
        {"prompt": "   "},
        {"prompt": "x" * 801},
        {"prompt": 5},
        {"prompt": "hi", "max_new_tokens": 0},
        {"prompt": "hi", "max_new_tokens": 65},
        {"prompt": "hi", "max_new_tokens": "many"},
        {"prompt": "hi", "temperature": 2},
        {"prompt": "hi", "temperature": "nan"},
        {"prompt": "hi", "top_k": 0},
        {"prompt": "hi", "top_k": 201},
        {"prompt": "hi", "mode": "rlhf"},
        {"mode": "sft", "task": "poetry", "input": "x"},
        {"mode": "sft", "task": "typos", "input": ""},
        {"mode": "sft", "task": "typos", "input": "x" * 801},
    ],
)
def test_validation_errors_are_json_400(server, body):
    base, _ = server
    status, data = generate(base, **body)
    assert status == 400 and data["error"]


def test_bad_json_and_non_object(server):
    base, _ = server
    assert call(base, "/api/generate", raw=b"{nope")[0] == 400
    assert call(base, "/api/generate", raw=b"[1,2]")[0] == 400


def test_body_size_cap(server):
    base, _ = server
    status, payload, _ = call(base, "/api/generate", raw=b'{"prompt":"' + b"a" * 20000 + b'"}')
    assert status == 413 and "error" in json.loads(payload)


def test_unknown_api_routes(server):
    base, _ = server
    assert call(base, "/api/nope")[0] == 404
    assert call(base, "/api/nope", body={})[0] == 404


def test_missing_sft_weights_is_503(server):
    _, serve = server
    saved = dict(serve.STATE["weights"]), dict(serve.MODELS)
    serve.MODELS.pop("sft", None)
    serve.STATE["weights"]["sft"] = "does/not/exist.pt"
    try:
        with pytest.raises(serve.ApiError) as info:
            serve.load_model("sft")
        assert info.value.status == 503
    finally:
        serve.STATE["weights"], restored = saved[0], saved[1]
        serve.MODELS.update(restored)


def test_cors_off_by_default_and_flag_scoped(server):
    base, serve = server
    assert call(base, "/api/health")[2].get("Access-Control-Allow-Origin") is None
    serve.STATE["cors_origin"] = "http://localhost:5173"
    try:
        headers = call(base, "/api/health", headers={"Origin": "http://localhost:5173"})[2]
        assert headers["Access-Control-Allow-Origin"] == "http://localhost:5173"
    finally:
        serve.STATE["cors_origin"] = None


def test_cors_allows_only_listed_origins(server):
    base, serve = server
    serve.STATE["cors_origin"] = "https://a.example, https://b.example"
    try:
        listed = call(base, "/api/health", headers={"Origin": "https://b.example"})[2]
        assert listed["Access-Control-Allow-Origin"] == "https://b.example"
        other = call(base, "/api/health", headers={"Origin": "https://evil.example"})[2]
        assert other.get("Access-Control-Allow-Origin") is None
        assert call(base, "/api/health")[2].get("Access-Control-Allow-Origin") is None
    finally:
        serve.STATE["cors_origin"] = None


def test_spa_fallback_and_assets(server):
    base, _ = server
    assert b"spa" in call(base, "/")[1]
    assert b"spa" in call(base, "/playground")[1]
    assert b"console.log" in call(base, "/assets/app.js")[1]
    assert call(base, "/assets/missing.js")[0] == 404
    # directories are never listed
    assert b"app.js" not in call(base, "/assets")[1]


@pytest.mark.parametrize(
    "path",
    [
        "/../secret.txt",
        "/%2e%2e/secret.txt",
        "/..%2fsecret.txt",
        "/../../etc/passwd",
        "/%2e%2e%2f%2e%2e%2fetc/passwd",
        "/..%5csecret.txt",
        "/assets/..%5c..%5csecret.txt",
    ],
)
def test_path_traversal_rejected(server, path):
    base, _ = server
    # raw socket-style request so the client does not normalise the dots away
    import http.client

    host, port = base.removeprefix("http://").split(":")
    conn = http.client.HTTPConnection(host, int(port))
    conn.request("GET", path)
    response = conn.getresponse()
    body = response.read()
    conn.close()
    assert b"top secret" not in body and b"root:" not in body
    assert response.status in (400, 404) or b"spa" in body


def test_non_json_content_type_rejected(server):
    base, _ = server
    status, payload, _ = call(
        base, "/api/generate", raw=b'{"prompt":"hi"}', headers={"Content-Type": "text/plain"}
    )
    assert status == 415 and "error" in json.loads(payload)


def test_sft_input_too_long_for_context_is_400(server):
    _, serve = server
    with pytest.raises(serve.ApiError) as info:
        serve.run_generation(
            "sft", "word " * 400, {"max_new_tokens": 8, "temperature": 0.0, "top_k": 5}
        )
    assert info.value.status == 400
