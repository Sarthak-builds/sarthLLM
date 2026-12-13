# Puts the playground online from this PC: runs the server (Docker or plain Python), opens a free
# Cloudflare quick tunnel to it, and publishes the tunnel address to api.json on the Hugging Face
# Space. The hosted dashboard reads that file to show "Model online" and to call the API.
# Ctrl+C (or closing the window) publishes "offline" again and stops everything.
#
#   uv run python scripts/go_live.py                 # Docker + tunnel
#   uv run python scripts/go_live.py --no-docker     # run the server with Python instead
#   uv run python scripts/go_live.py --mark-offline  # only publish "offline" (e.g. after a crash)
#
# Needs: Docker (or --no-docker), cloudflared on PATH, and HF_TOKEN (write) in the environment or .env.
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPACE = "Sarthakhq/sarthllm"
DEFAULT_CORS = "https://sarthllm.vercel.app"
REGISTRY_FILE = "api.json"
# the log also mentions https://api.trycloudflare.com (Cloudflare's own endpoint): never the tunnel
TUNNEL_RE = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com")


def parse_tunnel_url(line):
    """Pulls the quick-tunnel address out of a cloudflared log line, or None."""
    match = TUNNEL_RE.search(line)
    return match.group(0) if match else None


def registry_payload(url, now=None):
    """The JSON the site reads: the public URL, or null when the model is offline."""
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"url": url, "updated": stamp}


def load_env(path):
    """Reads KEY=VALUE lines from a .env file into os.environ without overriding real variables."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def health_ok(base, timeout=3):
    try:
        with urllib.request.urlopen(f"{base}/api/health", timeout=timeout) as response:
            return response.status == 200 and json.loads(response.read()).get("ok") is True
    except (urllib.error.URLError, OSError, ValueError):
        return False


def wait_until(check, seconds, what):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(1.5)
    raise SystemExit(f"Timed out waiting for {what}.")


def publish(api, space, payload):
    api.upload_file(
        path_or_fileobj=json.dumps(payload, indent=2).encode(),
        path_in_repo=REGISTRY_FILE,
        repo_id=space,
        repo_type="space",
        commit_message=f"Model {'online' if payload['url'] else 'offline'}",
    )


def start_server(port, cors, use_docker):
    env = {**os.environ, "SARTHLLM_CORS_ORIGIN": cors, "SARTHLLM_PORT": str(port)}
    if use_docker:
        if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
            raise SystemExit("Docker is not running. Start Docker Desktop, or use --no-docker.")
        subprocess.run(["docker", "compose", "up", "-d", "--build"], cwd=ROOT, env=env, check=True)
        return None
    command = [
        sys.executable,
        "scripts/serve_frontend.py",
        "--port",
        str(port),
        "--cors-origin",
        cors,
    ]
    return subprocess.Popen(command, cwd=ROOT, env=env)


def stop_server(process, use_docker):
    if use_docker:
        subprocess.run(["docker", "compose", "stop"], cwd=ROOT, check=False)
    elif process is not None:
        process.terminate()


def find_cloudflared():
    """Path to cloudflared: on PATH, else its default install folder (a terminal opened before the install
    does not have it on PATH yet)."""
    found = shutil.which("cloudflared")
    if found:
        return found
    candidates = [
        Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
        / "cloudflared"
        / "cloudflared.exe",
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
        / "cloudflared"
        / "cloudflared.exe",
        Path(os.environ.get("LOCALAPPDATA", ""))
        / "Microsoft"
        / "WinGet"
        / "Links"
        / "cloudflared.exe",
        Path("/opt/homebrew/bin/cloudflared"),
        Path("/usr/local/bin/cloudflared"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def open_tunnel(port, executable="cloudflared"):
    """Starts cloudflared and returns (process, public URL); raises RuntimeError with its last lines."""
    process = subprocess.Popen(
        [executable, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail = []
    deadline = time.monotonic() + 60
    for line in process.stdout:
        url = parse_tunnel_url(line)
        if url:
            return process, url
        tail = (tail + [line.strip()])[-3:]
        if time.monotonic() > deadline:
            break
    process.terminate()
    raise RuntimeError("cloudflared did not report a tunnel address: " + " | ".join(tail))


def open_tunnel_with_retry(port, executable="cloudflared", attempts=4, wait=20):
    """Quick tunnels are rate limited (HTTP 429) and the request sometimes times out: retry with backoff."""
    for attempt in range(1, attempts + 1):
        try:
            return open_tunnel(port, executable)
        except RuntimeError as error:
            if attempt == attempts:
                raise SystemExit(str(error)) from error
            print(f"Tunnel attempt {attempt} failed ({error}); retrying in {wait * attempt}s ...")
            time.sleep(wait * attempt)


def main(args):
    load_env(ROOT / ".env")
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set (environment or .env).")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    if args.mark_offline:
        publish(api, args.space, registry_payload(None))
        print("Published: model offline.")
        return
    cloudflared = find_cloudflared()
    if not cloudflared:
        raise SystemExit(
            "cloudflared not found. Install it: winget install --id Cloudflare.cloudflared "
            "(Windows) or brew install cloudflared (macOS), then reopen the terminal."
        )

    local = f"http://127.0.0.1:{args.port}"
    use_docker = not args.no_docker
    server = tunnel = None
    stop = {"now": False}

    def request_stop(*_):
        stop["now"] = True

    signal.signal(signal.SIGINT, request_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, request_stop)
    try:
        print("Starting the server ...")
        server = start_server(args.port, args.cors, use_docker)
        wait_until(lambda: health_ok(local), 180, "the local server")
        print("Opening the tunnel ...")
        tunnel, url = open_tunnel_with_retry(args.port, cloudflared)
        wait_until(lambda: health_ok(url), 90, "the tunnel to answer")
        publish(api, args.space, registry_payload(url))
        print(
            f"\nONLINE: {url}\nThe dashboard now shows 'Model online'. Press Ctrl+C to go offline.\n"
        )
        while not stop["now"] and tunnel.poll() is None:
            time.sleep(1)
        if tunnel.poll() is not None:
            print("The tunnel process exited.")
    finally:
        print("Going offline ...")
        try:
            publish(api, args.space, registry_payload(None))
        except Exception as error:  # still stop everything even if the Hub call fails
            print(f"Could not publish the offline marker: {error}. Run with --mark-offline.")
        if tunnel is not None:
            tunnel.terminate()
        if not args.keep_server:
            stop_server(server, use_docker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Put the playground online from this PC through a Cloudflare quick tunnel"
    )
    parser.add_argument("--space", default=DEFAULT_SPACE, help="HF Space that holds api.json")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--cors", default=DEFAULT_CORS, help="origin(s) allowed to call the API")
    parser.add_argument("--no-docker", action="store_true", help="run serve_frontend.py directly")
    parser.add_argument(
        "--keep-server", action="store_true", help="leave the server running on exit"
    )
    parser.add_argument(
        "--mark-offline", action="store_true", help="only publish the offline marker"
    )
    main(parser.parse_args())
