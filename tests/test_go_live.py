import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

SPEC = importlib.util.spec_from_file_location(
    "go_live", Path(__file__).resolve().parents[1] / "scripts" / "go_live.py"
)
go_live = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(go_live)


@pytest.mark.parametrize(
    "line, expected",
    [
        (
            "2026-12-03T10:00:00Z INF |  https://quiet-river-1234.trycloudflare.com  |",
            "https://quiet-river-1234.trycloudflare.com",
        ),
        ("Requesting new quick Tunnel on trycloudflare.com...", None),
        ('failed to request quick Tunnel: Post "https://api.trycloudflare.com/tunnel"', None),
        ("see https://www.cloudflare.com/docs for help", None),
        ("", None),
    ],
)
def test_parse_tunnel_url(line, expected):
    assert go_live.parse_tunnel_url(line) == expected


def test_registry_payload_online_and_offline():
    now = datetime(2026, 12, 3, 10, 0, 0, tzinfo=timezone.utc)
    assert go_live.registry_payload("https://x.trycloudflare.com", now) == {
        "url": "https://x.trycloudflare.com",
        "updated": "2026-12-03T10:00:00Z",
    }
    assert go_live.registry_payload(None, now)["url"] is None


def test_load_env_does_not_override_real_variables(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nHF_TOKEN=from_file\nOTHER="quoted"\nbad line\n', encoding="utf-8"
    )
    monkeypatch.setenv("HF_TOKEN", "from_environment")
    monkeypatch.delenv("OTHER", raising=False)
    go_live.load_env(env_file)
    assert go_live.os.environ["HF_TOKEN"] == "from_environment"
    assert go_live.os.environ["OTHER"] == "quoted"


def test_load_env_missing_file_is_fine(tmp_path):
    go_live.load_env(tmp_path / "missing.env")


def test_publish_uploads_api_json_to_the_space():
    api = MagicMock()
    go_live.publish(api, "user/space", {"url": None, "updated": "2026-12-03T10:00:00Z"})
    call = api.upload_file.call_args.kwargs
    assert call["path_in_repo"] == "api.json"
    assert call["repo_id"] == "user/space"
    assert call["repo_type"] == "space"
    assert json.loads(call["path_or_fileobj"])["url"] is None
    assert call["commit_message"] == "Model offline"


def test_mark_offline_needs_a_token(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(go_live, "ROOT", tmp_path)  # no .env here
    args = MagicMock(mark_offline=True, space="user/space")
    with pytest.raises(SystemExit, match="HF_TOKEN"):
        go_live.main(args)


def test_health_ok_is_false_when_nothing_listens():
    assert go_live.health_ok("http://127.0.0.1:9", timeout=0.5) is False


def test_command_line_help_runs():
    import subprocess
    import sys

    script = Path(__file__).resolve().parents[1] / "scripts" / "go_live.py"
    result = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "--mark-offline" in result.stdout


def test_find_cloudflared_prefers_path(monkeypatch):
    monkeypatch.setattr(go_live.shutil, "which", lambda name: "/usr/bin/cloudflared")
    assert go_live.find_cloudflared() == "/usr/bin/cloudflared"


def test_find_cloudflared_falls_back_to_the_default_install_folder(monkeypatch, tmp_path):
    exe = tmp_path / "cloudflared" / "cloudflared.exe"
    exe.parent.mkdir()
    exe.write_bytes(b"")
    monkeypatch.setattr(go_live.shutil, "which", lambda name: None)
    monkeypatch.setenv("PROGRAMFILES(X86)", str(tmp_path))
    assert go_live.find_cloudflared() == str(exe)


def test_find_cloudflared_returns_none_when_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(go_live.shutil, "which", lambda name: None)
    for var in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA"):
        monkeypatch.setenv(var, str(tmp_path))
    monkeypatch.setattr(go_live.Path, "is_file", lambda self: False)
    assert go_live.find_cloudflared() is None
