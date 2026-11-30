# Tests for scripts/kaggle_run.py with a fake kaggle runner: no network, no credentials.
import importlib.util
import json
import re
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "kaggle_run.py"
spec = importlib.util.spec_from_file_location("kaggle_run", SCRIPT)
kr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kr)

ENV = {"KAGGLE_USERNAME": "someone", "KAGGLE_KEY": "not-a-real-key"}


class FakeRunner:
    def __init__(self, code=0, on_call=None):
        self.calls, self.code, self.on_call = [], code, on_call

    def __call__(self, command, env=None, check=False):
        self.calls.append((command, env))
        if self.on_call:
            self.on_call(command)
        return SimpleNamespace(returncode=self.code)


@pytest.fixture(autouse=True)
def tmp_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(kr, "BUILD_DIR", tmp_path / "build")
    monkeypatch.setattr(kr, "STAGING_DIR", tmp_path / "staging")


def test_push_renders_stage_and_calls_cli(tmp_path):
    runner = FakeRunner()
    cli = kr.KaggleCLI(ENV, runner=runner)
    assert kr.main(["push", "sft"], environ=ENV, cli=cli) == 0
    command, env = runner.calls[0]
    assert command == ["kaggle", "kernels", "push", "-p", str(tmp_path / "build" / "sft")]
    assert env["KAGGLE_KEY"] == "not-a-real-key"
    meta = json.loads((tmp_path / "build" / "sft" / "kernel-metadata.json").read_text())
    assert meta["id"] == "someone/sarthllm-sft" and meta["enable_gpu"] == "true"
    script = (tmp_path / "build" / "sft" / "kernel.py").read_text()
    assert 'STAGE = "sft"' in script and "__STAGE__" not in script


def test_eval_kernel_mounts_sft_output():
    assert kr.render_metadata("eval", "u")["kernel_sources"] == ["u/sarthllm-sft"]
    assert kr.render_metadata("pretrain", "u")["kernel_sources"] == []


def test_missing_credentials_fail_clearly(capsys):
    runner = FakeRunner()
    cli = kr.KaggleCLI({}, runner=runner)
    assert kr.main(["status"], environ={}, cli=cli) == 1
    assert "KAGGLE_USERNAME" in capsys.readouterr().err
    assert runner.calls == []


def test_missing_key_blocks_push(capsys):
    env = {"KAGGLE_USERNAME": "someone"}
    cli = kr.KaggleCLI(env, runner=FakeRunner())
    assert kr.main(["push", "eval"], environ=env, cli=cli) == 1
    assert "KAGGLE_KEY" in capsys.readouterr().err


def test_dry_run_prints_and_runs_nothing(capsys, tmp_path):
    runner = FakeRunner()
    cli = kr.KaggleCLI({}, dry_run=True, runner=runner)
    assert kr.main(["--dry-run", "push", "sft"], environ={}, cli=cli) == 0
    out = capsys.readouterr().out
    assert "kaggle kernels push" in out and "<KAGGLE_USERNAME>/sarthllm-sft" in out
    assert runner.calls == [] and not (tmp_path / "build").exists()


def test_cli_failure_is_reported(capsys):
    cli = kr.KaggleCLI(ENV, runner=FakeRunner(code=1))
    assert kr.main(["status", "sft"], environ=ENV, cli=cli) == 1
    assert "failed" in capsys.readouterr().err


def test_pull_copies_outputs_into_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(kr, "ROOT", tmp_path / "repo")
    (tmp_path / "repo").mkdir()

    def fake_download(command):
        staging = Path(command[command.index("-p") + 1])
        for rel in ("runs/sft/metrics.jsonl", "runs/sft/best.pt", "runs/sft/ignored.txt"):
            path = staging / "artifacts" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x")

    cli = kr.KaggleCLI(ENV, runner=FakeRunner(on_call=fake_download))
    assert kr.main(["pull", "sft"], environ=ENV, cli=cli) == 0
    sft = tmp_path / "repo" / "artifacts" / "runs" / "sft"
    assert (sft / "metrics.jsonl").exists() and (sft / "best.pt").exists()
    assert not (sft / "ignored.txt").exists()


def test_load_dotenv_does_not_override(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("# c\nKAGGLE_USERNAME=fromfile\nKAGGLE_KEY='k'\nHF_TOKEN=\n")
    environ = {"KAGGLE_USERNAME": "fromenv"}
    kr.load_dotenv(env_file, environ)
    assert environ == {"KAGGLE_USERNAME": "fromenv", "KAGGLE_KEY": "k"}


def test_kernel_template_has_no_secrets_and_valid_syntax():
    text = (kr.KAGGLE_DIR / "kernel.py").read_text()
    compile(kr.render_script("pretrain"), "kernel.py", "exec")
    assert "UserSecretsClient" in text and not re.search(r"hf_[A-Za-z0-9]{20,}", text)


def test_dry_run_flag_after_subcommand():
    assert kr.build_parser().parse_args(["push", "sft", "--dry-run"]).dry_run is True
    assert kr.build_parser().parse_args(["--dry-run", "pull"]).dry_run is True


def test_pull_patterns_match_kernel_outputs():
    kernel = runpy.run_path(str(kr.KAGGLE_DIR / "kernel.py"), run_name="kernel_under_test")
    assert kernel["OUTPUTS"] == kr.PULL_PATTERNS


def test_pull_ignores_stale_staging(tmp_path, monkeypatch):
    monkeypatch.setattr(kr, "ROOT", tmp_path / "repo")
    stale = tmp_path / "staging" / "sft" / "artifacts" / "runs" / "sft" / "best.pt"
    stale.parent.mkdir(parents=True)
    stale.write_text("old")
    cli = kr.KaggleCLI(ENV, runner=FakeRunner())  # download produces nothing
    assert kr.main(["pull", "sft"], environ=ENV, cli=cli) == 0
    assert not (tmp_path / "repo" / "artifacts" / "runs" / "sft" / "best.pt").exists()
