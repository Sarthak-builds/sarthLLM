# Guards for the deployment and CI files: they parse, keep secrets out, and run the checks we promise.
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def test_dockerignore_keeps_secrets_and_big_files_out_of_the_image():
    lines = {line.strip() for line in read(".dockerignore").splitlines()}
    for must_exclude in [".env", ".git", "artifacts", "node_modules", "kaggle.json"]:
        assert must_exclude in lines, must_exclude


def test_dockerfile_runs_as_non_root_and_copies_no_secrets():
    text = read("Dockerfile")
    assert "USER app" in text
    assert "HEALTHCHECK" in text
    assert "--index-url https://download.pytorch.org/whl/cpu" in text
    copied = [line for line in text.splitlines() if line.startswith("COPY")]
    assert not any(".env" in line or "kaggle" in line for line in copied)


def test_compose_passes_only_the_hub_token_and_cors_origin():
    compose = yaml.safe_load(read("docker-compose.yml"))
    service = compose["services"]["app"]
    assert set(service["environment"]) == {"HF_TOKEN", "SARTHLLM_CORS_ORIGIN"}
    assert "env_file" not in service  # Kaggle keys in .env must never reach the container
    assert service["volumes"][0].endswith(":ro")


def test_ci_runs_the_promised_checks():
    jobs = yaml.safe_load(read(".github/workflows/ci.yml"))["jobs"]
    assert {"python", "web", "docker", "secrets"} <= set(jobs)
    python_steps = " ".join(step.get("run", "") for step in jobs["python"]["steps"])
    assert "ruff check" in python_steps
    assert "ruff format --check" in python_steps
    assert "pytest" in python_steps


def test_precommit_enforces_ruff_format():
    hooks = [
        hook["id"]
        for repo in yaml.safe_load(read(".pre-commit-config.yaml"))["repos"]
        for hook in repo["hooks"]
    ]
    assert "ruff" in hooks and "ruff-format" in hooks and "gitleaks" in hooks
