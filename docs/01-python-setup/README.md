# 01. Python Setup, uv, Dependencies & Git

This doc covers setup from scratch: Python check, Git, environment/deps with pip-only vs uv-only, lockfiles, and syncing.

## 1. Check Python

```bash
python --version
```

Requires `>=3.10` (see `pyproject.toml`).

## 2. Git setup

| Command | What | Why |
| --- | --- | --- |
| `git init -b main` | Init repo with `main` branch | Modern default |
| `git add .` | Stage files | Prepare changes |
| `git status` | Check staged/untracked | Verify |
| `git commit -m "chore: initial setup"` | Commit | Save snapshot |

## 3. pip-only (traditional)

| Command | What | Why |
| --- | --- | --- |
| `python -m venv .venv` | Create virtual env | Isolate deps |
| `.venv\Scripts\activate` (CMD) / `.venv\Scripts\Activate.ps1` (PS) | Activate on Windows | Use venv Python/pip |
| `source .venv/bin/activate` (Linux/macOS) | Activate on Unix | Use venv Python/pip |
| `python -m pip install --upgrade pip` | Upgrade pip | Avoid install issues |
| `pip install -e .` | Editable install + runtime deps | Import package, edit live |
| `pip install -e ".[dev]"` | + dev deps (pytest, ruff, pre-commit) | Dev tools |
| `pip freeze > requirements.txt` | Lock versions | Reproducible without lockfile |
| `pip install -r requirements.txt` | Install from lock | Recreate env |
| `deactivate` | Exit env | Back to global |

## 4. uv-only (fast & modern)

| Command | What | Why |
| --- | --- | --- |
| `uv init` | Init project (creates/keeps `pyproject.toml`) | PEP 621 setup |
| `uv add <pkg>` | Add runtime dep; updates `pyproject.toml` + `uv.lock` | Declare intent + lock |
| `uv add --group dev <pkg>` | Add dev dep | Separate dev/runtime |
| `uv sync` | Install exact versions from `uv.lock` into `.venv/` | Reproducible, fast |
| `uv sync --group dev` | Include dev group | Full dev env |
| `uv sync --upgrade` | Update to allowed ranges; refresh lock | Refresh deps safely |
| Activate same as venv (`.venv\Scripts\activate` / `source .venv/bin/activate`) | Activate env | Use in shell |
| `uv run <cmd>` | Run inside env without activating | e.g. `uv run pytest` |
| `deactivate` | Exit env | Back to global |

## 5. uv.lock & pyproject.toml

- **`pyproject.toml`**: Human-readable manifest. Declares name, version, Python range, dependencies, optional groups, build config. This is the source of truth for "what we want".
- **`uv.lock`**: Machine-generated lockfile. Pins exact versions, sources, and transitive deps with hashes. This is the source of truth for "what to install".
- **Rule of thumb**: Edit `pyproject.toml` (or use `uv add/remove`). Never manually edit `uv.lock`. Commit both to Git.

## 6. Syncing explained

`uv sync` reads `uv.lock` (preferred) + `pyproject.toml` and installs exactly what's locked into `.venv`. If `uv.lock` is missing but `pyproject.toml` exists, uv will resolve and create a lock on first sync. If deps change in `pyproject.toml`, run `uv sync` (or `uv lock` + `uv sync`) to update `.venv`.

**Typical flow:**

```bash
# first time
uv sync --group dev
.venv\Scripts\activate  # Windows
# or source .venv/bin/activate (macOS/Linux)

# after pulling changes (someone updated lock)
uv sync --group dev
```

## 7. Gitignore notes (relevant)

- `.venv/`, `.env` — environments/secrets (never commit)
- `__pycache__/`, `*.pyc` — Python bytecode
- `*.egg-info/`, `build/`, `dist/` — packaging artifacts
- `.pytest_cache/`, `.ruff_cache/` — tool caches
- `artifacts/*` — data/checkpoints (gitignored), keep `artifacts/.gitkeep`
- `docs/` — local documentation (gitignored as per current setup)

**Tip:** Use `uv run` to avoid activating repeatedly (great for scripts/tests).

## 8. Hugging Face CLI

`huggingface_hub` already ships the `hf` CLI, so there is **no global installer** to run and no need to change the PowerShell execution policy.

| Command | What | Why |
| --- | --- | --- |
| `uv run hf auth login` | Store a read/write token | Needed for private repos, uploads, pulls |
| `uv run hf auth whoami` | Show the logged-in user | Verify before a push |
| `uv run hf upload <repo> <folder> --repo-type=dataset` | Upload a folder | Publish built shards |
| `uv run hf download <repo> --repo-type=dataset --local-dir <dir>` | Download a dataset repo | Get shards without rebuilding |
| `uv run hf version` | Show the CLI + hub version | Sanity check |

Notes:

- `uv run hf` runs against the project `.venv`, so the CLI version always matches `pyproject.toml` / `uv.lock`.
- **Visibility differs by path.** `pipeline/hub_io.py` creates repos **private** by default; `hf upload` against a new repo creates it **public**. Check with `repo_info(..., repo_type="dataset").private` before pushing anything you care about.
- Uploads resume — re-running `hf upload` skips files already present.
- Symlink warning on Windows: enable Developer Mode (or run as admin) if you want the HF cache to use symlinks instead of duplicating files.