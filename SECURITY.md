# Security policy

## Secrets

SarthLLM uses three credentials. They are referred to by **name only** anywhere in the repository.

| Variable | Purpose | Where it lives |
|---|---|---|
| `HF_TOKEN` | Hugging Face access: dataset and checkpoint repos (read; write for training) | local `.env`, Kaggle secret |
| `KAGGLE_USERNAME` | Kaggle API account name for launching runs | local `.env` |
| `KAGGLE_KEY` | Kaggle API key | local `.env` |

Rules:

1. **Never commit a secret value.** `.env` is gitignored; copy `.env.example` to `.env` and fill it in
   locally. `.env.example` contains names only.
2. **Never put a secret in** code, YAML configs, notebooks (including outputs), logs, docs, commit
   messages, PR descriptions, screenshots, or generated site data.
3. **Use the least privilege.** Create a read-only `HF_TOKEN` for anything that only downloads (for
   example local evaluation). Use a write token only for training or uploads.
4. **On Kaggle** supply secrets through Kaggle Secrets, never as plain text in a notebook cell.
5. **Fail clearly.** Scripts that need a credential read it from the environment and stop with a message
   that names the missing variable, without printing its value.

If a secret is ever committed or pasted somewhere public: revoke it immediately in the provider's
settings (Hugging Face: *Settings -> Access Tokens*; Kaggle: *Settings -> API -> Expire token*), create a
new one, and then remove it from the repository history. Removing it from history alone is not enough.

## Data and models

The tokenized dataset and checkpoints are stored in **private** Hugging Face repositories
([ADR-0016](docs/adr/0016-secrets-and-private-hub-repos.md)). Before making any of them public, add a
model/dataset card and confirm the license: FineWeb-Edu is released under ODC-By 1.0.

The local server (`scripts/serve_frontend.py`) is for development on `127.0.0.1`. Do not expose it to
a network: it runs model inference on request and has no authentication or rate limit.

## Reporting a vulnerability

Please do not open a public issue for security problems. Report privately through GitHub's
*Security -> Report a vulnerability* on [Sarthak-builds/sarthLLM](https://github.com/Sarthak-builds/sarthLLM/security),
or contact the maintainer through their GitHub profile. Include what you found, how to reproduce it
and what you expect the impact to be. This is a hobby research project with a single maintainer, so
there is no response-time guarantee, but reports are taken seriously.

## Supported versions

Only the current `main` branch is supported.
