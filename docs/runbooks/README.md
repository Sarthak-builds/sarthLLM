# Runbooks

Step-by-step operational procedures. A runbook says what to run and what "good" looks like; the
reasons behind it are in the [ADRs](../adr/README.md).

| Runbook | Use it when | Status |
|---|---|---|
| [Kaggle training and SFT](kaggle.md) | You want to run pretraining or fine-tuning on a free Kaggle T4 | added by the Kaggle workstream |
| [Go live](go-live.md) | You want people to try the playground from your PC (Docker + free tunnel) | available |
| [Deploy](deploy.md) | You want the site on Vercel and the playground on a Hugging Face Space | available |
| [Docker](docker.md) | You want the site and playground without installing Python or Node | available |
| [Python setup](../01-python-setup/README.md) | First-time local environment with `uv` | available |
| [Scripts reference](../scripts/README.md) | You want to know what each file in `scripts/` does | available |

Secrets are referred to by name only (`HF_TOKEN`, `KAGGLE_USERNAME`, `KAGGLE_KEY`); see
[`SECURITY.md`](../../SECURITY.md).

## Quick recipes

**Rebuild the website data after a run or evaluation**

```bash
uv run python scripts/build_site_data.py
npm run web:dev
```

**Run the full local check suite**

```bash
uv run --extra dev pytest -q
uv run --extra dev ruff check src scripts tests
npm install
npm run web:typecheck && npm run web:lint && npm run web:test
```

**Resume an interrupted pretraining run**

Start the same command again with the same `HF_TOKEN`. The newest checkpoint in the runs repo is
pulled automatically; if a [locked setting](../../GLOSSARY.md) changed, the run refuses to start and
names the setting ([ADR-0009](../adr/0009-checkpoints-hub-sync-and-resume.md)).
