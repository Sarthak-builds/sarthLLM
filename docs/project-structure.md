# Project structure

SarthLLM is a light monorepo ([ADR-0001](adr/0001-monorepo-python-plus-web.md)): the Python package
lives at the repository root, the web app in `apps/web`, and the two meet only through the generated
`apps/web/src/data/project.json`.

```
sarthllm/
├── README.md                    project overview, results, quickstart
├── GLOSSARY.md                  project vocabulary (use these terms)
├── CONTRIBUTING.md              development workflow and checks
├── SECURITY.md                  secrets policy, reporting
├── pyproject.toml               Python package, dev extras, ruff/pytest settings
├── uv.lock                      locked Python dependencies
├── package.json                 npm workspace root (workspaces: apps/*), web:* scripts
├── package-lock.json            locked Node dependencies
├── LICENSE                      MIT
├── Dockerfile                   CPU image: builds the site, serves it and the playground API
├── docker-compose.yml           run the image with ./artifacts mounted and only HF_TOKEN passed
├── .dockerignore                keeps secrets, data and node_modules out of the build
├── Makefile                     setup, lint, test, e2e, docker-build, ci
├── .pre-commit-config.yaml      ruff, ruff-format, gitleaks hooks
├── .github/workflows/ci.yml     CI: python, web, docker, secret scan
├── .env.example                 names of required environment variables (no values)
├── skills-lock.json             versions of the project agent skills
│
├── configs/                     single source of truth for settings
│   ├── data.yaml                download and shard-building settings
│   ├── train.yaml               pretraining settings
│   └── sft.yaml                 SFT tasks, noise ranges, mix, sizes, training settings
│
├── src/sarthllm/                the Python package
│   ├── data/                    tokenizer, shards, dataset, download/build pipeline, Hub push
│   ├── model/                   config, layers, attention, transformer, llm, generate, load
│   ├── train/                   loss, optimizer + schedule, checkpoints, Hub sync, pretrain loop
│   ├── eval/                    HellaSwag scoring
│   └── sft/                     noise, prompt format, data builder, dataset, trainer, metrics
│
├── scripts/                     standalone commands (never imported by the package)
│   ├── check_raw.py             verify the downloaded parquet
│   ├── check_loader.py          verify shards -> windows -> batches
│   ├── check_run.py             inspect checkpoints and metrics in the runs repo
│   ├── embeddings.py            token-id / embedding sanity check
│   ├── sample.py                generate text from weights, write samples.json
│   ├── evaluate.py              held-out loss and HellaSwag, write results JSON
│   ├── evaluate_sft.py          SFT metrics and baselines
│   ├── build_site_data.py       configs + artifacts -> apps/web/src/data/project.json
│   └── serve_frontend.py        local server with the /api/generate playground endpoint
│
├── tests/                       pytest suite using tiny synthetic shards (model, data, io, sft)
│
├── apps/
│   └── web/                     Vite + React 19 + TypeScript + Tailwind v4 + shadcn
│       ├── src/
│       │   ├── pages/           home, architecture (pipeline, model), data, training,
│       │   │                    evaluation, playground
│       │   ├── components/      app shell and shadcn/ui primitives
│       │   ├── data/            project.json (generated), types.ts, useProject.ts
│       │   └── lib/             formatting and utility helpers
│       ├── e2e/                 Playwright smoke test
│       └── public/              static assets
│
├── docs/
│   ├── README.md                documentation index
│   ├── architecture.md          system diagram and pipeline
│   ├── getting-started.md       run your own copy: setups, env vars, weights, live links
│   ├── commands.md              every command in one place
│   ├── project-structure.md     this file
│   ├── adr/                     architecture decision records (template + 0001-0019)
│   ├── runbooks/                procedures: Kaggle, Docker, deploy, go live
│   ├── designdecisions.md       legacy id -> ADR map
│   ├── designdecisions-detail.md  original long-form catalogue
│   ├── metadata.md              run-001 settings, logs, results
│   ├── evaluation_review.md     evaluation write-up
│   ├── instruction_tuning.md    SFT design and results
│   ├── data/ model/ scripts/ 01-python-setup/   topic guides
│
├── .claude/skills/              project agent skills (domain-modeling, tdd, shadcn, ...)
│
├── artifacts/                   GENERATED, gitignored except eval summaries as noted below
│   ├── raw/                     downloaded FineWeb-Edu parquet
│   ├── data/fineweb_edu/        uint16 shards + meta.json
│   ├── runs/pretrain/           checkpoints, best.pt, metrics.jsonl
│   └── eval/                    base_results.json, samples.json, sft_smoke_results.json
│
└── kaggle/                      (added by the Kaggle workstream) notebook/script and helpers
```

## Where does a change go?

| I want to ... | Edit |
|---|---|
| Change a hyperparameter | `configs/*.yaml` (never hard-code it) |
| Change the model shape | `src/sarthllm/model/config.py`, and read [ADR-0002](adr/0002-gpt2-small-from-scratch.md) first |
| Add a cleanup task or noise | `src/sarthllm/sft/noise.py`, `configs/sft.yaml`, tests |
| Add an evaluation | `src/sarthllm/eval/`, a script in `scripts/`, then `build_site_data.py` |
| Change a site page | `apps/web/src/pages/<area>/` |
| Change what the site shows | `scripts/build_site_data.py` and `apps/web/src/data/types.ts` together |
| Record a decision | a new file in `docs/adr/` |
| Add a term | `GLOSSARY.md` |

Rules of thumb: importable logic goes in `src/sarthllm/` with a test; one-off commands go in
`scripts/`; numbers live in configs or generated artifacts, not in prose or components.
