# Runbook: run the dashboard and playground in Docker

Use this to run the site plus the generation API without installing Python or Node.

## Run

```bash
docker compose up --build        # http://localhost:8000
```

or without compose:

```bash
docker build -t sarthllm .
docker run --rm -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" -e HF_TOKEN sarthllm
```

`make docker-build` and `make docker-run` wrap the same commands.

## Weights

The image has none, and the trained checkpoints are in private repos. Train your own
([Kaggle runbook](kaggle.md)) or use your own Hub repo ([getting started](../getting-started.md#weights)).

| Mode | Where the container looks | If missing |
|---|---|---|
| Base model | `artifacts/runs/pretrain2/best.pt` (mounted) | downloads from the private Hub repo; needs `HF_TOKEN` |
| Editor (SFT) | `artifacts/runs/sft2/best.pt` (mounted) | the playground reports "no weights" for this mode |

`HF_TOKEN` is read from your shell or `.env` (compose interpolation). Only this one variable enters
the container; `KAGGLE_*` never do.

## Check it works

```bash
curl http://localhost:8000/api/health     # JSON with the loaded models
docker compose ps                         # STATUS should become "healthy"
docker compose logs app                   # shows which weights were loaded
```

## Troubleshooting

- **`unhealthy`:** open the logs. The server starts in a few seconds; the model loads lazily on the
  first generation request, so health does not wait for it.
- **First generation request is slow:** the model is loading (and downloading if not mounted). CPU
  generation is slow by design; keep the max-token setting small.
- **`No weights available for mode 'sft'`:** mount the folder that contains
  `runs/sft2/best.pt`, or copy it from the SFT Hub repo into `artifacts/runs/sft2/`.
- **Build fails on the CPU torch step:** check network access to `download.pytorch.org`.

To share this container with others through a free tunnel, see [go live](go-live.md).

The reasoning is in [ADR-0017](../adr/0017-docker-and-ci-quality-gates.md).
