# Pushes the SarthLLM Kaggle kernels, checks their status and pulls their outputs into artifacts/.
# Usage: python scripts/kaggle_run.py [--dry-run] push|status|pull ...   (see docs/runbooks/kaggle.md)
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE_DIR = ROOT / "kaggle"
BUILD_DIR = ROOT / "artifacts" / "kaggle_build"
STAGING_DIR = ROOT / "artifacts" / "kaggle_output"
STAGES = ("pretrain", "pretrain2", "sft", "eval")
PLACEHOLDER_USER = "<KAGGLE_USERNAME>"

# kernel output files (relative to artifacts/) that `pull` copies into the repo
PULL_PATTERNS = {
    "pretrain": ["runs/pretrain/metrics.jsonl", "runs/pretrain/best.pt"],
    "pretrain2": ["runs/pretrain2/metrics.jsonl", "runs/pretrain2/best.pt"],
    "sft": ["runs/sft/metrics.jsonl", "runs/sft/best.pt", "sft/*.jsonl", "sft/meta.json"],
    "eval": ["eval/*.json"],
}


class KaggleError(RuntimeError):
    pass


def load_dotenv(path=ROOT / ".env", environ=None):
    # tiny .env reader; never overrides variables that are already set
    environ = os.environ if environ is None else environ
    if not Path(path).exists():
        return
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip().removeprefix("export ")
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip("\"'")
        if value:
            environ.setdefault(key.strip(), value)


def get_username(environ, dry_run=False):
    user = environ.get("KAGGLE_USERNAME", "").strip()
    if not user:
        if dry_run:
            return PLACEHOLDER_USER
        raise KaggleError(
            "KAGGLE_USERNAME is not set. Put it in .env or the environment (see docs/runbooks/kaggle.md)."
        )
    return user


def check_credentials(environ):
    missing = [k for k in ("KAGGLE_USERNAME", "KAGGLE_KEY") if not environ.get(k, "").strip()]
    if missing:
        raise KaggleError(
            f"missing {', '.join(missing)}. Create a token at https://www.kaggle.com/settings and put the "
            "values in .env or the environment (see docs/runbooks/kaggle.md)."
        )


def kernel_slug(stage):
    return f"sarthllm-{stage}"


def render_metadata(stage, username):
    return {
        "id": f"{username}/{kernel_slug(stage)}",
        "title": kernel_slug(stage),
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "true",
        "dataset_sources": [],
        "competition_sources": [],
        # the eval kernel mounts the SFT kernel's output to find best.pt
        "kernel_sources": [f"{username}/{kernel_slug('sft')}"] if stage == "eval" else [],
    }


def render_script(stage):
    template = (KAGGLE_DIR / "kernel.py").read_text(encoding="utf-8")
    placeholder = 'STAGE = "__STAGE__"'
    if placeholder not in template:
        raise KaggleError("kaggle/kernel.py lost its STAGE placeholder")
    return template.replace(placeholder, f'STAGE = "{stage}"')


class KaggleCLI:
    # thin wrapper around the `kaggle` executable so tests can replace it
    def __init__(self, environ=None, dry_run=False, runner=subprocess.run):
        self.environ = dict(os.environ if environ is None else environ)
        self.dry_run = dry_run
        self.runner = runner

    def run(self, args):
        command = ["kaggle", *args]
        if self.dry_run:
            print("[dry-run] " + " ".join(command))
            return 0
        check_credentials(self.environ)
        if self.runner is subprocess.run and shutil.which("kaggle") is None:
            raise KaggleError(
                "the `kaggle` CLI is not installed: run `pip install kaggle` (see the runbook)."
            )
        result = self.runner(command, env=self.environ, check=False)
        if result.returncode != 0:
            raise KaggleError(
                f"`kaggle {' '.join(args)}` failed with exit code {result.returncode}"
            )
        return result.returncode


def cmd_push(cli, stage, environ):
    username = get_username(environ, cli.dry_run)
    meta = render_metadata(stage, username)
    build = BUILD_DIR / stage
    if cli.dry_run:
        print(f"[dry-run] would write {build / 'kernel.py'} and {build / 'kernel-metadata.json'}:")
        print(json.dumps(meta, indent=2))
    else:
        check_credentials(cli.environ)
        build.mkdir(parents=True, exist_ok=True)
        (build / "kernel.py").write_text(render_script(stage), encoding="utf-8", newline="\n")
        (build / "kernel-metadata.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
    cli.run(["kernels", "push", "-p", str(build)])


def cmd_status(cli, stages, environ):
    username = get_username(environ, cli.dry_run)
    for stage in stages:
        cli.run(["kernels", "status", f"{username}/{kernel_slug(stage)}"])


def copy_outputs(stage, staging, artifacts):
    # staging mirrors /kaggle/working, so files sit under <staging>/artifacts/...
    copied = []
    for pattern in PULL_PATTERNS[stage]:
        for source in sorted((staging / "artifacts").glob(pattern)):
            target = artifacts / source.relative_to(staging / "artifacts")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            copied.append(target)
    return copied


def cmd_pull(cli, stages, environ):
    username = get_username(environ, cli.dry_run)
    for stage in stages:
        staging = STAGING_DIR / stage
        if not cli.dry_run:
            shutil.rmtree(staging, ignore_errors=True)  # never re-copy files from an older pull
        cli.run(["kernels", "output", f"{username}/{kernel_slug(stage)}", "-p", str(staging)])
        if cli.dry_run:
            for pattern in PULL_PATTERNS[stage]:
                print(
                    f"[dry-run] would copy {staging / 'artifacts' / pattern} -> {ROOT / 'artifacts' / pattern}"
                )
            continue
        copied = copy_outputs(stage, staging, ROOT / "artifacts")
        if not copied:
            print(
                f"warning: no expected outputs found for {stage} in {staging} (did the kernel finish?)"
            )
        for path in copied:
            print(f"pulled {path.relative_to(ROOT)}")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="print the kaggle commands without running them"
    )
    # also accepted after the subcommand, e.g. `push sft --dry-run`
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--dry-run", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS
    )
    sub = parser.add_subparsers(dest="command", required=True)
    push = sub.add_parser("push", parents=[common], help="render the kernel and push it to Kaggle")
    push.add_argument("stage", choices=STAGES)
    for name in ("status", "pull"):
        p = sub.add_parser(name, parents=[common])
        p.add_argument("stage", nargs="?", choices=STAGES, help="default: all stages")
    return parser


def main(argv=None, environ=None, cli=None):
    args = build_parser().parse_args(argv)
    if environ is None:
        load_dotenv()
        environ = os.environ
    cli = cli or KaggleCLI(environ, dry_run=args.dry_run)
    try:
        if args.command == "push":
            cmd_push(cli, args.stage, environ)
        else:
            stages = [args.stage] if args.stage else list(STAGES)
            (cmd_status if args.command == "status" else cmd_pull)(cli, stages, environ)
    except KaggleError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
