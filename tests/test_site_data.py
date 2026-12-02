# The website reads one generated file. These tests pin its contract so the UI cannot silently break.
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_builder():
    spec = importlib.util.spec_from_file_location(
        "build_site_data", ROOT / "scripts" / "build_site_data.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_summarize_sft_run_empty():
    assert load_builder().summarize_sft_run([], {}) == {"steps": 0, "is_full": False}


def test_summarize_sft_run_finds_the_best_validation_point():
    runs = [
        {"step": 10, "train_loss": 2.0},
        {"step": 50, "train_loss": 1.5, "val_loss": 1.4},
        {"step": 100, "train_loss": 1.2, "val_loss": 0.9},
        {"step": 150, "train_loss": 1.1, "val_loss": 1.0},
    ]
    summary = load_builder().summarize_sft_run(runs, {"batch_size": 8, "grad_accum_steps": 2})
    assert summary["best_step"] == 100
    assert summary["best_val_loss"] == 0.9
    assert summary["first_val_loss"] == 1.4
    assert summary["final_val_loss"] == 1.0
    assert summary["examples_seen"] == 150 * 8 * 2
    assert summary["is_full"] is False  # fewer than 1000 steps is a smoke run


def test_summarize_sft_run_marks_long_runs_as_full():
    runs = [{"step": 1000, "train_loss": 1.0, "val_loss": 0.9}]
    assert load_builder().summarize_sft_run(runs, {"batch_size": 8})["is_full"] is True


def test_committed_project_json_has_every_section_the_pages_read():
    data = json.loads((ROOT / "apps/web/src/data/project.json").read_text(encoding="utf-8"))
    for section in ["project", "model", "data", "training", "evaluation", "samples", "sft"]:
        assert section in data, section
    assert data["model"]["parameter_total"] == 124_439_808
    assert "run" in data["sft"]
    assert "sft_final" in data["evaluation"]
