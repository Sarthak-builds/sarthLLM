# build_shards on a tiny local parquet with a fake tokenizer: shards, meta.json, resume, atomic write.
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from sarthllm.data.pipeline import build_shards

EOT = 50256


def fake_encode_docs(texts, num_threads=4):
    # one token per character (its code point mod 1000), then EOT
    return [[ord(c) % 1000 for c in t] + [EOT] for t in texts]


@pytest.fixture(autouse=True)
def fake_tokenizer(monkeypatch):
    monkeypatch.setattr(build_shards, "encode_docs", fake_encode_docs)


def make_setup(tmp_path, docs_per_file=(6, 6), **overrides):
    raw = tmp_path / "raw"
    raw.mkdir(parents=True)
    for index, count in enumerate(docs_per_file):
        texts = [f"f{index}d{i}" + "x" * 8 for i in range(count)]  # 12 chars -> 13 tokens each
        pq.write_table(pa.table({"text": texts}), raw / f"part_{index}.parquet")
    cfg = {
        "raw_dir": str(raw),
        "text_field": "text",
        "out_dir": str(tmp_path / "out"),
        "shard_tokens": 26,
        "target_tokens": 10_000,
        "min_chars": 5,
        "batch_docs": 2,
        "num_threads": 1,
    }
    cfg.update(overrides)
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path, tmp_path / "out"


def load_meta(out):
    return json.loads((out / "meta.json").read_text())


def read_all_tokens(out):
    meta = load_meta(out)
    return np.concatenate([np.fromfile(out / s["file"], dtype=np.uint16) for s in meta["shards"]])


def test_writes_shards_and_consistent_meta(tmp_path):
    cfg, out = make_setup(tmp_path)
    build_shards.main(cfg)
    meta = load_meta(out)
    assert meta["dtype"] == "uint16" and meta["eot_id"] == EOT and meta["tokenizer"] == "gpt2"
    assert meta["docs_consumed"] == 12
    assert meta["total_tokens"] == 12 * 13
    for shard in meta["shards"]:
        assert (out / shard["file"]).stat().st_size == shard["tokens"] * 2
    assert sum(s["tokens"] for s in meta["shards"]) == meta["total_tokens"]
    assert [s["file"] for s in meta["shards"]] == [
        f"shard_{i:03d}.bin" for i in range(len(meta["shards"]))
    ]
    tokens = read_all_tokens(out)
    assert int((tokens == EOT).sum()) == 12  # every doc ends with EOT
    assert tokens.dtype == np.uint16


def test_short_docs_are_dropped(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir(parents=True)
    pq.write_table(
        pa.table({"text": ["tiny", "long enough doc", "no", "another long doc"]}), raw / "a.parquet"
    )
    cfg, out = make_setup_existing(tmp_path, raw)
    build_shards.main(cfg)
    meta = load_meta(out)
    assert meta["docs_consumed"] == 4  # all docs consumed, but only the long ones tokenized
    assert int((read_all_tokens(out) == EOT).sum()) == 2


def make_setup_existing(tmp_path, raw):
    cfg = {
        "raw_dir": str(raw),
        "text_field": "text",
        "out_dir": str(tmp_path / "out"),
        "shard_tokens": 1000,
        "target_tokens": 10_000,
        "min_chars": 5,
        "batch_docs": 2,
        "num_threads": 1,
    }
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path, tmp_path / "out"


def test_stops_at_target_tokens(tmp_path):
    cfg, out = make_setup(tmp_path, target_tokens=40)
    build_shards.main(cfg)
    meta = load_meta(out)
    assert meta["total_tokens"] >= 40
    assert meta["docs_consumed"] < 12  # did not read the rest of the raw data


def test_rerun_after_completion_is_a_noop(tmp_path, capsys):
    cfg, out = make_setup(tmp_path, target_tokens=40)
    build_shards.main(cfg)
    before = load_meta(out), sorted(p.name for p in out.iterdir())
    build_shards.main(cfg)
    assert "already complete" in capsys.readouterr().out
    assert (load_meta(out), sorted(p.name for p in out.iterdir())) == before


def test_resume_picks_up_at_docs_consumed_without_duplicates(tmp_path):
    full_cfg, full_out = make_setup(tmp_path / "full")
    build_shards.main(full_cfg)
    expected = read_all_tokens(full_out)

    part_dir = tmp_path / "part"
    part_dir.mkdir()
    cfg, out = make_setup(part_dir, target_tokens=40)
    build_shards.main(cfg)  # stops early after a few shards
    partial = load_meta(out)
    assert 0 < partial["docs_consumed"] < 12

    raised = yaml.safe_load(cfg.read_text())
    raised["target_tokens"] = 10_000
    cfg.write_text(yaml.safe_dump(raised))
    build_shards.main(cfg)  # resume
    resumed = load_meta(out)
    assert resumed["docs_consumed"] == 12
    assert resumed["total_tokens"] == 12 * 13
    assert np.array_equal(read_all_tokens(out), expected)  # same stream as an uninterrupted run


def test_leftover_docs_are_flushed_when_raw_data_runs_out(tmp_path, capsys):
    cfg, out = make_setup(tmp_path, docs_per_file=(3,), shard_tokens=10_000)
    build_shards.main(cfg)
    meta = load_meta(out)
    assert len(meta["shards"]) == 1 and meta["total_tokens"] == 3 * 13
    assert "ran out" in capsys.readouterr().out


def test_missing_raw_files_exits(tmp_path):
    cfg, _ = make_setup(tmp_path)
    for p in (tmp_path / "raw").glob("*.parquet"):
        p.unlink()
    with pytest.raises(SystemExit, match="No parquet files"):
        build_shards.main(cfg)


def test_iter_texts_skips_across_files(tmp_path):
    make_setup(tmp_path, docs_per_file=(3, 3))
    paths = sorted((tmp_path / "raw").glob("*.parquet"))
    everything = list(build_shards.iter_texts(paths, "text"))
    assert len(everything) == 6
    assert list(build_shards.iter_texts(paths, "text", skip=4)) == everything[4:]
    assert list(build_shards.iter_texts(paths, "text", skip=3)) == everything[3:]
    assert list(build_shards.iter_texts(paths, "text", skip=6)) == []


def test_save_meta_is_atomic(tmp_path, monkeypatch):
    path = tmp_path / "meta.json"
    build_shards.save_meta(path, {"v": 1})
    assert json.loads(path.read_text()) == {"v": 1}
    assert not (tmp_path / "meta.json.tmp").exists()

    def crash(src, dst):
        raise OSError("crash before the swap")

    monkeypatch.setattr(build_shards.os, "replace", crash)
    with pytest.raises(OSError):
        build_shards.save_meta(path, {"v": 2})
    assert json.loads(path.read_text()) == {"v": 1}  # old meta survives intact
