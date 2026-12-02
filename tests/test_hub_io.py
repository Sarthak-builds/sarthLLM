# Hub upload/download helpers and the raw-data downloader, with the Hub client mocked (no network).
from types import SimpleNamespace

import pytest
import yaml

from sarthllm.data.pipeline import download_raw, hub_io


class FakeApi:
    def __init__(self):
        self.calls = []

    def create_repo(self, repo_id, **kwargs):
        self.calls.append(("create_repo", repo_id, kwargs))

    def upload_folder(self, **kwargs):
        self.calls.append(("upload_folder", kwargs))


def test_push_creates_a_private_dataset_repo_then_uploads(monkeypatch, tmp_path):
    api = FakeApi()
    monkeypatch.setattr(hub_io, "HfApi", lambda: api)
    hub_io.push(str(tmp_path), "user/data")
    assert api.calls[0] == (
        "create_repo",
        "user/data",
        {"repo_type": "dataset", "private": True, "exist_ok": True},
    )
    assert api.calls[1][1]["folder_path"] == str(tmp_path)
    assert api.calls[1][1]["repo_type"] == "dataset"


def test_public_flag_makes_the_repo_public(monkeypatch, tmp_path):
    api = FakeApi()
    monkeypatch.setattr(hub_io, "HfApi", lambda: api)
    hub_io.main(
        SimpleNamespace(
            pull=False, repo_id="user/data", folder=str(tmp_path), local_dir=None, public=True
        )
    )
    assert api.calls[0][2]["private"] is False


def test_pull_downloads_into_local_dir(monkeypatch, tmp_path, capsys):
    seen = {}

    def fake_snapshot(repo_id, repo_type, local_dir):
        seen.update(repo_id=repo_id, repo_type=repo_type, local_dir=local_dir)
        return local_dir

    monkeypatch.setattr(hub_io, "snapshot_download", fake_snapshot)
    hub_io.main(
        SimpleNamespace(
            pull=True, repo_id="user/data", folder="default", local_dir=str(tmp_path), public=False
        )
    )
    assert seen == {"repo_id": "user/data", "repo_type": "dataset", "local_dir": str(tmp_path)}
    assert str(tmp_path) in capsys.readouterr().out


def write_config(tmp_path, raw_files=2):
    path = tmp_path / "data.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "dataset": "org/ds",
                "raw_prefix": "sample/10BT/",
                "raw_files": raw_files,
                "raw_dir": str(tmp_path / "raw"),
            }
        )
    )
    return str(path)


def fake_tree(*names):
    return [SimpleNamespace(path=name, size=1_000_000_000) for name in names]


def test_download_raw_takes_the_first_n_parquet_files_in_order(monkeypatch, tmp_path):
    tree = fake_tree("sample/10BT/b.parquet", "sample/10BT/a.parquet", "sample/10BT/readme.md")
    monkeypatch.setattr(
        download_raw,
        "HfApi",
        lambda: SimpleNamespace(list_repo_tree=lambda *a, **k: tree),
    )
    downloaded = []
    monkeypatch.setattr(
        download_raw, "hf_hub_download", lambda repo, path, **kw: downloaded.append(path)
    )
    download_raw.main(write_config(tmp_path, raw_files=1))
    assert downloaded == ["sample/10BT/a.parquet"]


def test_download_raw_fails_clearly_when_no_parquet_files(monkeypatch, tmp_path):
    monkeypatch.setattr(
        download_raw,
        "HfApi",
        lambda: SimpleNamespace(list_repo_tree=lambda *a, **k: fake_tree("sample/10BT/readme.md")),
    )
    with pytest.raises(SystemExit, match="No parquet files"):
        download_raw.main(write_config(tmp_path))
