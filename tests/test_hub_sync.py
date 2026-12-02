# hub_sync against a fake in-memory HfApi: nothing touches the network, no real token is used.
import pytest

from sarthllm.train import hub_sync


class FakeApi:
    def __init__(self, remote=(), fail_whoami=False, fail_uploads=0, fail_squash=False):
        self.remote = list(remote)
        self.fail_whoami = fail_whoami
        self.fail_uploads = fail_uploads
        self.fail_squash = fail_squash
        self.uploaded, self.deleted, self.squashed, self.created = [], [], 0, []
        self.upload_attempts = 0

    def whoami(self):
        if self.fail_whoami:
            raise PermissionError("invalid token")
        return {"name": "me"}

    def create_repo(self, repo_id, **kwargs):
        self.created.append((repo_id, kwargs))

    def list_repo_files(self, repo_id, repo_type="model"):
        return list(self.remote)

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type="model"):
        self.upload_attempts += 1
        if self.upload_attempts <= self.fail_uploads:
            raise ConnectionError("network down")
        self.uploaded.append(path_in_repo)
        if path_in_repo not in self.remote:
            self.remote.append(path_in_repo)

    def delete_file(self, path, repo_id, repo_type="model"):
        self.deleted.append(path)
        self.remote.remove(path)

    def super_squash_history(self, repo_id, repo_type="model"):
        if self.fail_squash:
            raise RuntimeError("squash refused")
        self.squashed += 1


@pytest.fixture
def no_sleep(monkeypatch):
    delays = []
    monkeypatch.setattr(hub_sync.time, "sleep", delays.append)
    return delays


@pytest.fixture
def install(monkeypatch):
    def _install(api):
        monkeypatch.setattr(hub_sync, "HfApi", lambda: api)
        return api

    return _install


def make_run(tmp_path, steps=(10,), metrics=True, best=False):
    for step in steps:
        (tmp_path / f"ckpt_{step:06d}.pt").write_bytes(b"x")
    if metrics:
        (tmp_path / "metrics.jsonl").write_text("{}\n")
    if best:
        (tmp_path / "best.pt").write_bytes(b"b")
    return tmp_path


# --- retries -----------------------------------------------------------------------------------


def test_with_retries_backs_off_exponentially_then_succeeds(no_sleep):
    outcomes = iter([ValueError("a"), ValueError("b"), "ok"])

    def action():
        result = next(outcomes)
        if isinstance(result, Exception):
            raise result
        return result

    assert hub_sync.with_retries(action, attempts=4, first_delay=5) == "ok"
    assert no_sleep == [5, 10]


def test_with_retries_raises_after_last_attempt(no_sleep):
    def always_fails():
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        hub_sync.with_retries(always_fails, attempts=3, first_delay=1)
    assert no_sleep == [1, 2]  # no sleep after the final attempt


# --- push_run ----------------------------------------------------------------------------------


def test_push_uploads_newest_checkpoint_and_metrics_and_prunes_old(tmp_path, install, no_sleep):
    api = install(FakeApi(remote=["ckpt_000005.pt", "metrics.jsonl"]))
    out = make_run(tmp_path, steps=(10,))
    assert hub_sync.push_run(out, "me/runs") is True
    assert api.uploaded == ["ckpt_000010.pt", "metrics.jsonl"]
    assert api.deleted == ["ckpt_000005.pt"]  # old one removed only after the new one is up
    assert api.squashed == 1


def test_push_skips_best_unless_asked(tmp_path, install, no_sleep):
    api = install(FakeApi())
    out = make_run(tmp_path, best=True)
    hub_sync.push_run(out, "me/runs")
    assert "best.pt" not in api.uploaded
    hub_sync.push_run(out, "me/runs", include_best=True)
    assert "best.pt" in api.uploaded


def test_push_does_not_reupload_checkpoint_already_remote(tmp_path, install, no_sleep):
    api = install(FakeApi(remote=["ckpt_000010.pt"]))
    hub_sync.push_run(make_run(tmp_path, steps=(10,)), "me/runs")
    assert api.uploaded == ["metrics.jsonl"]


def test_push_never_overwrites_a_newer_remote_checkpoint(tmp_path, install, no_sleep):
    api = install(FakeApi(remote=["ckpt_000020.pt"]))
    assert hub_sync.push_run(make_run(tmp_path, steps=(10,)), "me/runs") is True
    assert api.uploaded == [] and api.deleted == []


def test_push_with_no_local_checkpoint_does_nothing(tmp_path, install, no_sleep):
    api = install(FakeApi())
    hub_sync.push_run(tmp_path, "me/runs")
    assert api.uploaded == []


def test_push_retries_transient_upload_failure(tmp_path, install, no_sleep):
    api = install(FakeApi(fail_uploads=2))
    assert hub_sync.push_run(make_run(tmp_path), "me/runs") is True
    assert "ckpt_000010.pt" in api.uploaded
    assert no_sleep == [5, 10]


def test_push_failure_does_not_raise(tmp_path, install, no_sleep, capsys):
    api = install(FakeApi(fail_uploads=99))
    assert hub_sync.push_run(make_run(tmp_path), "me/runs") is False
    assert "WARNING" in capsys.readouterr().out
    assert api.uploaded == []


def test_squash_failure_is_harmless(tmp_path, install, no_sleep):
    api = install(FakeApi(remote=["ckpt_000005.pt"], fail_squash=True))
    assert hub_sync.push_run(make_run(tmp_path), "me/runs") is True
    assert api.deleted == ["ckpt_000005.pt"]


# --- pull_latest -------------------------------------------------------------------------------


def test_pull_with_bad_token_fails_loudly(tmp_path, install, no_sleep):
    install(FakeApi(fail_whoami=True))
    with pytest.raises(PermissionError):
        hub_sync.pull_latest(tmp_path, "me/runs")


def test_pull_creates_private_repo_and_starts_fresh_when_empty(
    tmp_path, install, no_sleep, monkeypatch
):
    api = install(FakeApi())
    downloads = []
    monkeypatch.setattr(hub_sync, "hf_hub_download", lambda *a, **k: downloads.append(a))
    hub_sync.pull_latest(tmp_path, "me/runs")
    assert api.created == [("me/runs", {"repo_type": "model", "private": True, "exist_ok": True})]
    assert downloads == []


def test_pull_downloads_newest_checkpoint_and_metrics(tmp_path, install, no_sleep, monkeypatch):
    install(FakeApi(remote=["ckpt_000005.pt", "ckpt_000015.pt", "metrics.jsonl", "best.pt"]))
    downloads = []
    monkeypatch.setattr(hub_sync, "hf_hub_download", lambda repo, name, **k: downloads.append(name))
    hub_sync.pull_latest(tmp_path, "me/runs")
    assert downloads == ["ckpt_000015.pt", "metrics.jsonl"]


def test_pull_skips_when_local_is_up_to_date(tmp_path, install, no_sleep, monkeypatch):
    install(FakeApi(remote=["ckpt_000010.pt"]))
    make_run(tmp_path, steps=(10,))
    downloads = []
    monkeypatch.setattr(hub_sync, "hf_hub_download", lambda *a, **k: downloads.append(a))
    hub_sync.pull_latest(tmp_path, "me/runs")
    assert downloads == []


def test_pull_keeps_local_metrics(tmp_path, install, no_sleep, monkeypatch):
    install(FakeApi(remote=["ckpt_000015.pt", "metrics.jsonl"]))
    (tmp_path / "metrics.jsonl").write_text("local\n")
    downloads = []
    monkeypatch.setattr(hub_sync, "hf_hub_download", lambda repo, name, **k: downloads.append(name))
    hub_sync.pull_latest(tmp_path, "me/runs")
    assert downloads == ["ckpt_000015.pt"]


def test_newest_checkpoint_name_ignores_other_files():
    files = ["best.pt", "metrics.jsonl", "ckpt_000002.pt", "ckpt_000010.pt", "ckpt_000010.pt.tmp"]
    assert hub_sync.newest_checkpoint_name(files) == "ckpt_000010.pt"
    assert hub_sync.newest_checkpoint_name(["best.pt"]) is None
