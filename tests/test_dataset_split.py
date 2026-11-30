# Train/test split of token windows: deterministic per seed, disjoint, complete.
import numpy as np
import pytest

from sarthllm.data.dataset import Sarthllm_Dataset, train_test_split
from sarthllm.data.shards import TokenShards


@pytest.fixture
def dataset(tmp_path):
    import json

    np.arange(1000, dtype=np.uint16).tofile(tmp_path / "shard_000.bin")
    meta = {"dtype": "uint16", "shards": [{"file": "shard_000.bin", "tokens": 1000}]}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    return Sarthllm_Dataset(TokenShards(tmp_path), max_length=10)


def first_tokens(subset):
    return [int(subset[i][0][0]) for i in range(len(subset))]


def test_same_seed_gives_same_split(dataset):
    a_train, a_test = train_test_split(dataset, 0.1, seed=5)
    b_train, b_test = train_test_split(dataset, 0.1, seed=5)
    assert list(a_train.indices) == list(b_train.indices)
    assert list(a_test.indices) == list(b_test.indices)


def test_different_seed_gives_different_split(dataset):
    _, a_test = train_test_split(dataset, 0.1, seed=5)
    _, b_test = train_test_split(dataset, 0.1, seed=6)
    assert list(a_test.indices) != list(b_test.indices)


def test_train_and_test_windows_do_not_overlap_and_cover_everything(dataset):
    train, test = train_test_split(dataset, 0.2, seed=1)
    assert set(train.indices).isdisjoint(test.indices)
    assert len(train) + len(test) == len(dataset)
    assert len(test) == int(len(dataset) * 0.2)
    # non-overlapping stride: no token appears as input in both splits
    train_tokens = {t for i in range(len(train)) for t in train[i][0].tolist()}
    test_tokens = {t for i in range(len(test)) for t in test[i][0].tolist()}
    assert train_tokens.isdisjoint(test_tokens)


def test_window_is_input_and_next_token_target(dataset):
    x, y = dataset[3]
    assert x.tolist() == list(range(30, 40))
    assert y.tolist() == list(range(31, 41))


def test_tiny_ratio_can_give_empty_test_set(dataset):
    train, test = train_test_split(dataset, 0.0, seed=1)
    assert len(test) == 0 and len(train) == len(dataset)
