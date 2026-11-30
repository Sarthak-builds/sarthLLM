import numpy as np
import torch

from sarthllm.data.dataset import Sarthllm_Dataset, create_dataloader, train_test_split
from sarthllm.data.shards import TokenShards


def test_token_shards_cross_boundary(tiny_shards):
    shards = TokenShards(tiny_shards)
    assert len(shards) == 45
    # The second shard starts at 100, so this slice spans both files.
    assert shards.read(18, 23).tolist() == [18, 19, 100, 101, 102]


def test_token_shards_max_tokens(tiny_shards):
    shards = TokenShards(tiny_shards, max_tokens=25)
    assert len(shards) == 25
    assert len(shards.paths) == 2


def test_dataset_targets_are_shifted(tiny_shards):
    shards = TokenShards(tiny_shards)
    dataset = Sarthllm_Dataset(shards, max_length=4)
    assert len(dataset) == (45 - 4 - 1) // 4 + 1
    x, y = dataset[0]
    assert isinstance(x, torch.Tensor)
    assert torch.equal(x[1:], y[:-1])


def test_stride_controls_overlap(tiny_shards):
    shards = TokenShards(tiny_shards)
    dense = Sarthllm_Dataset(shards, max_length=4, stride=1)
    sparse = Sarthllm_Dataset(shards, max_length=4, stride=4)
    assert len(dense) == 41
    assert len(sparse) == 11
    assert torch.equal(dense[0][0], sparse[0][0])


def test_split_is_disjoint_and_reproducible(tiny_shards):
    shards = TokenShards(tiny_shards)
    dataset = Sarthllm_Dataset(shards, max_length=4)
    train_a, test_a = train_test_split(dataset, 0.2, seed=7)
    train_b, test_b = train_test_split(dataset, 0.2, seed=7)
    assert set(train_a.indices).isdisjoint(test_a.indices)
    assert train_a.indices == train_b.indices
    assert test_a.indices == test_b.indices


def test_dataloader_batches_are_int64(tiny_shards):
    shards = TokenShards(tiny_shards)
    dataset = Sarthllm_Dataset(shards, max_length=4)
    loader = create_dataloader(dataset, batch_size=3, shuffle=False)
    x, y = next(iter(loader))
    assert x.dtype == torch.int64 and y.dtype == torch.int64
    assert x.shape == y.shape == (3, 4)


def test_read_metadata_checks_truncated_shard(tiny_shards):
    (tiny_shards / "shard_000.bin").write_bytes(np.zeros(4, dtype=np.uint16).tobytes())
    try:
        TokenShards(tiny_shards)
    except AssertionError as error:
        assert "truncated" in str(error)
    else:
        raise AssertionError("a truncated shard should raise")
