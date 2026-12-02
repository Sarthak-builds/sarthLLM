# Shared fixtures: tiny uint16 shards so the data tests never touch the real 2 GB dataset.
import json

import numpy as np
import pytest


@pytest.fixture
def tiny_shards(tmp_path):
    sizes = [20, 25]
    tokens = []
    for index, size in enumerate(sizes):
        values = np.arange(index * 100, index * 100 + size, dtype=np.uint16)
        (tmp_path / f"shard_{index:03d}.bin").write_bytes(values.tobytes())
        tokens.append({"file": f"shard_{index:03d}.bin", "tokens": size})
    meta = {
        "tokenizer": "gpt2",
        "dtype": "uint16",
        "eot_id": 50256,
        "docs_consumed": 0,
        "shards": tokens,
        "total_tokens": sum(sizes),
    }
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    return tmp_path
