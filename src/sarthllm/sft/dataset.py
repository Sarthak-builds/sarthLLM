# SFT dataset with dynamic padding and a response-only loss mask.
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from sarthllm.model.config import cfg
from sarthllm.sft.format import encode_example


class SftDataset(Dataset):
    def __init__(self, path, max_length=None):
        self.max_length = max_length or cfg["context_length"]
        self.rows = []
        with open(Path(path), encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                encoded = encode_example(
                    row["instruction"], row["input"], row["output"], self.max_length
                )
                if encoded is not None:
                    row["input_ids"], row["labels"] = encoded
                    self.rows.append(row)

    def __len__(self):
        return len(self.rows)

    def rows_slice(self, start, stop):
        return [self[i] for i in range(start, min(stop, len(self)))]

    def __getitem__(self, idx):
        row = self.rows[idx]
        return torch.tensor(row["input_ids"]), torch.tensor(row["labels"]), row["task"]


def collate_batch(batch, pad_id=0):
    length = max(len(item[0]) for item in batch)
    input_ids = torch.full((len(batch), length), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), length), -100, dtype=torch.long)
    for row, (ids, targets, _) in enumerate(batch):
        input_ids[row, : len(ids)] = ids
        labels[row, : len(targets)] = targets
    return input_ids, labels
