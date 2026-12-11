"""Metadata-only inputs: no images are opened or encoded."""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.data import load_split


def load_data(data_root, fold=0):
    return load_split(fold, data_root)


def get_history(case):
    history = torch.tensor(case['depth_relative_mm'] + case['history_offsets_s'],
                           dtype=torch.float32)
    if history.shape != (12,) or not torch.isfinite(history).all():
        raise ValueError('Expected 12 finite history values')
    return history


class WireDataset:
    def __init__(self, data_root, cases, indices, image_size):
        self.cases = [cases[i] for i in indices]

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        case = self.cases[index]
        return torch.empty(0), get_history(case), case['label']
