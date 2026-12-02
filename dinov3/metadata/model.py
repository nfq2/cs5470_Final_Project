"""Phase 0 metadata-only control: depth then time, normalized on training cases."""
import torch
from torch import nn

MODEL_NAME = "metadata_only"


class WireModel(nn.Module):
    def __init__(self, image_size=448, pretrained=False, dropout=0.3):
        super().__init__()
        self.feature_dim = 0
        self.register_buffer("history_mean", torch.zeros(12))
        self.register_buffer("history_std", torch.ones(12))
        self.classifier = nn.Sequential(nn.Linear(12, 128), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(128, 2))

    def encode(self, images):
        return images.new_empty((images.shape[0], 0))

    def head(self, features, history):
        if history.ndim != 2 or history.shape[1] != 12:
            raise ValueError("Expected history [batch, 12]")
        return self.classifier((history - self.history_mean) / self.history_std)

    def forward(self, images, history):
        return self.head(None, history)
