"""Frozen DINOv3 patch encoder and a trainable tip heatmap decoder."""
import torch
from torch import nn
import timm

MODEL_NAME = 'vit_small_patch16_dinov3.lvd1689m'


class TipModel(nn.Module):
    def __init__(self, size=768, pretrained=False):
        super().__init__()
        if size < 32 or size % 16:
            raise ValueError('Size must be a positive multiple of 16, at least 32')
        self.size = size
        self.encoder = timm.create_model(MODEL_NAME, pretrained=pretrained,
                                         num_classes=0, img_size=size)
        if self.encoder.embed_dim != 384:
            raise ValueError('Expected ViT-S with 384 channels')
        self.encoder.requires_grad_(False)
        self.decoder = nn.Sequential(
            nn.Conv2d(384, 128, 1), nn.GroupNorm(8, 128), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(),
            nn.Conv2d(32, 1, 1))
        nn.init.constant_(self.decoder[-1].bias, -2.19)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def encode(self, images):
        """Frozen spatial features; safe to cache for unaugmented diagnostics."""
        with torch.no_grad():
            tokens = self.encoder.forward_features(images)
            patches = tokens[:, self.encoder.num_prefix_tokens:]
            grid = self.size // 16
            if patches.shape[1:] != (grid * grid, 384):
                raise ValueError('Unexpected patch-token layout')
            features = patches.transpose(1, 2).reshape(-1, 384, grid, grid)
        return features

    def forward(self, images):
        return self.decoder(self.encode(images))


def heatmap_loss(logits, target):
    """CenterNet-style modified focal loss; target has one exact positive peak."""
    positive = target.eq(1)
    negative = target.lt(1)
    prob = logits.sigmoid()
    pos = -torch.nn.functional.logsigmoid(logits) * (1-prob).pow(2) * positive
    neg = -torch.nn.functional.logsigmoid(-logits) * prob.pow(2) * (1-target).pow(4) * negative
    return (pos.sum() + neg.sum()) / positive.sum().clamp_min(1)
