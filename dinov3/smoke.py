"""Synthetic offline architecture check; run in the cluster training environment."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import timm
from dinov3.baseline.model import WireModel
from dinov3.metadata.model import WireModel as MetadataModel

model = WireModel(448, pretrained=False)
assert sum(p.numel() for p in model.classifier.parameters()) == 345986
assert all(not p.requires_grad for p in model.encoder.parameters())
model.train()
assert not model.encoder.training
images, history = torch.randn(1, 7, 3, 448, 448), torch.randn(1, 12)
output = model(images, history)
assert output.shape == (1, 2) and torch.isfinite(output).all()
output.sum().backward()
assert all(p.grad is None for p in model.encoder.parameters())
assert model.classifier[0].weight.grad is not None
metadata = MetadataModel()
assert metadata(torch.empty(1, 0), history).shape == (1, 2)
print('PASS: frozen encoder, 384-dimensional CLS, 345986 head parameters, forward/backward, metadata head')
print('torch', torch.__version__, 'timm', timm.__version__)
