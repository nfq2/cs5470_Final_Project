# Results

`summary.csv` is the shared, graph-ready table, with one pooled five-fold row per
model in the same columns: the four midpoint classifiers, the DINOv2 follow-up
experiments, and the final Route-Heading model. Accuracy values are fractions (for
example, `0.75` means 75%). The Route-Heading latency is the sum of its stages for a
roadmap that has already been processed; the full breakdown is in
[`dino/geometric/summary.json`](dino/geometric/summary.json).

Each model also has a subfolder with its raw evaluation output and, for the classifiers,
its training history:

| Folder | Contents |
|---|---|
| [`dino/geometric/`](dino/README.md) | Route-Heading, the final model: results, checks, latency, error breakdown |
| [`resnet_baseline/`](resnet_baseline/README.md) | ResNet-18 midpoint classifier |
| [`mobilenet_baseline/`](mobilenet_baseline/README.md) | MobileNetV3-Small midpoint classifier |
| `repvit_baseline/` | RepViT-M0.9 midpoint classifier |
| [`dino/standardized_baseline/`](dino/README.md) | DINOv2-S midpoint classifier |
| [`dino/experiments/`](dino/README.md) | DINOv2 follow-up experiments after the midpoint |

Pairwise logistic-stacking results live in [`../ensemble/results/`](../ensemble/results/README.md).
All six pairs of the four classifiers are there, and none is better than chance on the
test cases (AUROC 0.49 to 0.52).

The four midpoint classifiers were trained and scored under one protocol
([`common/BASELINE_PROTOCOL.md`](../common/BASELINE_PROTOCOL.md)): frozen pretrained backbone,
dropout 0.3, no class weighting, and the checkpoint with the lowest validation loss in each
fold. Their latency is a batch-one FP32 forward pass on an A100-SXM4-40GB with the inputs
already on the GPU, so loading, preprocessing and transfer are excluded. Route-Heading was
timed on the same GPU model.
