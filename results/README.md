# Results

`summary.csv` is the shared, graph-ready table, with one pooled five-fold row per
model in the same columns: the four midpoint classifiers, the DINOv2 follow-up
experiments, and the final Route-Heading model. Accuracy values are fractions (for
example, `0.75` means 75%). The Route-Heading latency is the sum of its stages for a
roadmap that has already been processed; the full breakdown is in
[`dino/geometric/summary.json`](dino/geometric/summary.json).

Each model may also have a subfolder containing its raw evaluation output and
training history. Do not add datasets or large model checkpoints to Git.

Pairwise logistic-stacking results live in `../ensemble/results/`. All six pairs
of the four classifiers are there, and none is better than chance on the test
cases (AUROC 0.49 to 0.52).

The completed standardized ResNet baseline is in
[`resnet_baseline/`](resnet_baseline/). Its `summary.csv` is ready for the
four-architecture comparison, and `training_history.csv` contains all epoch-level
values needed for learning-curve graphs.

The standardized MobileNet results are in
[`mobilenet_baseline/`](mobilenet_baseline/). Its `summary.csv` reports
pooled metrics from five existing checkpoints re-evaluated without retraining.
The fold table preserves the earlier measurements, and `training_history.csv`
contains all 100 epoch summaries.

## Midpoint classifier results

`resnet_baseline/` contains Saesha's official standardized five-fold baseline.
It uses a frozen ImageNet-pretrained backbone, dropout 0.3, no class weighting,
and per-fold checkpoint selection by minimum validation loss. It excludes all
later optimization and ensemble experiments.

The reported latency is a batch-one FP32 forward pass for seven images and the
insertion-depth/time history. Inputs were already on the GPU, so data loading,
preprocessing, CPU-to-GPU transfer, and startup are excluded.

The pooled baseline reports for MobileNet, ResNet, RepViT, and DINOv2 use
an A100-SXM4-40GB. Use those matched measurements for the comparison. Check
the `gpu` column before including results from other experiments.
