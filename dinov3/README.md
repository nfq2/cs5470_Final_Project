# Training plan: Phase 0

Implements A3 (frozen DINOv3 ViT-S/16 + original MLP) and A1 (metadata-only MLP).
No real-data training has been run locally. Later phases remain pending baseline
results and review of the cross-package audit, as required by TRAINING_PLAN.md.
Existing model folders and results are unchanged.

## Protocol

Both runners reuse the existing DINO baseline training/evaluation conventions:
448 square resize, ImageNet normalization, depth-before-time history, train-only
history normalization, Adam 0.001 without weight decay, batch 8, 20 epochs,
unweighted CE, dropout 0.3, seed 42, FP32/TF32 off, minimum validation loss.
The DINOv3 backbone is frozen and stays in eval mode; its 384-dimensional CLS
embeddings feed the 345,986-parameter head. Features are cached only in process
and regenerated each run. Saved configs record encoder weight SHA-256, input
manifest/split SHA-256, torch/timm versions, and protocol settings. Full weights
are saved in checkpoints; evaluation does not download pretrained weights.

The metadata control reads no images, uses 12 -> 128 -> 2, and has its own latency
scope. Its cached feature tensor has width zero. Do not interpret its runtime as
visual-pipeline runtime. Neither runner measures complete preprocessing/I/O
latency yet. Evaluation includes class metrics, AUROC, confusion matrix, and
forward timing samples/median/P95. Shared aggregation reports pooled metrics and
mean/median latency; individual fold JSONs retain predictions and timing samples.

The supported timm model is `vit_small_patch16_dinov3.lvd1689m`, explicitly using
token pooling. See https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m .
The controlled baseline intentionally preserves the old 448 preprocessing rather
than adopting the model card's default inference size. Checkpoint access and
installed timm support must be checked on Perlmutter before training.

## Run on Perlmutter

From the repository root, activate your existing PyTorch training environment.
Do not run training on a login node. Use your usual single-A100 GPU allocation.
Keep all audit outputs, checkpoints, and predictions on Perlmutter.

First run the read-only checks (these do not require a GPU):

```bash
python3 -m unittest discover common/tests
python3 -m unittest discover dinov3/tests
python3 common/check.py
python3 scripts/audit_overlap.py \
  --short-root "$PSCRATCH/finalproject/shorthorizon2" \
  --long-root "$PSCRATCH/CS5470-long-horizon/dataset" \
  --extra-root "$PSCRATCH/waldo-extra" \
  --output "$PSCRATCH/waldo-overlap-audit-v1.json"
```

The audit computes actual file hashes, joins recordings through anatomy IDs and
member-episode mappings, and detects duplicates across packages. It excludes
held-out long-horizon groups globally and short-horizon validation/test groups
per fold. It emits candidate lists and grouping IDs for later auxiliary training.
Unknown anatomy mappings remain uncertain. Original short-horizon splits are
preserved; anatomy overlaps within them are reported, not silently corrected.
Review the audit before auxiliary training. This audit does not yet create the
auxiliary train/validation partitions or account for unmapped anatomical matches.

Check the architecture offline with synthetic images (no weights downloaded):

```bash
python3 dinov3/smoke.py
```

If dependencies are missing, install into your activated training environment:

```bash
python3 -m pip install torch torchvision timm
```

If your existing timm does not recognize DINOv3, upgrade timm in that environment.
On a network-enabled cluster node, prepare the model cache before the GPU job:

```bash
python3 -c 'import timm; timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0, img_size=448, global_pool="token"); print("DINOv3 checkpoint available")'
```

Inside the GPU allocation, run both five-fold experiments sequentially:

```bash
python3 -m common.run_five_folds \
  --model-dir dinov3/baseline \
  --data-root "$PSCRATCH/finalproject/shorthorizon2" \
  --output-root "$PSCRATCH/finalproject/dinov3-phase0-v1"

python3 -m common.run_five_folds \
  --model-dir dinov3/metadata \
  --data-root "$PSCRATCH/finalproject/shorthorizon2" \
  --output-root "$PSCRATCH/finalproject/metadata-phase0-v1"
```

Existing output directories are rejected to preserve previous results. Use new
versioned paths for reruns. Do not use test scores to change hyperparameters.

Return the audit's printed counts, smoke-test output, and these aggregate reports
(or the complete traceback if a step fails):

```bash
cat "$PSCRATCH/finalproject/dinov3-phase0-v1/pooled_test.json"
cat "$PSCRATCH/finalproject/metadata-phase0-v1/pooled_test.json"
```

This handoff contains Phase 0 and the audit only. Tip/geometry training and action
feature models follow after the baseline is recorded and eligibility is reviewed.
