# Independent tip localization

This detector predicts the guidewire tip from a single raw frame. It is separate
from the seven-image action baseline. After validation, `TipPredictor` can be
called on f1–f6, producing coordinates and scores for downstream tip-to-goal
features. Action labels are not used to train this detector. Ground-truth tips
are supervision, never detector inputs. Do not run it on magenta-tip-marked frames.

## Data and fold eligibility

Use long-horizon `dataset/labels.csv` and `dataset/frames/` only. Prepare one
auxiliary split for the intended short-horizon action fold using the existing
cross-package audit. All auxiliary training AND validation data must be eligible
for that action fold. Known held-out long-horizon associations are already excluded
by the audit. Unknown anatomy relationships remain unresolved; candidate does not
mean verified independent anatomy.

Split preparation holds out 20% of eligible groups (at least one), deterministically
with seed 42. Anatomy/recording groups cannot span training and validation.
It refuses fewer than four images or two groups, or fewer than two training images.
These are minimum mechanical checks, not guarantees of adequate sample size.
Fold 3's reported two images cannot support this experiment. Do not bypass its
exclusions; more eligible labels or an alternative detector are needed.

## Model and training

Frozen DINOv3 ViT-S/16; remove all CLS/register prefix tokens, reshape patch tokens
to a spatial map. Decoder: 384->128 1x1 convolution, GroupNorm/ReLU, two bilinear
2x upsampling stages with 3x3 convolutions (64,32 channels), then one heatmap logit.
At 768 input pixels this produces a 192x192 heatmap.

Aspect-preserving resize/pad with recorded pixel-center transforms; ImageNet
normalization. Gaussian target sigma 2 heatmap pixels, quantized to the nearest
heatmap cell to ensure an exact positive for modified focal loss. Output stride 4
introduces quantization error; original-coordinate PCK measures that error too.
Training-only rotations +/-10 degrees, translation +/-3%, contrast and noise;
annotations undergo the same geometric transform. Out-of-frame tip transforms
are skipped. Validation has no augmentation. Padding is masked when decoding.

AdamW lr .001, wd .0001, batch 4, up to 100 epochs, patience 15, seed 42, FP32,
TF32 off. Select minimum validation mean native-pixel error. Save full encoder
and decoder weights, split and file hashes, settings, and library versions.
No feature caching because training augmentation changes the encoder inputs.

Reports mean/median original pixel and benchmark mm error, PCK at 5/10/20 px,
per-case coordinates and uncalibrated confidence. The .136 mm/px conversion applies
only to this benchmark; inference does not assume short-horizon image scale.
Validation reports are used for checkpoint selection and are not unbiased test
results. Independent transfer validation, CPU detector comparison, and latency
benchmarking remain to be done before action-pipeline integration.

## First run on Perlmutter

Use the Waldo environment, repository root, and GPU allocation. Finish the action
baseline first or use another allocation; do not run both on the same GPU at once.
All images, audit outputs, checkpoints and derived artifacts stay on Perlmutter.

```bash
waldo
export HF_HOME="$PSCRATCH/waldo-cache/huggingface"
export TORCH_HOME="$PSCRATCH/waldo-cache/torch"
python -m unittest discover tip_localization/tests

python -m tip_localization.prepare \
  --audit "$PSCRATCH/waldo-overlap-audit-v1.json" \
  --data-root "$PSCRATCH/CS5470-long-horizon/dataset" \
  --fold 0 --output "$PSCRATCH/tip-fold0-split-v1.json"

srun --ntasks=1 --gpus=1 python -m tip_localization.smoke
```

Review the printed split counts and smoke-test result before training:

```bash
srun --ntasks=1 --gpus=1 python -m tip_localization.train \
  --data-root "$PSCRATCH/CS5470-long-horizon/dataset" \
  --split "$PSCRATCH/tip-fold0-split-v1.json" \
  --output "$PSCRATCH/tip-fold0-v1"
```

The one-hour interactive allocation may not be enough for 100 epochs. There is no
resume support in this first version; completed best checkpoints/history persist.
Use a suitable allocation for the full run. Output paths must be new.

Return the training logs and `validation.json` summary for interpretation. Do not
train across all five folds automatically: assess the initial fit and group counts
first. A detector prepared for one action fold must not be used to report another
fold's action performance.

## Prediction API

```python
from PIL import Image
from tip_localization.predict import TipPredictor

predictor = TipPredictor('/path/to/best.pt')
result, heatmap = predictor.predict(Image.open('/path/to/raw_frame.png'))
# result: xy in native pixels, confidence, fold, resize/pad transform
# heatmap: CPU tensor on the letterboxed output grid
```

CLI output includes JSON, heatmap tensor/PNG, and native-image overlay:

```bash
python -m tip_localization.predict --checkpoint "$PSCRATCH/tip-fold0-v1/best.pt" \
  --image /path/to/raw_frame.png --output "$PSCRATCH/tip-preview-v1"
```

Confidence is a peak score, not a calibrated probability or proof that a tip was
found. Failure/abstention thresholds require validation before downstream use.

## Local verification status

Pure-Python split tests and syntax checks run locally. PyTorch/timm runtime tests
must be run with `tip_localization.smoke` in the cluster environment. No training
results or accuracy claims are available yet.

## Diagnose a poor pilot

Before changing architecture or training more folds, measure unaugmented training
localization and inspect native-coordinate overlays. This evaluates the saved
best checkpoint (not the final epoch) on its original train and validation lists.
It checks input hashes and does not load any extra cases.

```bash
srun --ntasks=1 --gpus=1 python -m tip_localization.diagnose \
  --checkpoint "$PSCRATCH/tip-fold0-v1/best.pt" \
  --data-root "$PSCRATCH/CS5470-long-horizon/dataset" \
  --output "$PSCRATCH/tip-fold0-diagnostics-v1"
```

It prints both metric summaries and writes `report.json` plus overlays in `train/`
and `validation/`. Red circles are predictions, green circles are labels. Keep
these images on Perlmutter. Training-fit errors are diagnostics, not generalization
results. If both partitions fail, next check image/target alignment and perform a
small training-only overfit experiment before interpreting validation performance.

### One-image memorization check

Uses only the first sorted TRAINING case from the checkpoint's original split,
no augmentation, the same frozen encoder weights, and a fresh decoder. Features
are computed once to make the diagnostic inexpensive. This does not modify the
original checkpoint or produce a detector for downstream evaluation.

```bash
srun --ntasks=1 --gpus=1 python -m tip_localization.overfit \
  --checkpoint "$PSCRATCH/tip-fold0-v1/best.pt" \
  --data-root "$PSCRATCH/CS5470-long-horizon/dataset" \
  --output "$PSCRATCH/tip-overfit-one-v1"
```

Prints error every 25 steps through 300 updates and saves an overlay (red prediction,
green label). Success demonstrates ability to memorize this example, not transfer
or generalization. Failure calls for inspecting alignment, targets, gradients and
spatial features before further experiments. Optional `--count 4` tests a small
training subset in a separate run. No validation case is used in this diagnostic.

## Standalone long-horizon experiment (all 68 development labels)

Use this mode when developing the tip detector independently of the short-horizon
benchmark. It includes every row of `labels.csv`; it does NOT apply short-horizon
fold exclusions. It still uses the audit's known anatomy/recording group mapping
to keep internal training and validation separate. Held-out cases and recordings
must not occur among development labels. Shared anatomy with the 32 held-out
frames is not excluded in this mode: evaluation follows the supplied recording
split and must not be described as unseen-anatomy evaluation.

```bash
python -m tip_localization.prepare \
  --audit "$PSCRATCH/waldo-overlap-audit-v1.json" \
  --data-root "$PSCRATCH/CS5470-long-horizon/dataset" \
  --standalone --output "$PSCRATCH/tip-standalone-split-v1.json"
```

All 68 labels participate in development, divided into training and validation;
not all 68 are used for gradient updates. Review the printed split counts first.
Use a GPU allocation with enough time for this larger run:

```bash
srun --ntasks=1 --gpus=1 python -m tip_localization.train \
  --data-root "$PSCRATCH/CS5470-long-horizon/dataset" \
  --split "$PSCRATCH/tip-standalone-split-v1.json" \
  --output "$PSCRATCH/tip-standalone-v1" \
  --no-augmentation --epochs 300 --patience 300
```

This first standalone experiment keeps augmentation disabled following the
memorization diagnostics. It selects checkpoints on internal validation native
pixel error. Report these experimental settings separately from the original
100-epoch augmented pilot. A later all-68 refit requires fixing the training
schedule from development results; it is not performed by this command.

Export red circles for all 32 held-out raw images after training:

```bash
srun --ntasks=1 --gpus=1 python -m tip_localization.predict_heldout \
  --checkpoint "$PSCRATCH/tip-standalone-v1/best.pt" \
  --data-root "$PSCRATCH/CS5470-long-horizon/dataset" \
  --output "$PSCRATCH/tip-heldout-review-v1"
```

The output directory has one native-resolution PNG per case and `predictions.json`
with pixel coordinates and uncalibrated scores. Browse these files using your
existing Perlmutter browser server; keep imagery on Perlmutter. No held-out labels
are loaded or inferred. If visual held-out review informs model changes, document
that it became development feedback rather than an untouched final evaluation.
Standalone checkpoints are not automatically eligible for any short-horizon
fold; do not mix their action results with the fold-controlled benchmark.
