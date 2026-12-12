# DINOv2 results

Aggregate files only; per-case predictions stay on Perlmutter. Everything is pooled over
the five folds unless marked fold 0.

## Standardized baseline (`standardized_baseline/`)

`midpoint_baseline_v1` via `common/run_five_folds.py` on `dino/baseline`: frozen DINOv2-S
(ViT-S/14, CLS token per image), protocol classifier, lowest validation loss per fold.
`pooled_test.json` and `summary.csv` are the files for the four-architecture plot.
Checkpoints and per-fold prediction files are on Perlmutter; location, format and a
loader snippet are in [`dino/baseline/README.md`](../../dino/baseline/README.md).

| Split | n | Accuracy | Advance | Retract | Balanced | AUROC | Always-advance | Latency (median) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pooled test | 416 | 61.5% | 98.1% | 1.3% | 49.7% | 0.490 | 62.3% | 29.0 ms (A100-40GB) |

## Route-Heading, the final model (`geometric/`)

Code and description in [`dino/geometric/`](../../dino/geometric/README.md). Tip locator on
frozen DINOv2-S, vessel mask and minimum-cost path from the roadmap, wire heading, logistic
regression on route features fitted on each fold's train group. `summary.json` holds the
pooled metrics for every row below, the per-fold and permutation checks, the locator's
validation error and the stage-by-stage latency (A100-SXM4-40GB, FP32).

| Model | Val AUROC | Test AUROC (95%) | Accuracy | Advance | Retract | Balanced | Per decision |
|---|---:|---:|---:|---:|---:|---:|---:|
| No image: target position + depth change | 0.579 | 0.550 (0.49-0.61) | 61.3% | 94.2% | 7.0% | 50.6% | |
| Tip-to-target distance | 0.623 | 0.627 (0.57-0.68) | 64.2% | 88.0% | 24.8% | 56.4% | |
| Forward/backward cosine alone | 0.730 | 0.716 (0.66-0.77) | 70.0% | 86.9% | 42.0% | 64.5% | |
| 1 frame (f6 + target) | 0.761 | 0.760 (0.71-0.80) | 69.7% | 79.5% | 53.5% | 66.5% | 22.6 ms |
| 2 frames (f6 + f1) | 0.780 | 0.769 (0.72-0.81) | 72.8% | 82.6% | 56.7% | 69.7% | 34.4 ms |
| 6 frames | 0.780 | 0.772 (0.72-0.82) | 72.8% | 81.9% | 58.0% | 69.9% | 83.3 ms |

Validation is pooled over the five validation groups (n = 352), test over the five test
groups (n = 416). A decision on a roadmap seen for the first time adds 133 ms (vessel mask
87 ms, path search 46 ms).

## Experiments (`experiments/`)

Not protocol runs: attention-pooling head over patch tokens, derived history features,
AdamW, 40 fixed epochs (last epoch kept), seed 0. Details and the diagnostics that do not
produce result files (probes, MIL, wire probe, human check, clicked tips) are in
[`archive/dino_experiments/PLAN.md`](../../archive/dino_experiments/PLAN.md).

| Run | Split | n | Accuracy | Retract | AUROC | Model / end-to-end latency |
|---|---|---:|---:|---:|---:|---:|
| S @ 448 head | val | 352 | 54.0% | 22.1% | 0.483 | 28.8 / 30.5 ms |
| S @ 448 head | test | 416 | 61.1% | 12.1% | 0.470 | |
| History only | val | 352 | 56.0% | 4.5% | 0.525 | |
| History only | test | 416 | 60.6% | 6.4% | 0.492 | |
| S @ 448, 2x2 tiles | val | 352 | 52.3% | 31.2% | 0.508 | 105.7 / 108.1 ms |
| S @ 448, 2x2 tiles | test | 416 | 53.8% | 23.6% | 0.462 | |
| Fine-tuned last 4 blocks (tiles, goal+f1+f6) | val | 352 | 56.2% | 36.4% | 0.563 | |
| Fine-tuned last 4 blocks (tiles, goal+f1+f6) | test | 416 | 53.4% | 33.8% | 0.502 | |
| S @ 224 head (fold 0 only) | test | 69 | 52.2% | 30.8% | 0.372 | 7.5 / 9.1 ms |
| S @ 672 head (fold 0 only) | test | 69 | 42.0% | 19.2% | 0.338 | 80.0 / 82.0 ms |
| B @ 448 head (fold 0 only) | test | 69 | 56.5% | 15.4% | 0.354 | 88.6 / 90.3 ms |

Always-advance: 56.2% on pooled validation, 62.3% on pooled test and on fold 0 test.
Model latency = preprocessed tensors on the GPU to logits; end-to-end = decoded frames in
host memory to a decision on the CPU; batch 1, FP32, TF32 off, 20 warm-up / 100 timed.

## Stored outputs of the final model

`geometric/` holds the aggregate outputs behind the numbers in the main README. Nothing in
it is per case.

| File | What it is |
|---|---|
| `summary.json` | Results table, ablation, checks and stage-by-stage latency (`evaluate.py --checks`, `latency.py`) |
| `errors.txt` | Error breakdown (`errors.py`) |
| `precision_latency.json` | Tip finder timed in FP32 and FP16 (`latency.py --compare-precision`) |
| `evaluate_fp16.txt`, `fp16_tip_shift.txt` | Scores with the tip finder in FP16, and how far the tips moved |
| `evaluate_dinov3.txt`, `evaluate_dinov3-512.txt` | Scores with DINOv3 as the tip finder's backbone |
| `tip_finder_validation.json` | Tip position error for DINOv2 and both DINOv3 variants (`locator.py train`) |
| `roadmap_masks.txt` | Agreement of the GPU vessel masks with the CPU ones (`roadmap.py`) |
| `predict_check.txt` | The inference script against the evaluation pipeline on 52 cases (`predict.py check`) |
| `tip_finder_profile.txt` | Where the tip finder's time goes per pass, in FP32 and FP16, and the speed-ups we tried on it |
| `end_to_end_profile.txt` | All 416 decisions run start to finish from image files, timed by stage (`profile_stages.py`) |
| `accuracy_vs_latency.svg`, `.png` | The comparison plot (`plot.py`) |
