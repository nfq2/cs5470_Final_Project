# Route-Heading (the geometric pipeline)

Our final model. It does not classify image features.
It finds the wire tip, measures which way the wire points, and asks one geometric question:
**does the cheapest route from the tip to the target start forward along the wire, or back
along it?** Everything at test time is computed from the seven input images. No vessel tree,
no root, no annotation.

Pooled over the five folds, test groups, 416 decisions (A100-SXM4-40GB, FP32):

| Model | Val AUROC | Test AUROC (95%) | Accuracy | Advance | Retract | Per decision | On a new roadmap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always advance | 0.500 | 0.500 | 62.3% | 100% | 0% | | |
| Midpoint DINOv2 baseline (`../baseline`) | | 0.490 | 61.5% | 98% | 1% | 29.0 ms | |
| No image: target position + depth change | 0.579 | 0.550 (0.49-0.61) | 61.3% | 94% | 7% | | |
| Tip-to-target distance | 0.623 | 0.627 (0.57-0.68) | 64.2% | 88% | 25% | | |
| Forward/backward cosine alone | 0.730 | 0.716 (0.66-0.77) | 70.0% | 87% | 42% | | |
| 1 frame (f6 + target) | 0.761 | 0.760 (0.71-0.80) | 69.7% | 80% | 54% | 22.6 ms | 155 ms |
| **2 frames (f6 + f1)** | **0.780** | **0.769 (0.72-0.81)** | **72.8%** | 83% | 57% | **34.4 ms** | 167 ms |
| 6 frames | 0.780 | 0.772 (0.72-0.82) | 72.8% | 82% | 58% | 83.3 ms | 216 ms |

The two-frame model is the one to quote. Reference points from the project brief: GPT-6
Astra 82% at 3-4 s per decision, best open-weight VLM 56% at about a minute. One of us judging by eye got 17
of 22 cases right (77%). Whether Astra's number was measured on these 416 decisions is unconfirmed.

Aggregate numbers are in [`results/dino/geometric/summary.json`](../../results/dino/geometric/summary.json).
The reasoning and every experiment that led here are in [`../../archive/dino_experiments/PLAN.md`](../../archive/dino_experiments/PLAN.md).

## How it works

| Step | File | What happens | Cost |
|---|---|---|---:|
| 1. Tip | `locator.py` | Frozen DINOv2-S at 448, features of blocks 6, 9, 12 concatenated, a small heatmap head. One pass on the whole frame, two on native-resolution crops, soft-argmax. Run on f6 and f1. | 31.2 ms, GPU |
| 2. Vessel mask | `roadmap.py` | Frangi vesselness on the roadmap at six vessel scales, thresholded and cleaned. The filter is a torch port of `skimage.filters.frangi`; the masks match the CPU ones (IoU 0.9997 or better). | 87 ms per roadmap (2.7 s on one CPU core) |
| 3. Search | `route.py` | Cost 1 on vessel pixels, 30 off them, on a 1/3-resolution grid. One minimum-cost search from the target gives the cheapest path from every pixel. | 46 ms per roadmap |
| 4. Heading | `route.py` | Frangi at wire scale on a 97x97 crop around the tip. The heading is the unit vector from the thin dark ridge 10-44 px behind the tip to the tip. | 2.6 ms, CPU |
| 5. Features | `route.py` | Cosine between the heading and the first 30 / 60 / 100 px of the path to the target, path length, detour ratio, path progress since f1, tip-to-target distance, tip movement. | 0.6 ms, CPU |
| 6. Decision | `evaluate.py` | L2-regularised logistic regression on 11 features, fitted on each fold's train group. | negligible |

A cosine near +1 means the target lies ahead of the wire. Near -1 means the wire has passed
the turn-off and must come back. Values in between are a wire on the right vessel that is
pointing at the wrong branch, which is when the operator pulls back to re-aim.

Steps 2 and 3 run once per roadmap, not per decision. The dataset has 183 roadmaps for 416
decisions. "On a new roadmap" in the table is the cold case with nothing cached. Averaged
over the dataset's roadmap changes, the two-frame model costs 92.7 ms per decision.

The locator has 21.9M frozen backbone parameters and two heads of 295k each. It is trained
on 116 tips: the 30 clicked cases (f1 and f6) and 56 of the advisor's long-horizon tip
labels. On the 35 freshly clicked cases, from recordings it never saw, the median error is
5.0 px (f6: 4.4 px, 97% within 20 px; f1: 6.5 px, 77% within 20 px).

## Run

```bash
salloc --nodes 1 --qos shared_interactive --time 00:30:00 --constraint "gpu&hbm40g" --gpus 1 -c 32 --account m4999
cd ~/cs5470_Final_Project/dino/geometric
module load pytorch/2.8.0 && export HF_HOME=$PSCRATCH/huggingface OMP_NUM_THREADS=1

python locator.py train        # ~1 min: heads.pt, validation error on the held-out clicks
python locator.py locate       # ~2 min: tips.json, tip in all six frames of every case
python roadmap.py              # ~20 s: masks.npz, one vessel mask per roadmap
python route.py                # seconds, CPU: features_gpu_fast.npz
python latency.py              # latency.json, stage by stage
python evaluate.py --checks --output summary.json
python errors.py               # seconds, CPU: the error-analysis table (where the 113 errors are)
```

One decision, end to end from the image files (the inference script):

```bash
python predict.py fit                  # once, CPU: final classifier on all 416 cases
python predict.py check                # 52 cases end to end against the cached features
python predict.py case <case_id>       # or: predict.py images --roadmap ... --f1 ... --f6 ... --goal X Y --depth-f1 MM
```

`evaluate.py` fits one classifier per fold and is where the reported accuracy comes from.
`predict.py` uses one classifier fitted on every case, so it has no held-out score of its own.
`python plot.py` redraws `results/dino/geometric/accuracy_vs_latency.svg` (no dependencies).
The poster and the main README call this model "Route-Heading".

Everything is written to `$PSCRATCH/finalproject/dino/geometric/`. Training needs the click
files in `$PSCRATCH/finalproject/dino/geo/` (`tips_clicked.json` for training,
`tips_clicked_fresh.json` for validation) and the advisor's labels in
`/global/cfs/cdirs/m4999/studentdata/CS5470-long-horizon/`. The click files are labels on the
private data, so they are not in the repo. Only aggregate numbers leave Perlmutter: tips,
masks, features and click files are per-case data and stay there.

Experiment switches (environment variables, see `paths.py`): `TIP_BACKBONE=dinov3` or
`dinov3-512` swaps the locator backbone, and `TIP_PRECISION=fp16` runs it in half precision.
Any non-default combination writes to its own folder (`dino/geometric_<backbone>_<precision>`),
so the reported artifacts are never overwritten; copy `masks.npz` (and `heads.pt` for FP16)
into it first. `python latency.py --compare-precision` times FP32 and FP16 back to back.

Options: `route.py --mask cached` uses the CPU masks written by `../../archive/dino_experiments/geo.py`, and
`--mask compute` rebuilds them on the CPU. `--heading skimage` uses skimage's Frangi for the
wire heading (11 ms instead of 2.6 ms, validation AUROC 0.783 instead of 0.780).

## Checks on the two-frame model

- Every fold beats always-advance: test AUROC 0.82 / 0.66 / 0.79 / 0.80 / 0.76, accuracy
  76.8 / 59.7 / 73.2 / 76.5 / 75.6% against 62.3 / 56.9 / 62.0 / 61.7 / 65.9%.
- Accuracy minus always-advance over all 416: +5.3 to +16.1 points (paired bootstrap over
  decisions, 95%), or +4.7 to +16.8 resampling whole procedures.
- Labels shuffled and the classifier refitted in every fold, 200 times, on the same cached
  inputs: AUROC mean 0.48, maximum 0.57.
- An advance and a retract from the same procedure share the target and the anatomy. The
  model ranks the advance higher in 71.8% of 376 such pairs.
- Folds are episode-disjoint, each episode has one target, and the six frames end before
  the action. A longer audit is in `../../archive/dino_experiments/PLAN.md`.

## Limits

- **No untouched test set.** Features were chosen while looking at these 416 cases.
  Validation and test agree, but only new cases would confirm the number.
- **Nine points short of Astra's 82%.** Of 113 errors, 68 are missed retracts and 45 are
  missed advances.
- **Tip labels overlap test folds.** 60 of the locator's training tips are frames of cases
  that appear in some test fold. They are tip positions, never decision labels. Dropping
  every episode the locator saw a frame from cost the earlier model a little, and it stayed
  well above chance. The check was not repeated on the final model.
- **Speed-ups that cost accuracy were rejected.** Computing the vessel mask at 1/3
  resolution dropped validation AUROC to 0.766.
- **Dataset shortcut, not used.** A case's position within its episode predicts the label
  with no image (AUROC 0.71). Any sequence-aware model has to be compared against that.

## What it builds on

- DINOv2 (Oquab et al., 2024): frozen backbone, multi-layer features for dense prediction.
- FM-OSD (Miao et al., 2024): few-shot landmark detection on a frozen encoder, coarse to fine.
- Integral pose regression (Sun et al., 2018): soft-argmax decoding of a heatmap.
- Frangi et al., 1998: vesselness filter, used for the vessel mask and the wire heading.
- DeepCenterline (Guo et al., 2019): minimum-cost paths over a vessel cost map.
- CorPath GRX "Rotate on Retract" (NAVIGATE GRX study): operators pull back to re-aim the
  tip, which is what the heading feature detects.
