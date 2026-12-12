# Poster fact sheet: the Route-Heading pipeline

The poster calls the model "Route-Heading" (it compares the wire's heading with the route to
the target). The code folder keeps its original name, `geometric/`.

Everything here is an aggregate that is already in this repo. No images or per-case data:
those stay on Perlmutter. Figure: `results/dino/geometric/accuracy_vs_latency.svg`
(vector, prints at any size; regenerate with `python plot.py`), with a 3600 px PNG next to
it. The poster draws the same chart natively in Slides: the two-frame model, the four
midpoint classifiers, GPT-6 Astra and the always-advance line.

## One-sentence result

The Route-Heading pipeline predicts the expert's next guidewire move with 72.8% accuracy
(always-advance: 62.3%) in 34 ms per decision, about 100 times faster than GPT-6 Astra,
which the project brief reports at 82% in 3 to 4 s.

## Story in four steps

1. **Midpoint: four image classifiers, all at chance.** ResNet-18, MobileNetV3-S, RepViT-M0.9
   and DINOv2-S scored test AUROC 0.49 to 0.52. Ensembles of pairs did no better.
2. **Diagnosis: perception was not the problem.** A linear probe on frozen DINOv2 patch
   tokens separates wire patches from other vessel patches with AUROC 0.95. The encoder
   sees the wire. One global vector per image cannot say where the tip points relative to
   the target.
3. **Pivot.** The proposal planned four tuning experiments on one baseline (augmentation,
   FP16, class weighting, hyperparameters). Tuning cannot help a model with no ranking
   signal, so we built the relation directly instead: find the tip, find the vessels, and
   compare the wire's heading with the route to the target.
4. **Result.** The first model on this task above always-advance, fully automatic at test
   time (no human labels, no vessel tree).

## How it works

| Step | What happens | Cost |
|---|---|---:|
| Tip | Frozen DINOv2 ViT-S/14 (21.9M parameters), two small heatmap heads (295k each) trained on 116 labeled tips. Coarse pass on the full frame, two passes on full-resolution crops. Run on the first and last frame. | 31.2 ms |
| Vessel mask | Frangi vesselness filter on the roadmap, ported to the GPU. | 87 ms per roadmap |
| Route | Minimum-cost path search from the target: cost 1 on a vessel, 30 off it. | 46 ms per roadmap |
| Heading | Direction of the wire just behind the tip, from a wire-scale ridge filter on a 97 x 97 crop. | 2.6 ms |
| Decision | Logistic regression on 11 numbers. The main one is the cosine between the heading and the first 60 px of the route. | under 1 ms |

Cosine near +1: the target is ahead, advance. Near -1: the wire passed the turn-off and
must come back. In between: right vessel, wrong aim, so the operator pulls back to re-aim.

## Results (416 decisions, five folds pooled, A100, FP32)

| Model | Test AUROC | Accuracy | Advance | Retract | Latency |
|---|---:|---:|---:|---:|---:|
| Always advance | 0.500 | 62.3% | 100% | 0% | |
| MobileNetV3-S (midpoint) | 0.496 | 58.2% | 78% | 25% | 4.3 ms |
| ResNet-18 (midpoint) | 0.486 | 62.3% | 100% | 0% | 6.2 ms |
| RepViT-M0.9 (midpoint) | 0.515 | 62.3% | 100% | 0% | 10.8 ms |
| DINOv2-S classifier (midpoint) | 0.490 | 61.5% | 98% | 1% | 29.0 ms |
| Route-Heading, 1 frame | 0.760 | 69.7% | 80% | 54% | 22.6 ms |
| **Route-Heading, 2 frames** | **0.769** | **72.8%** | 83% | 57% | **34.4 ms** |
| Route-Heading, 6 frames | 0.772 | 72.8% | 82% | 58% | 83.3 ms |
| GPT-6 Astra (brief) | | 82% | | | 3 to 4 s |
| Best open-weight VLM (brief) | | 56% | | | about 1 min |

The 95% interval on the two-frame AUROC is 0.72 to 0.81. On a new roadmap a decision costs
167 ms, because the mask and the route are computed once per roadmap.

## What each part adds (ablation, same folds)

| Inputs | Test AUROC | Accuracy |
|---|---:|---:|
| Target position and depth change, no image | 0.550 | 61.3% |
| Tip-to-target distance | 0.627 | 64.2% |
| Heading-versus-route cosine alone | 0.716 | 70.0% |
| All features, last frame only | 0.760 | 69.7% |
| All features, first and last frame | 0.769 | 72.8% |

## Systems results

| Change | Before | After | Accuracy effect |
|---|---:|---:|---|
| Frangi vessel filter moved from CPU (skimage) to GPU (torch port) | 2.7 s | 87 ms | masks match, IoU 0.9997 or better |
| Wire-heading filter rewritten with Gaussian derivatives | 11.3 ms | 2.6 ms | validation AUROC 0.783 to 0.780 |
| Tip locator batched over frames | | 31.2 ms for 2 frames | none |
| Tip locator in FP16 (`TIP_PRECISION=fp16`, autocast, FP32-trained heads), measured Dec 4 on the A100, not the reported configuration | 31.2 ms | 23.5 ms (two runs: 24.2 and 22.7) | tips move 0.045 px (median; 1.9% move more than 5 px); validation AUROC 0.780 to 0.775, test 0.769 to 0.766, accuracy 72.8% to 73.1% (one decision of 416) |
| Rejected: vessel mask at 1/3 resolution (64 ms) | | | validation AUROC 0.780 to 0.766 |

The locator is 31 of the 34 ms. With the FP16 locator a decision takes about 26.7 ms; all reported numbers stay FP32 to match the baselines' protocol. FP16 only pays off when frames are batched: for one frame it was slower (23.7 ms against 19.5 ms), for six frames about three times faster (26 ms against 81 ms). Reproduce with `python latency.py --compare-precision`.

Backbone check, Dec 4 (`TIP_BACKBONE`, same 116 tips, masks and folds, FP32): DINOv3 ViT-S/16 was not better as the locator backbone.

| Locator backbone | Tip error, held-out clicks (median) | Test AUROC | Accuracy | Per decision |
|---|---:|---:|---:|---:|
| DINOv2 ViT-S/14 at 448 (reported) | 5.0 px | 0.769 | 72.8% | 34.4 ms |
| DINOv3 ViT-S/16 at 448 | 8.6 px | 0.727 | 70.0% | 33.0 ms |
| DINOv3 ViT-S/16 at 512 | 7.5 px | 0.741 | 68.5% | 38.7 ms |

Inference script checked Dec 4: `predict.py check` ran 52 cases from raw image files and made the same decision as the cached features in all 52 (largest feature gap 0.0003). Latency excludes image decoding and host-to-GPU transfer,
the same protocol as the midpoint baselines.

## Error analysis (113 errors: 68 missed retracts, 45 missed advances)

| Group | Cases | Missed retracts | Missed advances |
|---|---:|---:|---:|
| Route starts forward along the wire | 253 | 53 of 58 | 6 of 195 |
| Route sideways | 81 | 13 of 46 | 16 of 35 |
| Route starts backward | 82 | 2 of 53 | 23 of 29 |

- Most missed retracts look like advances to our features: the route is forward and the tip
  is confident. Whatever the expert reacts to there is not in our 11 numbers.
- Missed advances with a backward route point at gaps in the vessel mask ahead of the wire.
- Where the tip locator is unsure (62 cases) the error rate is 47%, against 24% elsewhere.
- The wire was being pushed in on the last step of 414 of 416 histories, so every decision
  is "keep advancing or reverse" and recent motion cannot separate the classes.
- More cases would not help this feature set: accuracy is flat from half the training data
  to all of it.

## Checks

- Every fold beats always-advance. Accuracy gain: +5.3 to +16.1 points (95%).
- Labels shuffled 200 times: AUROC mean 0.48.
- Folds share no episode; no image is shared between episodes; the roadmap frame is always
  earlier than the decision.
- An advance and a retract from the same procedure are ranked correctly in 71.8% of pairs.

## Limits to state on the poster

- Scale: 416 decisions from one simulator, scored with 5-fold cross-validation across
  procedures. (The fuller caveat is under Limits in [`README.md`](README.md).)
- Nine points below Astra, and it is unconfirmed whether Astra was scored on these cases.
- Labels are inferred proxies of the operator's action (dataset README), not verified.
- Simulator data from one expert.

## Likely questions

- **Why did the classifiers fail and this work?** The label depends on a relation between
  three things (tip, heading, route to target). A pooled image feature loses it; 416 cases
  are too few to learn it from pixels.
- **Why frozen DINOv2?** 116 tip labels cannot train a backbone. Frozen features plus a
  295k-parameter head reach 5 px median error on 35 recordings never seen in training.
- **Where does the time go?** One ViT-S forward at 448 is 1,024 tokens; three passes over two
  frames dominate. The classical stages are under 4 ms per decision.
- **Why is the mask per roadmap and not per decision?** The roadmap changes only when the
  operator takes a new one: 183 roadmaps for 416 decisions.
- **What would close the gap to Astra?** A cue for on-route retracts, and more labeled
  decisions from the remaining recordings.

## Deliverables in this folder

| Deliverable | File |
|---|---|
| Inference script | `predict.py` |
| Evaluation, accuracy and checks | `evaluate.py`, `results/dino/geometric/summary.json` |
| Latency | `latency.py` |
| Comparison plot | `plot.py`, `results/dino/geometric/accuracy_vs_latency.svg` |
| Error analysis table | `errors.py` |
| Error analysis notes and rejected variants | `../../archive/dino_experiments/PLAN.md`, Dec 2 section |
