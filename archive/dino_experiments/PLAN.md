# DINOv2 track: dated lab notebook

Status: archived. This is the working notebook as it was written, kept for the record; the
final model and its numbers are in `dino/geometric/`. Some one-off scripts and notebooks it
names were never committed. Midpoint was Mon Nov 9; final was Dec 7.

## Goal

Add the team's one self-supervised transformer: a frozen DINOv2 backbone with a small
trained head that takes a decision point and outputs ADVANCE (1) or RETRACT (0).
The teammates' models are all ImageNet-supervised CNNs (ResNet-18, MobileNetV3-Small,
RepViT-M0.9), so this covers the "accurate but larger" end of the accuracy-latency plot.

**Priority: maximize accuracy, subject to a latency ceiling of ~100 ms per decision
(end to end, one A100, batch 1).** A cardiologist decides several times per second, so
anything under the ceiling counts as real-time; the gap between 10 ms and 50 ms matters
far less than accuracy when the alternative (Astra) takes 3-4 s. Latency is still measured
for every variant. Astra's 82% is a reference until we confirm it was measured on this
416-case set; the comparison we can compute is always-advance on the same test cases.

## Hypothesis

A 2-3 px guidewire in a 1065x1050 frame is a fine, local signal. DINOv2's self-supervised
patch features keep local detail that classification-pretrained features discard, and a
frozen backbone avoids overfitting 267 training cases. Expect DINOv2 > CNNs on accuracy,
with higher latency, and expect 448 px >> 224 px.

## Model

1. Each of the 7 images (goal map, f1..f6) goes through frozen DINOv2 and gives patch tokens.
2. Attention pooling over each image's patches gives one vector per image (not the CLS token,
   which may average away the wire).
3. Each image vector is projected 384 -> 64. The 7 vectors stay in order (goal kept in
   its own slot, not treated as a time step).
4. Depth history becomes ~7 derived numbers: speed in each of the 5 intervals
   (change in depth / change in time), total depth change, and time span. Raw values are
   not used: the last depth and offset are always 0, and spacing varies (0.65-4 s), so
   raw depth hides speed. These go through a small MLP to a 32-dim embedding, so 12
   numbers are not drowned out by 2,688 image numbers. Statistics come from training data only.
5. A small MLP on [7 x 64 image, 32 history] outputs 2 logits.

The same derived history numbers feed the history-only baseline (logistic regression).

## Midpoint scope

| Priority | What |
|---|---|
| Must | DINOv2-S @ 448, frozen, model above; fold 0 at minimum, 5 folds ideally; overall / advance / retract accuracy and latency |
| Nice | History-only baseline; DINOv2-S @ 224 |
| After midpoint | Patch-difference variant, DINOv2-B, 672 px, DeiT-Tiny |

## Variants (each one is a point on the accuracy-latency plot)

| Variant | Question it answers |
|---|---|
| DINOv2-S/14 @ 224 | Low-resolution reference |
| DINOv2-S/14 @ 448 | Main model; does resolution matter for the wire? |
| DINOv2-B/14 @ 448 (if time) | Does a larger backbone help, and at what latency cost? |
| + f6 - f5 difference input (if time) | Does explicit motion help? |

Input is always the full frame, resized (no crop). Resolution is the experimental
variable: 224, 448, and 672 if time allows. If accuracy keeps rising with resolution,
fine wire detail is the bottleneck, which justifies a wire-tip crop (needs a tip
locator) after the midpoint. A crop around `goal_xy` is rejected: the wire tip is often
far from the target, and wrong-branch retracts happen away from it.

Motion, in build order (checked Nov 3: history spans ~4 s, wire depth moves in 415/416
cases, but ~2% of pixels change between frames, so heartbeat/noise move too):
1. Pool each frame, then concatenate (the model above).
2. History-only model (depth history alone) to measure how much images add.
3. Patch-difference variant (subtract same-position patch features before pooling);
   an experiment, not the expected winner, since non-wire motion muddies the differences.

DeiT-Tiny is deferred; add it only if the results raise "is it the architecture or the pretraining?"

## Pipeline

The backbone is frozen, so features are extracted once per variant and cached. Head
training then runs on the cached features in seconds, which makes 5 folds and later
hyperparameter sweeps cheap.

| File | Job |
|---|---|
| `extract.py` | Runs all 416 x 7 images through the backbone once and saves patch tokens (fp16, ~2.3 GB for S @ 448) |
| `head.py` | Attention pooling, history input, classifier |
| `train.py` | Trains the head on cached features for a given fold |
| `evaluate.py` | Accuracy (overall, advance, retract, balanced) and two latencies (below) |

Latency is reported two ways, both batch 1 (one decision point = 7 images + history),
FP32 with TF32 off, 20 warmups and 100 timed runs with CUDA sync, as in `resnet/evaluate.py`.
Both run the backbone live on images, never the cached features.

| Number | Timer covers | Compare with |
|---|---|---|
| Model latency | Preprocessed tensors already on GPU -> backbone -> head -> logits | Teammates' models (same boundary as `resnet/evaluate.py`) |
| End-to-end latency | Decoded uint8 frames in host memory -> GPU copy -> resize/normalize on GPU -> backbone -> head -> decision on CPU | Astra / VLMs and the ~100 ms ceiling |

PNG decoding is excluded from both: in deployment frames arrive as raw pixels from the
video feed. Suggest the team add the end-to-end column too.

Reuse Saesha's `resnet/data.py` loading and split logic rather than writing a third loader.

## Training defaults (midpoint)

Deliberately plain, so the post-midpoint experiments have a clean "before": Nicole's
retract weighting and Amelia's augmentation are measured against this model, and Akhil's
tuning starts from it.

| Setting | Value |
|---|---|
| Loss | Plain cross-entropy, no class weights |
| Optimizer | AdamW, lr 1e-3, weight decay 0.05 |
| Dropout | 0.3 |
| Epochs | One fixed count for all folds, from fold-averaged validation AUROC (expect 30-50) |
| Augmentation | None |
| Seeds | 1 for midpoint; 3 during tuning |

Cached features rule out per-epoch augmentation; see `docs/adr/0001-cache-frozen-features.md`.

## Perlmutter layout

Everything below is in personal space; nothing touches teammates' files.

```
~/cs5470_Final_Project/finalproject/dino/      code (git)
$PSCRATCH/finalproject/shorthorizon2/           dataset copy (read only)
$PSCRATCH/huggingface/                          model weights (HF_HOME)
$PSCRATCH/finalproject/dino/features/<variant>/ cached features
$PSCRATCH/finalproject/dino/runs/<variant>/fold<k>/  checkpoints, results JSON
```

Only aggregate numbers and plots leave Perlmutter. No images, features or per-case outputs.

## Evaluation

- Fold 0 for first results; all 5 folds for the midpoint table if time allows.
- Checked on Perlmutter (Nov 3): the 5 test sets partition the 416 cases exactly (no overlap),
  so report pooled test accuracy over all 416 (about ±2%). Test sizes are uneven:
  69 / 72 / 71 / 81 / 123.
- Choose variants and settings by the selection metric: validation AUROC averaged over folds.
  It is threshold-free, unaffected by the 62/38 imbalance, and smoother than accuracy on
  ~30 validation retract cases. Balanced accuracy is not used for selection because it
  conflates the model with its 0.5 threshold.
- Use one fixed epoch count for all folds, chosen from fold-averaged validation curves;
  no per-fold best-epoch picking.
- Report on test at threshold 0.5: overall accuracy (headline, comparable to Astra and
  always-advance), advance accuracy, retract accuracy, balanced accuracy.
- ROC plot with baselines as operating points, if per-class baseline numbers are available.
- Run test only on final settings.
- Raise with the team: everyone should pick by the same rule (Saesha's script uses val loss).

## Timeline

| When | Task |
|---|---|
| Tue Nov 3 – Wed Nov 4 | Tell the team; clone repo; install timm; download weights on login node. (Done Nov 3: data copied, fold check, motion check.) |
| Thu Nov 5 | Write the four files; extract S @ 448; train fold 0; beat always-advance on validation |
| Fri Nov 6 – Sun Nov 8 | Remaining variants; 5 folds; results table; look at ~10 errors on Perlmutter |
| Mon Nov 9 | Send numbers for the shared plot; 1-2 slides |
| Nov 9 – Dec 1 | Hyperparameter tuning on the team's selected model, always 5-fold |

## Results log

Nov 3, first run: validation pooled over 5 folds (352 cases, always-advance = 56.2%), default
training settings, 40 epochs, threshold 0.5.

| Run | AUROC | Overall | Advance | Retract | Model / end-to-end latency |
|---|---|---|---|---|---|
| DINOv2-S @ 448 | 0.483 | 54.0% | 78.8% | 22.1% | 28.8 / 30.5 ms (A100, FP32) |
| History-only | 0.525 | 56.0% | 96.0% | 4.5% | — |

Both are at chance. The DINO head overfits: on fold 0 its train loss falls 0.74 -> 0.40 while
val loss rises 0.72 -> 1.01 and val AUROC never clearly exceeds 0.55. Latency is well under
the 100 ms ceiling.

Nov 3, diagnostics (`probe.py`):

- **Recent motion says nothing about the next move.** The wire was advancing in the last
  interval in 377/416 cases; P(next = advance) is 0.62 whether it was advancing (0.62) or
  still (0.68), i.e. the base rate. Decision points are "keep pushing or pull back" moments.
- **Heavily regularized head** (S @ 448, 15 epochs, wd 0.5, dropout 0.5): val AUROC 0.523,
  collapses to always-advance.
- **Logistic-regression probes**, 42 combinations (S @ 224/448/672, B @ 448; CLS goal+f6,
  CLS all 7, mean patch, CLS differences, top-k patch differences; with/without history):
  best pooled val AUROC 0.582 (B @ 448, CLS goal+f6 + history). Mean-patch and
  patch-difference probes are at or below chance.
- **That best probe fails on test**, chosen in advance, pooled over all 416 cases:
  AUROC 0.507 (B @ 448), 0.501 (S @ 672), 0.507 (S @ 448). The validation edge was
  selection noise.
- **Latency** (model / end-to-end, A100 FP32): S @ 224 7.5 / 9.1 ms; S @ 448 28.8 / 30.5 ms;
  S @ 672 80.0 / 82.0 ms; B @ 448 88.6 / 90.3 ms.

Conclusion: frozen DINOv2 features, pooled per image, carry no usable signal for this
decision at any tested resolution or size. The decision likely depends on where the wire tip
is relative to the path to the target, a small geometric relation that generic frozen
features, pooled, do not keep.

Nov 3, human check (Akhil, non-expert, `$PSCRATCH/finalproject/dino/human_check.ipynb`,
23 of 30 random cases answered, 1 unsure): 77% (17/22) vs. always-advance 64% (14/22) on the
same cases. Advance 14/14, retract 3/8. Every retract call (3/3) was right; all 5 errors were
missed retracts. Picking 3 true retracts out of 8 by chance with 3 guesses has p ~ 0.04
(56/1540), so some retracts are visibly identifiable, but n is small.

Nov 3, local multiple-instance model (`local.py`): a shared per-patch MLP over the DINO patch
grid (goal / f6 / f6 - f1 at the same position), aggregated by max, top-8 or mean, so the
model can fire on one small place. 36 configs across S @ 448, S @ 672, B @ 448: val AUROC
0.47-0.55, all at chance; best (S @ 672, mean, f6+diff, val 0.546) scored **0.513 on pooled
test**. So DINO's 14-px patch tokens do not encode the 1-3 px wire tip even when the model
is allowed to look locally. The tip finder must come from somewhere else (thin-line filter +
frame differencing, or a small model trained on clicked tips at full resolution).

Nov 4, geometric pipeline, first full run (`geo.py`, `tip.py`, `rule.py`; outputs in
`$PSCRATCH/finalproject/dino/geo/`):

- **Vessel map**: Frangi (sigmas 3-13) on `goal_raw.png`, hysteresis threshold, closing,
  skeleton; along-vessel distance to target as a min-cost path (cost 1 on vessels, 25 off).
  Vessel mask covers ~6.7% of the image. Target lands within 15 px of a detected vessel in
  **342/416 (82%)**; median 5 px. Skeleton is fragmented (median 8 pieces), hence the cost-path
  distance instead of a hard graph.
- **Automatic tips** (label-free, unverified): candidates A (moving thin line nearest target)
  and B (thin-line endpoint with most motion) disagree almost always (median 440 px apart).
- **Rule on automatic tips**, no fitting, all 416 cases, AUROC for retract:
  A: 0.54 (progress), and A's progress is 0 for both classes, i.e. A sits on a static
  structure. B: 0.56 (progress), 0.55 (moved away); retract cases "moved away from target"
  53% vs 43% for advance. Weak but in the right direction.
- Blocking question: is this the tip finder or the rule? Only the 30 clicked tips
  (`tip_clicks.ipynb`) can tell: the rule on clicked tips isolates the rule; candidate error vs
  clicks isolates the tip finder.

Nov 6, clicked tips (Akhil, `tip_clicks.ipynb`, same 30 cases as the human check, tip visible
in f6 and f1 in 30/30):

- **Both automatic tip finders fail.** Median error vs. click: A 170 px (f6) / 335 px (f1),
  B 239 / 219 px; within 50 px only 7-20% of the time. The AUROC 0.56 above was noise.
- **With correct tips the progress rule is weak**: AUROC 0.627 (-progress), 0.597 (moved
  away), 0.51 (d6), n = 29-30, so roughly +-0.1.
- **Retract is anticipatory.** Retract cases still made progress toward the target (median
  34 px along the vessel vs. 68 px for advance) and only 42% had moved away. The operator
  retracts when the tip is about to enter the wrong branch, before it has gone the wrong way.
  The cue is the tip's heading at the bifurcation, not its past trajectory.

Nov 7, resolution and fine-tuning (`extract.py --tiles 2`, `wire_probe.py`, `finetune.py`;
jobs `ab.sh`, `c.sh`; ~1.5 GPU-hours in total):

- **Frozen DINOv2-S patch tokens see the wire.** Logistic probe per patch, trained on the train
  group and scored on the pooled test groups: wire vs. other *vessel* patches AUROC **0.951**
  (448 full frame, 33 px/patch) and 0.950 (2x2 tiles, 17 px/patch); wire vs. all patches
  0.979 / 0.985; target-circle control 0.991 / 0.986. The clicked tip's patch ranks in the
  top 3.4% (median) of its image by wire score, in the top 5% for 53% of cases, with no tip
  supervision. The Nov 3 conclusion "patch tokens do not encode the wire" was wrong; what
  they do not give a pooling head is the decision.
- **Tiles do not help the decision**: tiled head val AUROC 0.508; tiled MIL test 0.44;
  latency 106 / 108 ms (over budget).
- **Fine-tuning memorizes**: last 4 blocks + head on 2x2 tiles of goal, f1, f6, 20 epochs,
  5 folds in parallel (15 min each): pooled **val AUROC 0.563, test 0.502**. Train loss
  reaches 0.002; val AUROC peaks ~0.59 around epochs 5-13 then falls.

Conclusion as of Nov 7: perception is not the bottleneck. The features locate the wire; no
model learns the decision from 416 labels because the decision is relational (tip heading vs.
the branch that leads to the target). A human gets 77% from the same images. Everything
tested in the "bigger / sharper / trained backbone" direction is now closed.

Literature check (ChatGPT deep research, Nov 6-7; verify each before citing): closest
precedents are Cao et al. (same Mentice simulator, device segmentation U-Net from 102
images, tip + heading from the skeleton, 33 ms), FM-OSD (frozen DINO + small decoders, one
annotated template, ~1.5 mm on X-rays), Scarponi et al. (state = tip curvature vs. the
wrong branch, anticipatory by design), MSLNet / Ravigopal (endpoint tangent by PCA over the
distal 10-40 px). No paper shows a 30 -> 100 -> 150 tip-label learning curve on frozen
DINOv2; that would be ours.

## Midpoint story (poster, Nov 9)

1. No model beats always-advance (62.3%) yet: DINO heads, probes, MIL, tiles, fine-tuning all
   AUROC 0.50-0.56; speed is fine (9-29 ms).
2. The images do contain the answer: human 77%, all retract calls right.
3. DINO sees the wire (patch AUROC 0.95) but cannot decide; fine-tuning memorizes.
4. Retract is anticipatory (clicks): heading at the bifurcation, not progress.
5. Plan: tip locator on the frozen features (~100 clicks), heading-vs-branch rule, then a
   local-crop classifier where the team's augmentation / weighting / tuning experiments fit.

## After the midpoint (Nov 12 - Dec 1)

Revised Nov 12 after the advisor data release (see the dated note below). One line of work:
locate the tip, turn it into geometry relative to the goal, decide from the geometry. Each
step has a gate that says when to stop or fall back.

| # | Step | Gate | Target date |
|---|---|---|---|
| 1 | **Tip label set.** 68 long-horizon labels + 30 clicks, split by recording so no training frame shares a recording with the shorthorizon2 test episodes of the fold under evaluation. Tool fragment endpoints cached as proposals. | labels loaded, splits written | Nov 13 |
| 2 | **Tip locator** (FM-OSD recipe): frozen DINOv2-S @ 448 patch grid -> small conv heatmap head -> soft-argmax -> native-resolution refinement crop. Baseline: template matching against clicked tips, no training. | median error < 20 px on held-out recordings; report at 30 / 60 / 100 labels | Nov 17 |
| 3 | **Geometric rule on all 416.** Tip in f1 and f6 -> progress toward target and heading vs the on-path branch at the nearest junction (waldo-extra trees where available, branch tool elsewhere). Logistic regression on the scalars, 5 folds pooled. | pooled test AUROC > 0.60 | Nov 20 |
| 4 | **Crop decision model.** Native-res crop around the located tip + goal-map crop + geometric scalars + history -> small head. Class weighting (Nicole), augmentation (Amelia), HP sweep (Akhil) plug in here, selection by val AUROC only. | beats step 3 on pooled test by more than 1 SE (~0.03 AUROC) | Nov 27 |
| 5 | **Error analysis** on clicked cases: tip not found / graph wrong / both right but label disagrees. The last bucket is the anticipatory-retract ceiling. | share of each bucket reported | Nov 29 |
| 6 | **Latency**, model and end-to-end, same protocol as the midpoint. Vessel graph is per episode and does not count per decision. | numbers in results/ | Dec 1 |

Fallbacks: if step 2 misses the gate, train a U-Net wire segmenter (Ambrosini-style) on the
same labels, optionally pretrained on CathAction, and take the distal skeleton endpoint. If
step 3 misses the gate with a working locator, the geometry is not the signal and the
remaining budget goes to error analysis and the write-up. A small open-weight VLM is
considered only as a decision head fed the tip coordinate and progress as text, after step 3
clears, and only on fold 0 first.

Asks for Jamal this week: whether Astra's 82% was measured on these 416 decisions; whether
the 68 long-horizon tip labels may be used to train a locator applied to shorthorizon2.

Closed, with the evidence: fine-tuning DINO (Nov 7, test 0.50); higher resolution / tiles
(Nov 7); DeiT-Tiny (weaker backbone, same approach); V-JEPA / video (motion at chance);
VLM from raw frames (seconds of latency, 56% best open-weight on the clinical benchmark;
our own 4 backbones show the failure is lost geometry, not encoder capacity); more clicking
as a step of its own (label budget met by the advisor data).

### Nov 12: advisor data and the guidewire-tip tool

Jamal released three private folders under `/global/cfs/cdirs/m4999/studentdata/` (never
download or share): `CS5470-long-horizon/` (100 native frames, 68 with tip + branch-point
pixel labels; classical `guidewire-tip` and `branch-map` tools with benchmark results;
VLM baseline prompts and answers), `shorthorizon2/` (our 416), `waldo-extra/` (60 reviewed
vessel trees with centerline polylines, roots, anatomy groups). Overlap by recording with
our 120 episodes: 16 of 39 long-horizon recordings, 13 of 60 waldo-extra recordings, so
any locator trained on those labels must be split by recording against our folds.

Tip tool (ridge-fragment detector, CPU, 0.8 s per frame) scored against the 30 clicked
cases, f1 and f6, 60 frames:

| | frames |
|---|---:|
| tip proposed | 40 |
| within 20 px of click | 24 |
| wrong end of the right fragment | 11 |
| abstained (ambiguous 11, not found 9) | 20 |
| a detected fragment has an endpoint within 20 px of the click | 45 (f6 26/30, f1 19/30) |

So the wire fragment is found in three quarters of frames and the loss is end selection
and abstention, as the tool's own README says. Two cheap fixes using the frame pair:
taking the endpoint that stays put across f1 and f6 as proximal gives f6 right in 19/30
(tool alone 16/30); snapping f1 to the endpoint nearest the f6 tip gives f1 right in
14/30. Both frames right in 14/30, not enough to run the geometric rule on all 416 from
the tool alone. Median clicked tip motion f1 to f6 is 110 px, so the motion signal is large
when the tip is found.

Consequences for the plan: step 1 (clicks) shrinks, since the 68 labelled tips plus 30
clicks reach the ~100 budget; the tool is an offline candidate generator for step 3 (its
fragments are good proposals, its end choice is not), not a runtime component at 0.8 s;
step 2 can use `waldo-extra` trees and the branch tool's junctions as the vessel graph
instead of the hand-built map; the long-horizon `baselines.csv` gives per-frame Astra and
GPT-5.6 answers for a localisation task on these frames, which is the closest we can get
to checking what the hosted models actually see. Scripts: `$PSCRATCH/finalproject/tiptool/`.

### Nov 26: fresh clicks, tip locator, first above-chance result

Fresh validation clicks: 35 cases from recordings unseen in the original 30 (30 with the tip
visible in both frames; dye visible in 24). Scripts and outputs in
`$PSCRATCH/finalproject/tiptool/`; nothing below is in the repo yet.

What the clicked tips say (AUROC for advance, bootstrap 95%):

| feature | fresh | all clicked |
|---|---:|---:|
| progress toward target, f1 to f6 | 0.57 (0.34-0.79), n=30 | 0.62 (0.49-0.77), n=60 |
| tip-to-target distance in f6 (closer = advance) | 0.74 (0.56-0.89), n=35 | 0.70 (0.55-0.83), n=65 |
| same, along the hand-built vessel graph | 0.57 | 0.52 |

The tip moves toward the target in 86% of advances and 91% of retracts, so motion does not
separate the classes; position relative to the target does (median distance 333 px for
advance, 507 px for retract). Part of this is the target's own position: goal distance from
image centre alone gives 0.59 on all 416, and a no-image logistic baseline (goal x, y, radius,
depth change; official folds) scores pooled test AUROC 0.566 (0.51-0.62). That is the bar.

Tip locator v2: frozen DINOv2-S @ 448, blocks 6/9/12 concatenated (1152-d), conv heatmap head
(1x1, 3x3, 1x1), coarse pass on the full frame then two native-resolution 448 crops, 5x5
soft-argmax. Trained on 116 tips (60 original clicks, 56 advisor labels; 12 advisor frames
dropped for sharing a validation recording). v1 with last-layer tokens only did not fit even
the training tips (median 38 px seen, 69 px unseen).

| fresh clicks, unseen recordings | median error | within 20 px |
|---|---:|---:|
| f6 (n=35) | 4.6 px | 0.97 |
| f1 (n=30) | 6.7 px | 0.77 |
| classical tool, falling back to the locator | 7.8 px | 0.71 |

Latency 19 ms per frame, batch 1 (measured on an A100-SXM4-80GB, not the protocol's 40GB card).

Rule on all 416 with located tips, logistic fit on each fold's train split, pooled test:

| features | AUROC | accuracy | retract recall |
|---|---:|---:|---:|
| no image: goal position + depth change | 0.566 (0.51-0.62) | 62.7% | 0.09 |
| tip-to-target distance (f6 only) | 0.623 (0.56-0.68) | 64.7% | 0.25 |
| + progress, goal position, depth change, tip xy, tip motion | 0.644 (0.59-0.70) | 64.7% | 0.27 |

Caveats: the fresh set was looked at for both locator versions; 60 of the locator's training
tips are frames of cases that also appear in test folds (tip labels only, no decision
labels); five inference modes and several feature sets were printed and all sit within
0.61-0.65, so the single-feature row is the one to quote.

### Nov 26 (later): on-path features from the reviewed vessel trees

Why far means retract: the expert retracts when the tip has left the route to the target.
Using the `waldo-extra` trees (directed from the root), each located tip and the target are
snapped to the tree and the tip's position is expressed relative to the root-to-target path:
off-path depth (how far past the turn-off, 0 on the path), remaining distance along the
path, on-path flag (off-path depth < 15 px), target ahead of the tip by root distance, and
the f1-to-f6 change in tree geodesic and in off-path depth.

- Coverage: a tree's `member_episodes` covers 90 of our 120 episodes (306 cases). Trees come
  from another recording of the same anatomy and view, so each is registered to the case's own
  roadmap skeleton by a translation search (chamfer 13.4 px before, 6.9 px after; median shift
  19 px). For the other 110 cases the best-registering of the 60 trees is used when its
  chamfer score is within the covered cases' 90th percentile (100 accepted); the same blind
  matching picks the assigned tree for 80% of covered cases. 406 cases end up with a tree; the
  remaining 10 fall back to the distance-only model.
- Tip on the path: 83% of advances, 47% of retracts.

Logistic per fold on the train split; pooled validation and pooled test:

| features | val AUROC | test AUROC | test acc | adv / ret recall |
|---|---:|---:|---:|---:|
| no image: goal position + depth change | 0.585 | 0.566 (0.51-0.62) | 62.7% | 0.95 / 0.09 |
| tip-to-target distance | 0.614 | 0.623 (0.56-0.68) | 64.7% | 0.89 / 0.25 |
| distance + tree features, raw trees, 306 cases | 0.714 | 0.686 (0.63-0.74) | 70.0% | 0.85 / 0.45 |
| distance + tree features, registered + matched trees | 0.716 | 0.717 (0.66-0.77) | 70.4% | 0.86 / 0.45 |

Checks on the last row: per-fold test AUROC 0.75 / 0.66 / 0.70 / 0.77 / 0.73, accuracy above
always-advance in every fold; accuracy minus always-advance +3.1 to +13.2 points (paired
bootstrap); label-permutation null for the whole fold pipeline tops out at 0.58; balanced
accuracy 0.655. On the fresh clicked cases the on-path flag from located tips agrees with
the one from clicked tips in 97% (AUROC 0.79 located, 0.82 clicked, n=35).

Leakage audit (`audit.py`, `audit2.py`), all on the distance + tree model:

| check | result |
|---|---|
| episode overlap train/test, train/validation, any fold | 0 |
| targets per episode | exactly 1 in all 120, so the target cannot encode the label within an episode |
| advance/retract pairs from the same episode and target ranked correctly | 73.4% of 376 pairs |
| zero-training rule "advance iff tip on path", 406 cases | accuracy 71.2% vs 62.1%, AUROC 0.676 |
| drop the 30 cases whose frames trained the locator | AUROC 0.711 |
| drop every episode the locator saw any frame from (n=280) | AUROC 0.692, accuracy 68.6% vs 61.8% |
| hold out whole anatomies (38 trees in 5 groups) | AUROC 0.736 (0.68-0.78) |
| single-frame model, frame 6 + target, no motion features | AUROC 0.702 (0.65-0.75) |
| window shows the retract already happening? | no: depth increases over the window in 95% of advances and 91% of retracts |
| per-case metadata only (goal, depth, timestamps) | AUROC 0.577 |

Can the automatic roadmap skeleton replace the human tree? (`auto_path.py`) Same features
computed by shortest paths on the per-case skeleton from `geo.py`, with only the root point
taken from the registered annotation: pooled val 0.631, test AUROC 0.648 (0.59-0.70),
accuracy 67.3%, retract recall 0.34. Tip on path: 71% of advances, 55% of retracts (83% / 47%
with human trees). The skeleton's connectivity is the weak part: the root is a median 90 px
from the target-connected skeleton and tips snap at 19 px. So of the 0.62 to 0.72 gain,
about a quarter survives with a fully automatic vessel map today; the rest needs a better
vessel extractor (train one on the 60 reviewed centerlines, anatomy held out).

Dataset shortcut found, not used by the model: a case's position within its episode predicts
the label with no image (first sampled decision of an episode is advance 37% of the time,
later ones 63-81%; after an advance the next case is an advance in 154 of 166 pairs).
Order features alone give pooled test AUROC 0.706. Geometry is not a proxy for it: within
first-in-episode cases the geometry model scores 0.698, within later cases 0.709, and
geometry + order reaches 0.754. Any sequence-aware model must be compared against 0.71.

Limits: the trees are human-reviewed annotations, one per anatomy and view, and are not
produced by the pipeline; this is information the midpoint baselines and the VLM reference
numbers did not have; the classical branch tool is not good enough to replace them yet.
Feature sets were explored while looking at pooled test numbers, so validation and test are
both reported; they agree. Goal still snaps to the tree within 15 px in only 57% of cases,
so alignment is the next thing to improve. Scripts: `onpath2.py`, `onpath3.py`,
`tree_registration.json` in `$PSCRATCH/finalproject/tiptool/`.

### TODO (noted Nov 26)

- [x] **No human tree at test time** (done Nov 26, `minpath.py`, `root_locator.py`). Two
  changes. (a) Paths are minimal-cost paths over the automatic vessel mask from `geo.py`
  (cost 1 on vessel, K off vessel, 3x downsampled grid), which tolerates the gaps that broke
  the skeleton graph; this is the DeepCenterline recipe with a hand-made cost map. (b) The
  root comes from a heatmap locator trained on the 60 reviewed roots with anatomies held out
  (5 anatomy folds): median error 28 px on unseen anatomies, 68% within 100 px, 17% worse
  than 200 px. K picked on validation (30).

  | vessel map / root | val AUROC | test AUROC | test acc | ret recall |
  |---|---:|---:|---:|---:|
  | none (distance only) | 0.614 | 0.623 (0.56-0.68) | 64.7% | 0.25 |
  | automatic mask + minimal path / learned root (fully automatic) | 0.679 | 0.684 (0.63-0.74) | 66.1% | 0.36 |
  | automatic mask + minimal path / annotated root | 0.718 | 0.706 (0.65-0.76) | 68.3% | 0.40 |
  | reviewed tree, registered | 0.716 | 0.717 (0.66-0.77) | 70.4% | 0.45 |

  Remaining gap is mostly the root (17% gross failures) and the mask being wider than a
  centerline. Still open here: a learned vessel cost map from the 60 centerlines (needs an
  upsampling decoder; a linear head on 14 px patches is too coarse for thin vessels), and a
  more robust root.
- [ ] **Ask Jamal for more decision cases.** We have decision points for 120 recordings. The
  three shared folders name 320 distinct recordings in total (290 appear in `waldo-extra`
  member lists; 200 have no decision cases given to us), and the project brief says 512
  procedures were collected. Fresh cases would be an untouched test set (fixes the test-set
  reuse caveat) and more training data.
- [ ] **Ask Jamal how decision points were sampled.** First sampled decision of an episode is
  a retract 63% of the time; order-in-episode alone scores 0.706. Is that a property of the
  procedures or of the sampling, and was Astra's 82% measured on these same 416 with the
  same inputs?

**On-route retracts (Nov 26, `retract_analysis.py`, `retract_gated.py`).** With reviewed trees
281 cases are on route (208 advance, 73 retract) and 125 off route (44 advance, 81 retract).
The model catches 84% of off-route retracts and 5% of on-route ones. Two hypotheses from the
literature, tested inside the on-route cases:
- steering before a branch (CorPath "Rotate on Retract"): weak. Retract rate 36% within 40 px
  of the next junction or target vs 24% farther (n=47 / 234); AUROC 0.56 (0.47-0.64).
- buckling (wire fed in but tip not advancing): no. Slack AUROC 0.47.
- what does separate them is less motion: wire fed in 10.9 mm vs 19.6 mm, tip moved 10.0 mm
  vs 18.3 mm, AUROC 0.67 (0.59-0.74) for tip movement. Off route the relation reverses.
A gated model (separate logistic for on-route and off-route cases, same features) raises
pooled val AUROC to 0.742 and test to 0.737 (0.69-0.78), but accuracy stays at 68-70% and
on-route retract recall stays near zero at the default threshold: ranking improves, decisions
do not. Boosted trees on everything: test 0.687.

### Nov 26 (night): wire heading, and a root-free pipeline (current best, fully automatic)

**Heading is the on-route signal** (`tips6_crops.py`, `onroute_feats.py`, `final_model.py`).
Wire heading at the tip = direction from the thin dark ridge 10-44 px behind the located tip
(Frangi, sigma 1-2) to the tip. Inside the 281 on-route cases, cosine between heading and
the route direction scores AUROC 0.733 (0.66-0.80); retract rate is 52% when the wire points
off the route (cos < 0.85, n=82) and 15% when aligned (n=199). This is the "retract to
re-aim" behaviour (CorPath Rotate on Retract). Gated model with heading on reviewed trees:
val 0.801, test AUROC 0.779 (0.73-0.82), accuracy 71.6%, on-route retract recall 0.40 (was
0.05). Also tested: six-frame tip dynamics (no gain beyond window totals); DINOv2 crop
descriptors around the tip, which carry signal only when the crop is rotated to the route
direction (on-route test AUROC 0.73 aligned vs 0.48-0.57 unrotated; +0.006 on top of heading).

**Root locator v2 did not help** (`root_locator2.py`): trained on 779 in-domain frames with
roots transferred from registered trees, anatomies held out, consensus over each episode's
frames. Median error 33 px, still 17% beyond 200 px (11% on supplied-tree cases). Every frame
of an episode agrees (median support 1.00), so failures are systematic per anatomy.

**Root-free pipeline** (`rootfree.py`, `rootfree_audit.py`): no tree and no root. One
Dijkstra from the target over the Frangi-mask cost grid gives the cheapest path from any
point to the target. Features: cosine between the wire heading and the first 30/60/100 px
of that path (forward along the wire vs back along it), path length, detour ratio, path
progress f1 to f6, tip-to-target distance, tip motion. Nothing human-made at test time.

| model (logistic, official folds) | val AUROC | test AUROC | test acc | adv / ret recall |
|---|---:|---:|---:|---:|
| forward/backward cosine alone (c60) | 0.734 | 0.719 (0.67-0.77) | 70.0% | 0.87 / 0.42 |
| 1 frame (f6 + target) | 0.764 | 0.761 (0.71-0.81) | 70.2% | 0.80 / 0.54 |
| 2 frames (f6 + f1) | 0.780 | 0.771 (0.72-0.82) | 73.6% | 0.83 / 0.59 |
| 6 frames, all root-free features, l2 0.1 | 0.786 | 0.775 (0.72-0.82) | 72.8% | 0.82 / 0.58 |

K=30 (val-picked over 10). Zero-training rule "advance iff the path to the target starts
forward along the wire (cos > 0.5)": 71.2% vs 62.3%. Checks on the 6-frame model: every fold
above always-advance (AUROC 0.82 / 0.72 / 0.76 / 0.81 / 0.77); accuracy minus always-advance
+5.0 to +15.9 points; permutation null max 0.59; same-episode pairs ranked right 76%;
first-in-episode cases 0.73, later 0.78; episodes the locator never saw 0.77 (72.5%);
whole anatomies held out 0.76. Errors left: 47 missed advances, 66 missed retracts.
Averaging with the reviewed-tree model gives 0.809, so the two are not redundant.

Latency of the root-free pipeline (`lat_gpu.py`, `lat_cpu.py`): midpoint protocol on an
A100-SXM4-40GB (batch 1 decision, frames on the GPU, 20 warm-up + 100 timed, synchronized,
median, FP32, TF32 off); CPU steps single-threaded on an EPYC 7763.

| per decision | 1 frame | 2 frames | 6 frames |
|---|---:|---:|---:|
| tip locator (GPU; coarse + 2 fine DINOv2-S passes per frame, frames batched) | 19.5 ms | 31.7 ms | 81.7 ms |
| wire heading, Frangi on a 97x97 crop (CPU) | 11.3 ms | 11.3 ms | 11.3 ms |
| path trace + features + logistic (CPU) | 0.4 ms | 0.4 ms | 0.4 ms |
| total | 31 ms | 43 ms | 93 ms |
| test AUROC / accuracy | 0.761 / 70.2% | 0.771 / 73.6% | 0.775 / 72.8% |

Once per episode, not per decision: vessel mask 2.5 s (Frangi, 6 scales, full frame) and
55 ms for the grid graph + Dijkstra from the target. One DINOv2-S forward at 448 with the
three-layer features is 6.0 ms; backbone 21.9M frozen parameters, two heads of 295k each.
The 2-frame model is the one to present: same accuracy as 6 frames at half the latency.
In a stream the f1 tip was already computed, so the marginal cost is the 1-frame column.

### Nov 26 (late): the pipeline moved into the repo, with two speed-ups

The root-free pipeline now lives in [`geometric/`](../../dino/geometric/README.md) (`locator.py`,
`roadmap.py`, `route.py`, `evaluate.py`, `latency.py`) and was rerun end to end from that
code; aggregates are in `results/dino/geometric/summary.json`. The retrained locator matches
the scratch one (fresh clicks: median 5.0 px, f6 97% within 20 px) and the reference
configuration reproduces the scratch numbers (2 frames: val 0.783, test 0.768, 73.8%).

Speed-ups, each accepted only if pooled validation AUROC of the 2-frame model stayed within
0.01 of the reference:

| change | val AUROC | test AUROC | accuracy | kept? |
|---|---:|---:|---:|---|
| reference: skimage Frangi for mask and heading | 0.783 | 0.768 | 73.8% | |
| wire heading with our Gaussian-derivative Frangi (11.3 ms to 2.6 ms) | 0.780 | 0.769 | 72.8% | yes |
| vessel mask on the GPU, a line-for-line torch port of skimage's Frangi (2.7 s to 87 ms; IoU with the CPU masks at least 0.9997) | 0.780 | 0.769 | 72.8% | yes |
| vessel mask at 1/3 resolution (64 ms) | 0.766 | 0.767 | 70.0% | no |
| native-resolution vesselness, clean-up at 1/3 resolution | 0.744 | 0.716 | 69.0% | no |
| our own native-resolution Frangi on the CPU (1.15 s; IoU 0.48 with skimage's because skimage fixes gamma at the first scale and uses sigma / sqrt(2) twice) | 0.774 | 0.764 | 70.4% | no |

Why the mask mattered for latency: the goal map changes within an episode (183 distinct
roadmaps for 416 decisions, up to 6 in one episode), so the mask is not a once-per-procedure
cost. With the CPU filter a decision on a new roadmap took 2.8 s, close to Astra's 3-4 s.

Final numbers, 2-frame model, A100-SXM4-40GB, FP32: val 0.780, test AUROC 0.769
(0.72-0.81), accuracy 72.8%, advance 82.6%, retract 56.7%; per decision 34.4 ms (locator
31.2, heading 2.6, path trace and features 0.6); on a new roadmap 167 ms; averaged over the
dataset's roadmap changes 92.7 ms. 1 frame: 0.761 / 0.760 / 69.7% at 22.6 ms. 6 frames:
0.780 / 0.772 / 72.8% at 83.3 ms. Checks rerun on the committed code: every fold above
always-advance, accuracy minus always-advance +5.3 to +16.1 points, permutation null
maximum 0.57, same-episode pairs ranked right 71.8%.

These numbers supersede the latency table above, which timed the skimage heading and
counted the vessel mask as a once-per-episode cost.

Review notebook for Akhil: `$PSCRATCH/finalproject/dino/onroute_review.ipynb` (20 on-route
retracts + 20 on-route advances, blinded guess then reason; saves to
`geo/onroute_review.json`; last cell prints counts only).

Still open after those: look at on-path retracts on the node to see what the expert reacts
to; features and a crop model for them; protocol latency on the 40 GB card; move the
`tiptool` scripts into the repo.

### Dec 2: error triage and cheap improvements (nothing adopted)

Rule fixed before running: adopt a change only if pooled validation AUROC rises by at least
0.01 over the committed 2-frame model (val 0.780, test 0.769, 72.8%). Scripts are
`improve.py`, `improve2.py`, `improve3.py`, `improve4.py`, `triage2.py` and `audit3.py` in
`$PSCRATCH/finalproject/tiptool/`. Recomputed features match the saved ones exactly.

| Change to the 2-frame model | Val AUROC | Test AUROC | Accuracy | Adopted |
|---|---:|---:|---:|---|
| none (committed) | 0.780 | 0.769 | 72.8% | |
| + last depth step, last two steps | 0.780-0.781 | 0.768-0.769 | 72.8-73.1% | no |
| + share of steps advancing / retracting, reversals | 0.785 | 0.771 | 73.3% | no |
| + all seven depth-history features | 0.781 | 0.765 | 74.0% | no |
| + push speeds (mean, last, peak), frame timing | 0.779-0.784 | 0.764-0.769 | 72.8-73.1% | no |
| + pushed-but-not-progressing ("slip") | 0.780 | 0.765 | 72.1% | no |
| target snapped onto the nearest vessel pixel (45 / 150 px / always) | 0.777-0.778 | 0.768 | 72.8% | no |
| off-vessel cost 3 / 10 / 100 instead of 30 | 0.773 / 0.787 / 0.783 | 0.748 / 0.769 / 0.769 | 72.1 / 72.6 / 70.7% | no |
| + route cosine at a second cost, or mean / max over four costs | 0.779-0.785 | 0.768-0.772 | 72.4-73.6% | no |
| + tip-to-mask, target-to-mask, path-off-mask distances | 0.774 | 0.766 | 71.9% | no |
| + locator confidence (f6, f1) | 0.764 | 0.760 | 73.3% | no |
| + cosine squared, cosine x log distance, target-ahead-but-route-back term | 0.777-0.780 | 0.768 | 71.9-73.1% | no |
| + log distances | 0.784 | 0.772 | 72.4% | no |
| decision threshold picked on each fold's validation group | | | 70.4% | no |

Depth history carries nothing by itself (depth-only model: val 0.568, test 0.538). The
reason is a property of the data: the wire was being pushed in during the last step of 414
of the 416 histories. Every decision is "keep advancing or reverse", so recent motion cannot
tell the two classes apart.

More training cases would not help this model. Test AUROC with 25 / 50 / 75 / 100% of each
train group: 0.745 / 0.760 / 0.765 / 0.769. Fitting on train plus validation: 0.763.

Where the 113 errors are (pooled test predictions; used for diagnosis only, no feature was
built from it):

| Group | Cases | Retracts | Missed retracts | Advances | Missed advances |
|---|---:|---:|---:|---:|---:|
| route starts forward along the wire (cosine > 0.5) | 253 | 58 | 53 | 195 | 6 |
| route sideways | 81 | 46 | 13 | 35 | 16 |
| route starts backward (cosine < -0.5) | 82 | 53 | 2 | 29 | 23 |
| f6 tip confidence below 0.8 (overlaps the rows above) | 62 | 28 | 15 | 34 | 14 |

- 53 of the 68 missed retracts have a forward route. With a confident tip on the mask as
  well, 38 of 41 retracts are missed. Nothing computed from the images or the depth trace
  separates these retracts from the 195 advances (best single feature inside the group:
  heading-to-target cosine, AUROC 0.67, already in the model).
- 23 of the 45 missed advances have a backward route. Inside that group the advances have
  the target more nearly straight ahead (median cosine 0.75 against 0.46) and a larger
  detour ratio (1.86 against 1.49), which points at gaps in the vessel mask ahead of the
  wire. Changing the off-vessel cost did not fix it.
- Low tip confidence in f6 doubles the error rate (47% against 24%). A physical check
  (the tip cannot move further than the wire was fed) is not usable to repair tips: some
  step breaks it in 258 of 416 cases, so vessel motion dominates it.
- A heading is found in every case, and the fast and skimage heading filters agree
  (cosine correlation 0.99), so a learned heading is no longer a priority.

Leakage re-check on the committed model (`audit3.py`), all clean:

- Folds: test groups cover each case once; no episode is shared between train, validation
  and test in any fold.
- Images: no roadmap or frame is shared between episodes, by path or by file content
  (183 roadmaps, 2466 frames); no test image appears in the same fold's train group.
- Timing: the six frames are in time order and end at the decision; the roadmap frame is
  earlier than the decision frame in every case (median 8.3 s earlier).
- Inputs: the features read the clean images, the target position and the depth trace only.
  Roadmap and target alone score 0.56 on test; tip positions and locator confidence alone
  score 0.51.
- Labels shuffled inside each episode, model scores fixed: AUROC 0.60 on average (97.5th
  percentile 0.64) against the real 0.77, so the model separates decisions within a
  procedure and does not only rank procedures.

Sampling structure of the dataset: case metadata that is not a task input (position in the
episode, time since the previous sampled decision of the same recording) predicts the label
strongly. The model does not read it, and its AUROC holds inside each stratum (first
decisions 0.74, later decisions after a short gap 0.93, after a long gap 0.72). Any model
that sees timestamps or case order has to be compared against a metadata-only baseline.
Question for Jamal: how were decision points chosen?

## Open questions

- Project brief (Nov 8): data is an expert driving a CorPath GRX robot on a Mentice patient
  simulator, 512 procedures / 11.1 h; the short-horizon task comes from the private
  telesurgery-bench repo. Hosted VLMs on that task: GPT-6 Astra 82% at 3-4 s per decision,
  GPT-5.6 65%, best open-weight 56% (~1 min). Whether our 416-case handoff is the same
  evaluation set as those numbers is still to confirm with Jamal.
- Can error-analysis images go on the poster, or only descriptions? (Ask Jamal.)
- Teammates' pooled 5-fold numbers (Nov 8, results/summary.csv, all A100-SXM4-40GB): ResNet-18
  62.3% / AUROC 0.486 / 6.15 ms; MobileNetV3-S 58.2% / 0.496 / 4.34 ms; RepViT-M0.9 62.3% /
  0.515 / 10.75 ms; DINOv2-S 61.5% / 0.490 / 28.98 ms. All six pairwise logistic ensembles:
  validation AUROC 0.55-0.60, test AUROC 0.49-0.52 (ensemble/results/comparison.csv). Answered.
