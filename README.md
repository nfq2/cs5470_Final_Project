# Fast models for the guidewire advance/retract decision

CS 5470 final project, Team 10: Nicole Qiu, Amelia Zheng, Akhil Kagithapu, Saesha Agarwal.
Advisor: Jamal Hashim.

**The task.** A robot pushes a guidewire through the heart's arteries toward a blockage. At
each decision point we get a roadmap image with the target marked, six recent X-ray frames,
and how far the wire has been pushed in. We have to say whether the expert's next move was
to **advance** or **retract** the wire.

**The result.** Our final model, Route-Heading, gets 72.8% of 416 decisions right in 34 ms
each. Always answering "advance" gets 62.3%. GPT-6 Astra gets 82% but takes 3 to 4 seconds,
about 100 times longer.

[![Our poster](poster.png)](poster.pdf)

Click the poster for the full-size PDF ([`poster.pdf`](poster.pdf)).

## What is in this repo

| Folder | What it is |
|---|---|
| [`dino/geometric/`](dino/geometric/README.md) | **Route-Heading, the final model.** Training, evaluation, latency, error analysis and the inference script. |
| [`resnet/`](resnet/README.md), [`mobilenet_v3_small/`](mobilenet_v3_small/README.md), [`repvit_m0_9/`](repvit_m0_9/README.md), [`dino/baseline/`](dino/baseline/README.md) | The four image classifiers from the midpoint, one per teammate. |
| [`ensemble/`](ensemble/README.md) | Pairs of those classifiers combined. |
| [`common/`](common/BASELINE_PROTOCOL.md) | Shared data loading, folds, metrics and latency timing, so every model is scored the same way. |
| [`results/`](results/README.md) | The numbers behind every table and plot. No images and no per-case data. |
| [`archive/`](archive/README.md) | Experiments that did not make it into the final model, and the dated lab notebook. |

The dataset is private and stays on Perlmutter. See [`DATASET.md`](DATASET.md) and
[`common/DATA_SETUP.md`](common/DATA_SETUP.md).

## How we got here

### 1. Four image classifiers, all at chance

Our proposal was to each fine-tune one pretrained image model, pick the best one at the
midpoint, and then spend the second half tuning it (augmentation, FP16, class weighting,
hyperparameters). Each model saw the roadmap and the six frames and predicted advance or
retract.

None of them learned anything. On the 416 test decisions:

| Model | AUROC | Accuracy | Retracts caught | Latency |
|---|---:|---:|---:|---:|
| Always advance | 0.50 | 62.3% | 0% | |
| MobileNetV3-Small | 0.50 | 58.2% | 25% | 4.3 ms |
| ResNet-18 | 0.49 | 62.3% | 0% | 6.2 ms |
| RepViT-M0.9 | 0.52 | 62.3% | 0% | 10.8 ms |
| DINOv2-S | 0.49 | 61.5% | 1% | 29.0 ms |

An AUROC of 0.50 is a coin flip. The models that "match" always-advance do it by answering
advance every time. Combining pairs of models did not help either: all six pairs scored
0.49 to 0.52 on test ([`ensemble/results/`](ensemble/results/README.md)).

### 2. Why they failed

We did not want to tune a model that had no signal, so we first tried to find out what was
wrong.

- **It was not the head or the training.** Heavier regularization, 42 different linear
  probes on the DINOv2 features, a per-patch model, 2x2 image tiles and fine-tuning the last
  four blocks all stayed between 0.47 and 0.56. The best one on validation dropped back to
  0.51 on test.
- **The images do contain the answer.** One of us (not a cardiologist) looked at 22 cases
  and got 17 right, including every retract he called.
- **The backbone can see the wire.** A linear probe on frozen DINOv2 patch features tells
  wire patches from other vessel patches with AUROC 0.95.
- **Recent motion does not help.** The wire was being pushed in just before almost every
  decision, whether the next move was advance or retract.
- **Retract happens early.** When we clicked the wire tip by hand in 30 cases, the wire in
  retract cases was usually still making progress. The expert pulls back when the tip is
  about to go down the wrong branch, before it has gone the wrong way.

So the label depends on a relation between three small things: where the tip is, which way
the wire points, and where the route to the target goes. A classifier that squeezes each
image into one vector loses exactly that, and 416 examples are too few to learn it from
pixels.

### 3. The change of plan

Tuning could not fix a model with no signal, so we dropped the plan of four tuning
experiments on one classifier. We built the relation directly: find the tip, find the
vessels, find the route, and compare the wire's direction with the route.

### 4. Building Route-Heading, one piece at a time

**Finding the tip.** We first tried two tip finders that needed no labels (thin-line
filters plus motion between frames). Checked against our 30 hand clicks, both were off by
hundreds of pixels. So we labeled tips: 60 clicks of our own plus 56 from our advisor, 116
in total. The tip finder is a frozen DINOv2 ViT-S with a small heatmap layer on top, the
approach of FM-OSD (Miao et al., 2024). Our first version used only the last layer's
features and could not even fit its training tips. Using features from layers 6, 9 and 12
together, and a second pass on full-resolution crops, brought the error down to 5 px
(median) on 35 cases from recordings it never saw.

**Finding the vessels.** We assumed there had to be a standard way to pick out vessels in
an angiogram without training anything, and there is: the Frangi vesselness filter (Frangi
et al., 1998). We run it on the roadmap and threshold it. No labels needed.

**Finding the route.** The vessel mask comes out in broken pieces, so a clean graph of the
arteries was not reliable. We use a minimum-cost path instead (the idea in DeepCenterline,
Guo et al., 2019): stepping on a vessel pixel costs 1 and stepping off costs 30, so the
cheapest path from the tip to the target follows the vessels and jumps small gaps. An
earlier version needed to know where the artery tree starts. A model to find that point
kept failing on some anatomies, so we removed the need for it: one search outward from the
target gives the route from anywhere.

**The wire's direction.** The same Frangi filter at a smaller scale picks out the wire just
behind the tip, which gives the direction the wire points.

**The decision.** The main input is the cosine between the wire's direction and the first
60 px of the route. Near +1 the target is ahead. Near -1 the wire has passed the turn and
has to come back. In between, the wire is aimed at the wrong branch, which is when
operators pull back to re-aim. That one number alone gets 70.0%. Adding distances to the
target and how things changed since the first frame (11 inputs in total, logistic
regression) gets 72.8%.

### 5. How we checked it

| Inputs | Test AUROC | Accuracy |
|---|---:|---:|
| Target position and depth change, no image | 0.550 | 61.3% |
| Tip-to-target distance | 0.627 | 64.2% |
| Wire-vs-route cosine alone | 0.716 | 70.0% |
| All inputs, last frame only | 0.760 | 69.7% |
| **All inputs, first and last frame** | **0.769** | **72.8%** |
| All inputs, all six frames | 0.772 | 72.8% |

- **Each part earns its place.** The table above adds one piece at a time. Six frames cost
  83 ms and add nothing over two, so the final model uses two.
- **Every fold beats always-advance**, by 5.3 to 16.1 points overall (95% interval).
- **Shuffled labels give chance.** Rerunning the whole pipeline 200 times with shuffled
  labels gives AUROC 0.48 on average.
- **No overlap between folds.** No procedure and no image is shared between training and
  test in any fold, and every input frame comes before the decision.
- **The inference script matches.** `predict.py check` runs 52 cases from the raw image
  files and makes the same decision as the cached pipeline in all 52.

### 6. Making it fast

We kept a speed-up only if validation AUROC stayed within 0.01.

| Change | Before | After | Kept? |
|---|---:|---:|---|
| Frangi vessel filter moved from CPU (skimage) to our GPU port | 2.7 s | 87 ms | Yes. Masks match (IoU 0.9997). |
| Wire-direction filter rewritten with Gaussian derivatives | 11.3 ms | 2.6 ms | Yes |
| Vessel mask at 1/3 resolution | 87 ms | 64 ms | No. Validation AUROC fell from 0.780 to 0.766. |
| Tip finder in FP16 instead of FP32 | 31.2 ms | 23.5 ms | Works, but not the reported setup (see below). |
| DINOv3 ViT-S/16 instead of DINOv2 as the tip finder's backbone | | | No. Tip error rose from 5.0 to 7.5 px or more and accuracy fell. |

The vessel filter mattered most. The roadmap changes during a procedure (183 roadmaps for
416 decisions), so on the CPU a decision after a new roadmap took 2.8 s, nearly as slow as
Astra. With the GPU port it takes 167 ms, and 34 ms when the roadmap has not changed.

**FP32 vs. FP16.** The tip finder is 31 of the 34 ms, so it was the obvious thing to run in
half precision. FP16 made it 1.3 times faster and moved the tips by 0.045 px (median).
Accuracy changed by one decision out of 416. We still report FP32 numbers so that the
comparison with the four midpoint classifiers, all timed in FP32, stays fair.

### 7. Where it still fails

Of the 113 errors, 68 are missed retracts. In 53 of those the wire already pointed along
the route, so nothing in our 11 inputs said to pull back. Whatever the expert saw there, we
do not measure it. Errors are also about twice as common (47% against 24%) when the tip
finder is unsure of the tip. `python errors.py` in [`dino/geometric/`](dino/geometric/README.md)
prints this table.

### Limits

- **No untouched test set.** We chose the inputs while looking at these 416 cases, scored
  with 5-fold cross-validation across procedures. Validation and test agree, but only new
  cases would confirm the number.
- **Nine points below Astra**, and we could not confirm that Astra was scored on these same
  416 cases.
- **One simulator, one expert.** The labels are inferred from the recording, not checked by
  a person.

## Running it

Everything runs on Perlmutter, because the data cannot leave it. The full steps, with
timings, are in [`dino/geometric/README.md`](dino/geometric/README.md). In short:

```bash
cd dino/geometric
python locator.py train     # ~1 min: trains the tip finder's heatmap layers
python locator.py locate    # ~2 min: finds the tip in every frame
python roadmap.py           # ~20 s: vessel mask for each roadmap
python route.py             # seconds: the 11 inputs for each decision
python evaluate.py --checks --output summary.json
python latency.py
python errors.py
python predict.py fit && python predict.py case <case_id>    # one decision from raw images
```

**Model weights.** The trained tip finder (about 2.4 MB) and the logistic-regression
classifier are not in this repo, because they were trained on the private data. The
commands above rebuild both in about a minute on one A100.

The four midpoint classifiers each have their own README with training and evaluation
commands. They all follow [`common/BASELINE_PROTOCOL.md`](common/BASELINE_PROTOCOL.md).

## Who built what

| Person | Work |
|---|---|
| Saesha Agarwal | ResNet-18 baseline, pairwise ensembles, shared protocol |
| Amelia Zheng | MobileNetV3-Small baseline |
| Nicole Qiu | RepViT-M0.9 baseline, shared data loading and audits, DINOv3 and tip-localization experiments (in `archive/`) |
| Akhil Kagithapu | DINOv2 baseline and diagnostics, Route-Heading pipeline |

## What it builds on

- Oquab et al. (2024). DINOv2: Learning robust visual features without supervision. TMLR.
- Miao et al. (2024). FM-OSD: Foundation model-enabled one-shot detection of anatomical landmarks. MICCAI.
- Sun et al. (2018). Integral human pose regression. ECCV. (Reading a position off a heatmap.)
- Frangi et al. (1998). Multiscale vessel enhancement filtering. MICCAI.
- Guo et al. (2019). DeepCenterline. arXiv:1903.10481. (Minimum-cost paths over a vessel map.)
- He et al. (2016), Howard et al. (2019), Wang et al. (2024): ResNet, MobileNetV3, RepViT.
