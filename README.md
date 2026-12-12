# Fast models for the guidewire advance/retract decision

CS 5470 final project, Team 10: Nicole Qiu, Amelia Zheng, Akhil Kagithapu and Saesha Agarwal.
Our advisor was Jamal Hashim.

A robot pushes a guidewire through the heart's arteries toward a blockage. At each decision
point we get a roadmap image with the target marked, six recent X-ray frames, and how far
the wire has been pushed in. The job is to say whether the expert's next move was to advance
the wire or pull it back.

Our final model is called Route-Heading. Its code is in `dino/geometric/`, and in the result
files it is the row named "2 frames". It gets 72.8% of 416 decisions right, where always
answering "advance" gets 62.3%. A decision takes 34 ms once the roadmap has been processed,
93 ms on average over our data, and 167 ms when the roadmap is new. GPT-6 Astra gets 82%
but needs 3 to 4 seconds, so we are roughly 20 to 100 times faster.

![Our poster](poster.png)

## How Route-Heading works

The idea is simple. If the way to the target lies ahead of the wire, keep pushing. If it
lies behind the wire, or off to the side, pull back. So we need to know four things: where
the tip of the wire is, which way the wire points, where the vessels are, and what route
leads from the tip to the target.

1. To find the tip, we run the first and last X-ray frame through a frozen DINOv2 ViT-S and
   two small layers that we trained on 116 hand-marked tips. The layers output a heatmap
   over the image, and the center of its hot spot is the tip. Two more passes on a
   zoomed-in crop sharpen the position.
2. To find the vessels, we run a Frangi filter on the roadmap. It is a classical filter
   that lights up tube-shaped structures, and it needs no training.
3. To find the route, we run Dijkstra's algorithm outward from the target over a grid of
   3 by 3 pixel cells. A step onto a vessel costs 1 and a step off the vessels costs 30, so
   the cheapest path from the tip to the target stays inside the vessels and only jumps small
   gaps in the mask.
4. To get the wire's direction, we run the same Frangi filter at a smaller scale on a crop
   around the tip, which picks out the last stretch of wire behind it.
5. To decide, we take the cosine of the angle between the wire's direction and the first
   60 px of the route. Near +1 the target is straight ahead. Near -1 the wire has gone past
   the turn and has to come back. Around 0 the wire is aimed at the wrong branch, which is
   when operators pull back to re-aim. A logistic regression makes the call from that
   cosine and ten other numbers: the same cosine over 30 and 100 px, how far the route
   points sideways from the wire, the wire's angle to the target, three distances to the
   target, and three measures of what changed since the first frame.

The 11 inputs, with their names in the code:

| Group | Input | What it measures |
|---|---|---|
| Aim | `c60` | Cosine between the wire's direction and the first 60 px of the route |
| Aim | `c30`, `c100` | The same cosine over the first 30 px and the first 100 px |
| Aim | `s60` | How far sideways the route points from the wire, from 0 to 1 (it does not say left or right) |
| Aim | `cgoal` | Cosine between the wire's direction and the straight line to the target |
| Distance | `d6` | Straight-line distance from the tip to the target |
| Distance | `geod` | Distance from the tip to the target along the route |
| Distance | `detour` | The route distance divided by the straight-line distance |
| Change | `geod_prog` | How much closer along the route the tip got since the first frame |
| Change | `eu` | How far the tip moved since the first frame |
| Change | `push` | How far the wire was pushed in since the first frame |

Steps 2 and 3 only run when the roadmap changes. The target's position is given with each
case. Everything else is computed from the images at test time, with no human input. The
only human labels in the pipeline are the hand-marked tips the tip finder was trained on.

## Results

All numbers are on the 416 decisions, with 5-fold cross-validation across procedures, on
one A100 in FP32.

| Model | AUROC | Accuracy | Advances right | Retracts right | Latency |
|---|---:|---:|---:|---:|---:|
| Always advance | 0.50 | 62.3% | 100% | 0% | |
| MobileNetV3-Small | 0.50 | 58.2% | 78% | 25% | 4.3 ms |
| ResNet-18 | 0.49 | 62.3% | 100% | 0% | 6.2 ms |
| RepViT-M0.9 | 0.52 | 62.3% | 100% | 0% | 10.8 ms |
| DINOv2-S classifier | 0.49 | 61.5% | 98% | 1% | 29.0 ms |
| **Route-Heading (ours)** | **0.77** | **72.8%** | **83%** | **57%** | **34.4 ms** |
| Route-Heading in FP16 | 0.77 | 73.1% | 83% | 57% | 26.7 ms |
| Route-Heading, last frame only | 0.76 | 69.7% | 80% | 54% | 22.6 ms |
| Route-Heading, all six frames | 0.77 | 72.8% | 82% | 58% | 83.3 ms |
| Best open-source VLM (from the project brief) | | 56% | | | about 1 min |
| GPT-5.6 (from the project brief) | | 65% | | | |
| GPT-6 Astra (from the project brief) | | 82% | | | 3 to 4 s |

![Accuracy against latency for the classifiers, Route-Heading and GPT-6 Astra](results/dino/geometric/accuracy_vs_latency.png)

The 34 ms is for a decision on a roadmap we have already seen. The first decision on a new
roadmap takes 167 ms, because the vessel mask and the route search have to run first. The
roadmap changes 183 times in our 416 decisions, so averaged over the data a decision costs
93 ms.

All the latencies in the table are measured the same way, on the GPU with the images
already loaded. Ours is the sum of the stages, each timed separately. Reading and decoding
the image files is not included, because in a real procedure the frames come straight from
the X-ray system and not from PNG files. As a cross-check we also ran all 416 decisions from
start to finish in dataset order. There a decision took 49 ms on a processed roadmap and
211 ms on a new one, with the stages in the same order of cost. That is more than the sum of
the separately timed stages, mostly because the tip finder is slower inside the full loop
than when timed alone (43 ms against 33 ms on the same GPU).

The three VLM rows are quoted from the project brief. We could not confirm that they were
scored on these same 416 cases.

## How we ended up with this approach

We did not plan to build this. Our proposal was for each of us to fine-tune one pretrained
image model, pick the best at the midpoint, and spend the second half tuning it with
augmentation, FP16, class weighting and a hyperparameter search.

By the midpoint we had four trained classifiers (the middle rows of the table above), each
a frozen pretrained backbone with a small trained head, and
none of them had learned anything. An AUROC of 0.50 is a coin flip, and the ones that tie
always-advance do it by answering "advance" every time. Combining them in pairs did not
help either: all six pairs scored between 0.49 and 0.52.

Before tuning anything we wanted to know why. We tried heavier regularization, 42 linear
probes on the DINOv2 features, a model that looks at each image patch separately, and
fine-tuning the last four blocks. They all stayed near chance. Then we checked whether the
answer was in the images at all. One of us looked at 22 cases by eye and got 17 right, so
it was. We also checked whether the backbone could even see the wire, and it could: a
linear probe on frozen DINOv2 patches separates wire from other vessel with AUROC 0.95.

What settled it was clicking the wire tip by hand in 30 cases. In the retract cases the
wire was usually still making progress toward the target. The expert pulls back when the
tip is about to enter the wrong branch, before it has actually gone the wrong way. So the
label depends on how three small things relate: the tip, the wire's direction and the route.
A classifier that turns each image into one vector throws that away, and 416 examples are
too few to learn it from pixels. Tuning would not fix that, so we changed plans and built
the relation by hand.

Each piece took a couple of tries. For the tip we first tried two finders that needed no
labels, using thin-line filters and motion between frames. Against our clicks they were off
by hundreds of pixels, so we labeled tips instead (60 of our own clicks plus 56 from Jamal)
and trained a heatmap layer on frozen DINOv2, following FM-OSD. The first version used only
the last layer's features and could not fit even its own training tips. Using layers 6, 9
and 12 together and adding the zoomed-in pass got the median error down to 5 px on 35 cases
from recordings it had never seen.

For the vessels we figured there had to be a standard way to pull them out of an angiogram
without training a model, and Frangi's filter from 1998 is exactly that.

For the route, the Frangi mask comes out in broken pieces, so we could not build a clean
graph of the arteries. Dijkstra over a cost grid handles the gaps. An earlier version also
needed to know where the artery tree starts, and the model we trained to find that point
kept failing on some anatomies. Searching outward from the target removed the need for it.

## How we checked it

We scored the model with different sets of inputs to see what each one buys. The first
row uses the target's position in the image, which the final model does not use.

| Inputs | AUROC | Accuracy |
|---|---:|---:|
| Target position and depth change, no image | 0.550 | 61.3% |
| Tip-to-target distance | 0.627 | 64.2% |
| Wire-vs-route cosine alone | 0.716 | 70.0% |
| The 8 inputs from the last frame | 0.760 | 69.7% |
| All 11 inputs, first and last frame (the final model) | 0.769 | 72.8% |
| 14 inputs, all six frames | 0.772 | 72.8% |

The cosine does most of the work, and six frames add nothing over two, so the final model
uses two.

The model beats always-advance in each of the five folds. Over all 416 decisions the gain
is 10.6 points, with a 95% interval of 4.7 to 16.8 from resampling whole procedures. When we
shuffle the labels and refit the classifier 200 times on the same inputs, the AUROC averages
0.48 and its maximum is 0.57, so the classifier is not picking up something by accident.
For the classifier, no procedure or image appears in both the training and test side of a
fold, and every input
frame comes before the decision it is used for. We also wrote a separate inference script
that goes from raw image files to a decision, and it agrees with the evaluation pipeline on
all 52 cases we ran it on.

## Speed

The slowest part at first was the vessel filter. The skimage version takes 2.7 s on a CPU,
and since the roadmap changes during a procedure (183 roadmaps for 416 decisions), a
decision after a new roadmap took almost as long as Astra. We ported the filter to the GPU,
which brought it to 87 ms with masks that match the CPU ones (IoU of at least 0.9997 on
every roadmap). Rewriting the wire-direction filter took it from 11.3 ms to 2.6 ms.

After that the tip finder was 31 of the 34 ms, so we ran it in half precision (FP16). That
made it 1.3 times faster, bringing a whole decision from 34.4 ms to 26.7 ms. The tips moved
by 0.045 px and accuracy went from 72.8% to 73.1%, so nothing was lost. Our headline number
is still the FP32 one, because the four classifiers were timed in FP32 and we wanted the
comparison to be like for like.

We then profiled the tip finder to see what was left. The backbone is over 95% of its
time, and it runs three passes per decision. In FP32 a pass gets slower with every frame
added. In FP16 a pass costs about 8 ms whether it holds one frame or six, which means the
GPU is no longer the slow part and the time is going to PyTorch's own overhead. That is why
FP16 does not help on one frame, gives 1.3 times on two, and over 3 times on six. `torch.compile` changed nothing.
Dropping one of the three passes saved a third of the time but moved the tips by 4 px at
the median, so we kept all three. Casting the weights to half precision once, in place of
autocast, brought two frames down from 23 ms to 16 ms with the tips moving 0.07 px at the
median, though on one frame in 80 the tip jumped to a different spot. We found that last, and have not rescored the decisions with it, so it is not in
the table.

We kept a speed-up only if validation AUROC stayed within 0.01. Running the vessel filter
on a roadmap shrunk to a third of its size was faster but dropped AUROC from 0.780 to
0.766, so we threw it out. Swapping the backbone for DINOv3 made the tip finder worse
(7.5 px error or more, against 5.0), so we stayed with DINOv2. Using all six frames instead
of two cost 49 ms more in FP32 and added nothing, so we stayed with two.

The outputs behind this section and the next one are stored in
[`results/dino/geometric/`](results/dino/geometric/): the FP16 timing and scores, the
tip-finder profile, the DINOv3 scores, the mask agreement, the end-to-end check and the error breakdown.

## What it still gets wrong

Of the 113 errors, 68 are retracts we missed. In 53 of those the wire already pointed along
the route, so none of our inputs said to pull back. Whatever the expert saw in those cases,
we do not measure it. Errors are also about twice as common when the tip finder is unsure
where the tip is (47% against 24%).

A few caveats on the headline number. We chose the inputs while looking at these same 416
cases, so there is no untouched test set, and only new cases would confirm it. Of the 116
tips the tip finder trained on, 60 are frames from these cases; they are tip positions and
never decision labels. We are nine points below Astra, and we could not confirm that Astra
was scored on these same cases. The data is one expert on one simulator, and the labels are
inferred from the recording. The dataset also has a shortcut: where a decision falls within
its procedure predicts the label with an AUROC of 0.71 without any image. Our inputs do not
include it, but a model that uses the order of decisions should be compared against 0.71.

## Running the code

The dataset is private and has to stay on Perlmutter, so the code runs there. Setup is in
[`common/DATA_SETUP.md`](common/DATA_SETUP.md), and the steps below are described in more
detail in [`dino/geometric/README.md`](dino/geometric/README.md). The packages and versions
are in [`dino/geometric/requirements.txt`](dino/geometric/requirements.txt); the Perlmutter
module below provides all of them.

```bash
module load pytorch/2.8.0 && export HF_HOME=$PSCRATCH/huggingface OMP_NUM_THREADS=1
cd dino/geometric
python locator.py train     # ~1 min: trains the tip finder's heatmap layers
python locator.py locate    # ~2 min: finds the tip in every frame
python roadmap.py           # ~20 s: vessel mask for each roadmap
python route.py             # seconds: the 11 inputs for each decision
python evaluate.py --checks # the results and ablation tables, and the checks
python latency.py           # timing, stage by stage
python errors.py            # the error breakdown
python predict.py check     # the inference script against the evaluation pipeline, on 52 cases
python profile_stages.py    # where the time goes from image files, stage by stage
python -m unittest discover -s tests    # checks of the route and decision code on drawn scenes, no data needed
python predict.py fit && python predict.py case <case_id>    # one decision from raw images
```

The trained weights come from the private data, so they are in our course submission, in
the `weights/` folder next to this README, and not on GitHub. The scripts look for them in
the work folder on Perlmutter. To use them, copy them there from `dino/geometric` and skip
`locator.py train` and `predict.py fit`:

```bash
mkdir -p $PSCRATCH/finalproject/dino/geometric && cp ../../weights/heads.pt ../../weights/classifier.json $PSCRATCH/finalproject/dino/geometric/
```

Without them, `locator.py train` rebuilds the tip finder in about a minute.

## What's in each folder

| Folder | Contents |
|---|---|
| [`dino/geometric/`](dino/geometric/README.md) | Route-Heading: training, evaluation, latency, error analysis, inference script |
| [`resnet/`](resnet/README.md), [`mobilenet_v3_small/`](mobilenet_v3_small/README.md), [`repvit_m0_9/`](repvit_m0_9/README.md), [`dino/baseline/`](dino/baseline/README.md) | The four midpoint classifiers |
| [`ensemble/`](ensemble/README.md) | Pairs of those classifiers combined |
| [`common/`](common/BASELINE_PROTOCOL.md) | Shared data loading, folds, metrics and timing, so every model is scored the same way |
| [`results/`](results/README.md) | The numbers behind the tables and plots |
| [`archive/`](archive/README.md) | Experiments that did not make it into the final model, and our dated lab notebook |

## Who did what

We worked on the project very collaboratively and were usually sitting together, discussing
ideas, testing things, and making decisions as a team. Each person had one area they
focused on more. Akhil focused mostly on using DINOv2 to locate the wire tip. Amelia focused
more on using the Frangi filter to map the vessels. Nicole worked more on combining the
features and using logistic regression for the final prediction. Saesha focused more on the
inference side, including FP32 vs. FP16 and deciding what should run on the GPU versus the
CPU. A lot of the code was written in pairs or as a group, so all of us ended up
contributing to all parts.

## References

- Oquab et al. (2024). DINOv2: Learning robust visual features without supervision. TMLR.
- Miao et al. (2024). FM-OSD: Foundation model-enabled one-shot detection of anatomical landmarks. MICCAI.
- Sun et al. (2018). Integral human pose regression. ECCV.
- Frangi et al. (1998). Multiscale vessel enhancement filtering. MICCAI.
- Guo et al. (2019). DeepCenterline. arXiv:1903.10481.
- He et al. (2016), Howard et al. (2019), Wang et al. (2024) for ResNet, MobileNetV3 and RepViT.
- Project Waldo (n.d.). Building physical intelligence for endovascular surgery. [projectwaldo.ai](https://projectwaldo.ai)
