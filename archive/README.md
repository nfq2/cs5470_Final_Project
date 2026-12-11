# Archive

Work that led to the final model but is not part of it. Nothing here is needed to
reproduce the reported numbers. It is kept so the path we took can be checked.

| Folder | What it is |
|---|---|
| [`dino_experiments/`](dino_experiments/README.md) | Akhil's DINOv2 experiments before Route-Heading: attention-pool heads, probes, per-patch models, tiles, fine-tuning, and the first label-free tip finders. [`PLAN.md`](dino_experiments/PLAN.md) is the dated lab notebook with every result and decision. |
| [`dinov3/`](dinov3/README.md) | Nicole's DINOv3 baseline and metadata-only model. |
| [`tip_localization/`](tip_localization/README.md) | Nicole's separate tip detector. |
| `scripts/` | Audit that checks folds for overlap. |

These folders were moved here from the top level of the repo. Commands in their READMEs
that start from the repo root (for example `python3 -m unittest discover dinov3/tests`)
now have to be run from inside `archive/`. The scripts still find `common/` at the repo
root.

Result files for the archived DINOv2 experiments are still in
[`../results/dino/experiments/`](../results/dino/experiments/).
