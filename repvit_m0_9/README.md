# RepViT-M0.9 baseline

One of the four midpoint classifiers, kept as a baseline row in the final results table.
The final model is in [`dino/geometric/`](../dino/geometric/README.md).

A frozen pretrained RepViT-M0.9 encodes each of the seven images, and a small trained head
makes the advance/retract call from those features plus the depth history. It follows the
shared protocol in [`common/BASELINE_PROTOCOL.md`](../common/BASELINE_PROTOCOL.md), so it
is trained and scored the same way as the other three.

| AUROC | Accuracy | Advances right | Retracts right | Latency |
|---:|---:|---:|---:|---:|
| 0.52 | 62.3% | 100% | 0% | 10.8 ms |

To rerun all five folds on Perlmutter, from the repository root, with the dataset folder
from [`common/DATA_SETUP.md`](../common/DATA_SETUP.md):

```bash
python -m common.run_five_folds --model-dir repvit_m0_9 --data-root <dataset folder> --output-root <output folder>
```

The stored results are in [`results/repvit_baseline/`](../results/repvit_baseline/).

The folder also has the diagnostics we ran on this model (`audit.py`, `diagnose.py`,
`overfit.py`, `history_baseline.py`) and their tests: `python -m unittest discover -s tests`.
