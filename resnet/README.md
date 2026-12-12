# ResNet-18 baseline

One of the four midpoint classifiers, kept as a baseline row in the final results table.
The final model is in [`dino/geometric/`](../dino/geometric/README.md).

A frozen pretrained ResNet-18 encodes each of the seven images, and a small trained head
makes the advance/retract call from those features plus the depth history. It follows the
shared protocol in [`common/BASELINE_PROTOCOL.md`](../common/BASELINE_PROTOCOL.md), so it
is trained and scored the same way as the other three.

| AUROC | Accuracy | Advances right | Retracts right | Latency |
|---:|---:|---:|---:|---:|
| 0.49 | 62.3% | 100% | 0% | 6.2 ms |

To rerun all five folds on Perlmutter, from the repository root, with the dataset folder
from [`common/DATA_SETUP.md`](../common/DATA_SETUP.md):

```bash
python -m common.run_five_folds --model-dir resnet --data-root <dataset folder> --output-root <output folder>
```

The stored results are in [`results/resnet_baseline/`](../results/resnet_baseline/).
