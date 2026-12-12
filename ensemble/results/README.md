# Pairwise logistic ensembles

These are the results for all six pairs of the four midpoint classifiers:
ResNet-18, MobileNetV3-Small, RepViT-M0.9 and DINOv2-S. No pair is better than
chance on the pooled test cases (AUROC 0.49 to 0.52), so we did not pick one and
the final model does not use an ensemble. Each pair
uses two clipped P(advance) log-odds as inputs to a class-balanced logistic
regression. Predictions are five-way out-of-fold within each outer fold's
validation set, then pooled across the five outer folds (352 predictions).

`comparison.csv` has the same accuracy and latency fields for all available
pairs and includes separate validation-OOF and pooled-test rows. Each pair
directory contains a full `results.json` and `summary.csv`. These files
deliberately contain no case-level probabilities.

The first run did not read test predictions. A second run evaluated every pair on
the pooled 416-case test set and added those rows to `comparison.csv` and each
`summary.csv`. The test rows were added before any pair was selected, so they
are reported as they are and were not used to choose a pair. The validation OOF
rows are the ones to use when comparing pairs with each other.

`benchmark_latency.py` fills the latency columns by timing both real models plus
the fitted logistic stacker with GPU-resident batch-one inputs, 20 warmups and
100 repetitions per fold (500 measurements per pair). It does not add latency
numbers previously collected on different GPU types.
