"""Score the geometric pipeline on the team's five folds: logistic regression on the route
features, fitted on each fold's train group; pooled validation and pooled test.

python evaluate.py                                   # table for features_gpu_fast.npz
python evaluate.py --features cached_fast
python evaluate.py --output summary.json --checks    # also permutation null and stability checks

Metrics come from common.metrics.report at threshold 0.5. Three frame budgets are scored: the
features that need the tip in frame 6 only, in frames 6 and 1, or in all six frames. Prints
and writes aggregate numbers only.
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))
from common.data import fold_ids, load_split  # noqa: E402
from common.metrics import auroc, report  # noqa: E402

from paths import WORK  # noqa: E402
L2 = 0.1
ONE_FRAME = ["d6", "c30", "c60", "c100", "s60", "cgoal", "geod", "detour"]
TWO_FRAMES = ONE_FRAME + ["geod_prog", "eu", "push"]
SIX_FRAMES = TWO_FRAMES + ["m60", "n_prev_on_path", "backtrack"]
MODELS = {"always advance": None,
          "no image: target position + depth change": ["goal_x", "goal_y", "goal_r", "push"],
          "tip-to-target distance": ["d6"],
          "forward/backward cosine alone": ["c60"],
          "1 frame (f6 + target)": ONE_FRAME,
          "2 frames (f6 + f1)": TWO_FRAMES,
          "6 frames": SIX_FRAMES}


def fit_logistic(x, y, l2=L2, steps=1000, rate=0.1):
    """Standardised, L2-regularised logistic regression by gradient descent; returns a scorer."""
    mean, std = x.mean(0), x.std(0) + 1e-9
    a = np.c_[(x - mean) / std, np.ones(len(x))]
    w = np.zeros(a.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-a @ w))
        w -= rate * (a.T @ (p - y) / len(y) + l2 * w)
    return lambda z: 1 / (1 + np.exp(-(np.c_[(z - mean) / std, np.ones(len(z))] @ w)))


def impute(x, train):
    """Missing features (no heading found) take the train-group median."""
    x = x.copy()
    median = np.nanmedian(x[train], 0)
    median = np.where(np.isfinite(median), median, 0.0)
    missing = ~np.isfinite(x)
    x[missing] = np.take(median, np.nonzero(missing)[1])
    return x


def pooled(x, labels, splits, group):
    """Out-of-fold P(advance): fit on each fold's train group, predict its `group`."""
    probs, truth, index = [], [], []
    for split in splits:
        train, held = np.array(split["train"]), np.array(split[group])
        if x is None:
            p = np.ones(len(held))                                  # always advance
        else:
            filled = impute(x, train)
            p = fit_logistic(filled[train], labels[train])(filled[held])
        probs.append(p)
        truth.append(labels[held])
        index.append(held)
    return np.concatenate(probs), np.concatenate(truth), np.concatenate(index)


def bootstrap(values_fn, n, repeats=2000, seed=0):
    rng = np.random.default_rng(seed)
    draws = [values_fn(rng.integers(0, n, n)) for _ in range(repeats)]
    return [float(v) for v in np.percentile([d for d in draws if d is not None], [2.5, 97.5])]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", default="gpu_fast", help="feature file suffix written by route.py: <mask>_<heading>")
    parser.add_argument("--output", help="write the aggregate summary here (must not exist)")
    parser.add_argument("--checks", action="store_true", help="per-fold, permutation and episode checks on the 2-frame model")
    args = parser.parse_args()
    if args.output and Path(args.output).exists():
        parser.error("output already exists; choose a new filename")

    cases, _ = load_split(fold_ids()[0])
    splits = [load_split(fold)[1] for fold in fold_ids()]
    labels = np.array([c["label"] for c in cases])
    table = dict(np.load(WORK / f"features_{args.features}.npz"))
    goal = np.array([c["goal_xy"] for c in cases], float)
    table.update(goal_x=goal[:, 0], goal_y=goal[:, 1], goal_r=np.hypot(goal[:, 0] - 1065 / 2, goal[:, 1] - 1050 / 2))

    summary = {"features": args.features, "n": int(len(labels)), "folds": len(splits), "l2": L2, "models": {}}
    print(f"{'model':<42s} {'val AUROC':>9s} {'test AUROC (95%)':>20s} {'acc':>6s} {'adv':>5s} {'ret':>5s} {'bal':>5s}")
    scores = {}
    for name, features in MODELS.items():
        x = None if features is None else np.c_[tuple(table[f] for f in features)]
        val_p, val_y, _ = pooled(x, labels, splits, "validation")
        test_p, test_y, order = pooled(x, labels, splits, "test")
        if sorted(order) != list(range(len(labels))):
            raise ValueError("the test groups must cover every case exactly once")
        val, test = report(val_y, val_p), report(test_y, test_p)
        low, high = bootstrap(lambda i: auroc(list(test_y[i]), list(test_p[i])) if 0 < test_y[i].sum() < len(i) else None, len(test_y)) \
            if features else (0.5, 0.5)
        scores[name] = (test_p, test_y, order)
        summary["models"][name] = {"features": features, "validation": val, "test": test, "test_auroc_ci95": [low, high]}
        print(f"{name:<42s} {val['auroc']:9.3f} {test['auroc']:9.3f} ({low:.2f}-{high:.2f}) {test['overall_accuracy']:6.3f} "
              f"{test['advance_accuracy']:5.2f} {test['retract_accuracy']:5.2f} {test['balanced_accuracy']:5.2f}")

    if args.checks:
        name = "2 frames (f6 + f1)"
        p, y, order = scores[name]
        x = np.c_[tuple(table[f] for f in MODELS[name])]
        checks = {"model": name}
        checks["per_fold_test"] = []
        for fold, split in zip(fold_ids(), splits):
            keep = np.isin(order, split["test"])
            r = report(y[keep], p[keep])
            checks["per_fold_test"].append({"fold": fold, "n": r["n"], "auroc": r["auroc"], "accuracy": r["overall_accuracy"],
                                            "always_advance": r["always_advance_accuracy"]})
        gain = lambda i: float(np.mean((p[i] >= 0.5) == y[i]) - np.mean(y[i] == 1))      # noqa: E731
        checks["accuracy_minus_always_advance_ci95"] = bootstrap(gain, len(y), seed=1)
        # The same interval resampling whole procedures, since decisions from one procedure are not independent.
        episode_of = np.array([cases[j]["episode"] for j in order])
        groups = [np.flatnonzero(episode_of == e) for e in sorted(set(episode_of))]
        erng = np.random.default_rng(1)
        draws = [gain(np.concatenate([groups[g] for g in erng.integers(0, len(groups), len(groups))])) for _ in range(2000)]
        checks["accuracy_minus_always_advance_ci95_by_episode"] = [float(v) for v in np.percentile(draws, [2.5, 97.5])]
        rng = np.random.default_rng(1)
        null = []
        for _ in range(200):
            shuffled = rng.permutation(labels)
            sp, sy, _ = pooled(x, shuffled, splits, "test")
            null.append(auroc(list(sy), list(sp)))
        checks["label_permutation_null_auroc"] = {"mean": float(np.mean(null)), "max": float(np.max(null)), "repeats": 200}
        # Same-episode pairs: an advance and a retract from one procedure share the target and anatomy.
        score = np.empty(len(labels))
        score[order] = p
        by_episode = defaultdict(list)
        for i, case in enumerate(cases):
            by_episode[case["episode"]].append(i)
        right = total = 0
        for members in by_episode.values():
            members = np.array(members)
            for a in members[labels[members] == 1]:
                for r in members[labels[members] == 0]:
                    total += 1
                    right += score[a] > score[r]
        checks["same_episode_pairs"] = {"pairs": int(total), "ranked_right": float(right / total)}
        summary["checks"] = checks
        print(f"checks on '{name}':")
        for row in checks["per_fold_test"]:
            print(f"   fold {row['fold']}: n={row['n']:3d} AUROC {row['auroc']:.3f} accuracy {row['accuracy']:.3f} always-advance {row['always_advance']:.3f}")
        elow, ehigh = checks["accuracy_minus_always_advance_ci95_by_episode"]
        print(f"   accuracy minus always-advance, resampling {len(groups)} procedures: {elow:+.3f} to {ehigh:+.3f}")
        low, high = checks["accuracy_minus_always_advance_ci95"]
        print(f"   accuracy minus always-advance: {low:+.3f} to {high:+.3f}; label-permutation null AUROC mean "
              f"{checks['label_permutation_null_auroc']['mean']:.3f}, max {checks['label_permutation_null_auroc']['max']:.3f}; "
              f"same-episode pairs ranked right {checks['same_episode_pairs']['ranked_right']:.3f} of {total}")

    for extra in ("locator_validation.json", "latency.json"):
        if (WORK / extra).exists():
            summary[extra.split(".")[0]] = json.load(open(WORK / extra))
    if args.output:
        json.dump(summary, open(args.output, "w"), indent=1)
        print("wrote", args.output)
