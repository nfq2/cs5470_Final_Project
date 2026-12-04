"""Inference script: one decision point in, ADVANCE or RETRACT out.

python predict.py fit                 # CPU, once: final classifier on all 416 cases -> WORK/classifier.json
python predict.py case <case_id>      # GPU: one decision from the dataset, end to end from its image files
python predict.py images --roadmap goal_raw.png --f1 f1.png --f6 f6.png --goal X Y --depth-f1 MM
python predict.py check               # GPU: 52 dataset cases end to end, compared with the cached features

evaluate.py reports accuracy: it fits one classifier per fold on that fold's train group and
scores cached features, so it never needs a single final model. This script is the deployed
form: one classifier fitted on every case, and every step run from the raw images.

Inputs of a decision: the unannotated roadmap, the first and last history frames (f1, f6),
the target pixel, and the insertion depth at f1 relative to f6 in mm (negative when the
wire was pushed in since f1; `depth_relative_mm[0]` in the dataset).

Needs WORK/heads.pt from `locator.py train`. The classifier fitted on all cases has no
held-out score of its own; quote evaluate.py's cross-validated numbers. Prints aggregate
numbers only, except `case` and `images`, which print the one decision asked for.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))
from common.data import data_root, load_cases  # noqa: E402
from evaluate import L2, TWO_FRAMES, fit_logistic  # noqa: E402
from route import WORK, decision_features, search_from  # noqa: E402

CLASSIFIER = WORK / "classifier.json"


def fit_final(features="gpu_fast"):
    """Standardised L2 logistic regression on all cases; the same recipe as evaluate.fit_logistic."""
    table = np.load(WORK / f"features_{features}.npz")
    labels = np.array([c["label"] for c in load_cases()])
    x = np.c_[tuple(table[f] for f in TWO_FRAMES)]
    median = np.nanmedian(x, 0)
    x = np.where(np.isfinite(x), x, median)
    mean, std = x.mean(0), x.std(0) + 1e-9
    a = np.c_[(x - mean) / std, np.ones(len(x))]
    w = np.zeros(a.shape[1])
    for _ in range(1000):
        p = 1 / (1 + np.exp(-a @ w))
        w -= 0.1 * (a.T @ (p - labels) / len(labels) + L2 * w)
    model = {"features": TWO_FRAMES, "median": median.tolist(), "mean": mean.tolist(), "std": std.tolist(),
             "weights": w[:-1].tolist(), "bias": float(w[-1]), "l2": L2, "cases": int(len(labels)), "source": features}
    if not np.allclose(score(model, x), fit_logistic(x, labels)(x), atol=1e-9):
        raise RuntimeError("final classifier disagrees with evaluate.fit_logistic")
    json.dump(model, open(CLASSIFIER, "w"), indent=1)
    p = score(model, x)
    print(f"fitted on {len(labels)} cases, {len(TWO_FRAMES)} features -> {CLASSIFIER.name}; "
          f"in-sample accuracy {np.mean((p >= 0.5) == labels):.3f} (not a held-out number)")
    print("standardised weights: " + "  ".join(f"{n} {v:+.2f}" for n, v in sorted(zip(TWO_FRAMES, w), key=lambda t: -abs(t[1]))))


def score(model, x):
    """P(advance) for feature rows x; missing values take the stored medians."""
    x = np.atleast_2d(np.asarray(x, float))
    x = np.where(np.isfinite(x), x, model["median"])
    z = (x - model["mean"]) / model["std"] @ np.array(model["weights"]) + model["bias"]
    return 1 / (1 + np.exp(-z))


class Predictor:
    """Loads the locator and the classifier once; caches the path search per (roadmap, target)."""

    def __init__(self):
        import locator
        import roadmap
        self.locator, self.roadmap = locator, roadmap
        self.coarse, self.fine = locator.load_heads()
        self.model = json.load(open(CLASSIFIER))
        self.searches = {}

    def features(self, roadmap_path, f1_path, f6_path, goal_xy, depth_f1_mm):
        goal = np.array(goal_xy, float)
        f1, f6 = self.locator.load(f1_path), self.locator.load(f6_path)
        tip1, tip6 = (np.array(t[:2]) for t in self.locator.locate([f1, f6], self.coarse, self.fine))
        key = (str(roadmap_path), tuple(goal))
        if key not in self.searches:                           # once per roadmap and target
            from route import load_gray
            self.searches[key] = search_from(self.roadmap.roadmap_mask_gpu(load_gray(roadmap_path)), goal)
        tips = np.array([tip1] * 5 + [tip6])                   # frames 2-5 are not used by the 2-frame features
        depth = [float(depth_f1_mm), 0, 0, 0, 0, 0]
        return decision_features(self.searches[key], f6.cpu().numpy(), tips, goal, depth)

    def predict(self, roadmap_path, f1_path, f6_path, goal_xy, depth_f1_mm):
        """(action, P(advance), features) for one decision."""
        f = self.features(roadmap_path, f1_path, f6_path, goal_xy, depth_f1_mm)
        p = float(score(self.model, [f[k] for k in self.model["features"]])[0])
        return ("ADVANCE" if p >= 0.5 else "RETRACT"), p, f

    def predict_case(self, case, root):
        paths = case["clean_paths"]
        return self.predict(root / paths[0], root / paths[1], root / paths[6], case["goal_xy"], case["depth_relative_mm"][0])


def check(count=52):
    """End-to-end predictions against the cached features the reported numbers come from."""
    import torch
    cases, root = load_cases(), data_root()
    table = np.load(WORK / "features_gpu_fast.npz")
    predictor = Predictor()
    picked = list(range(0, len(cases), max(len(cases) // count, 1)))[:count]
    gaps, agree, right, times = {k: [] for k in TWO_FRAMES}, [], [], []
    for i in picked:
        torch.cuda.synchronize()
        start = time.perf_counter()
        action, p, f = predictor.predict_case(cases[i], root)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
        cached = float(score(predictor.model, [table[k][i] for k in TWO_FRAMES])[0])
        agree.append((p >= 0.5) == (cached >= 0.5))
        right.append((p >= 0.5) == (cases[i]["label"] == 1))
        for k in TWO_FRAMES:
            if np.isfinite(f[k]) and np.isfinite(table[k][i]):
                gaps[k].append(abs(f[k] - table[k][i]))
    worst = max(gaps, key=lambda k: max(gaps[k], default=0))
    print(f"{len(picked)} cases end to end: same decision as the cached features in {np.mean(agree):.3f}; "
          f"largest feature gap {max(gaps[worst], default=0):.4f} ({worst}); in-sample accuracy {np.mean(right):.3f}")
    print(f"wall time per decision including image decoding and transfer: median {np.median(times):.0f} ms "
          f"(the first case of each roadmap also pays for its mask and search)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fit")
    sub.add_parser("check")
    sub.add_parser("case").add_argument("case_id")
    images = sub.add_parser("images")
    images.add_argument("--roadmap", required=True, help="unannotated roadmap image")
    images.add_argument("--f1", required=True, help="first history frame")
    images.add_argument("--f6", required=True, help="current frame")
    images.add_argument("--goal", required=True, type=float, nargs=2, metavar=("X", "Y"))
    images.add_argument("--depth-f1", required=True, type=float, help="insertion depth at f1 relative to f6, mm")
    args = parser.parse_args()
    if args.command == "fit":
        fit_final()
        sys.exit()
    import torch
    if not torch.cuda.is_available():
        parser.error("CUDA unavailable; run inside a GPU allocation")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.command == "check":
        check()
    elif args.command == "case":
        case = next((c for c in load_cases() if c["case_id"] == args.case_id), None)
        if case is None:
            parser.error("unknown case_id")
        action, p, _ = Predictor().predict_case(case, data_root())
        print(f"{action}  P(advance) = {p:.3f}")
    else:
        action, p, _ = Predictor().predict(Path(args.roadmap), Path(args.f1), Path(args.f6), args.goal, args.depth_f1)
        print(f"{action}  P(advance) = {p:.3f}")
