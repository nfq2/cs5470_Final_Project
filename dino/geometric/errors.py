"""Where the two-frame model's errors are: the error-analysis table on the poster.

python errors.py                       # after route.py; CPU, seconds

Takes the out-of-fold test predictions of the two-frame model (the same fit as evaluate.py)
and counts missed retracts and missed advances in three groups, split by c60, the cosine
between the wire's heading and the first 60 px of the route to the target. A last row covers
the cases where the tip locator's confidence in frame 6 is below 0.8. Prints counts only.
For diagnosis: no feature or threshold of the model was chosen from this table.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))
from common.data import fold_ids, load_split  # noqa: E402

from evaluate import TWO_FRAMES, pooled  # noqa: E402
from paths import WORK  # noqa: E402

FORWARD, UNSURE = 0.5, 0.8          # |c60| above this is forward / backward; tip confidence below this is unsure

if __name__ == "__main__":
    cases, _ = load_split(fold_ids()[0])
    splits = [load_split(fold)[1] for fold in fold_ids()]
    labels = np.array([c["label"] for c in cases])                  # 1 = advance, 0 = retract
    table = dict(np.load(WORK / "features_gpu_fast.npz"))
    p, y, order = pooled(np.c_[tuple(table[f] for f in TWO_FRAMES)], labels, splits, "test")
    wrong = np.empty(len(labels), bool)
    wrong[order] = (p >= 0.5) != (y == 1)
    tips = json.load(open(WORK / "tips.json"))
    confidence = np.array([tips[c["case_id"]][5][2] for c in cases])        # frame 6
    retract, advance, c60 = labels == 0, labels == 1, table["c60"]

    print(f"errors {wrong.sum()} of {len(labels)}: missed retracts {(wrong & retract).sum()}, missed advances {(wrong & advance).sum()}")
    print(f"{'group':<42s} {'cases':>5s} {'missed retracts':>16s} {'missed advances':>16s} {'error':>6s}")
    for name, group in (("route starts forward (c60 > 0.5)", c60 > FORWARD),
                        ("route sideways", np.abs(c60) <= FORWARD),
                        ("route starts backward (c60 < -0.5)", c60 < -FORWARD),
                        ("frame-6 tip confidence below 0.8", confidence < UNSURE),
                        ("frame-6 tip confidence 0.8 or above", confidence >= UNSURE)):
        missed = lambda kind: f"{(wrong & group & kind).sum()} of {(group & kind).sum()}"       # noqa: E731
        print(f"{name:<42s} {group.sum():5d} {missed(retract):>16s} {missed(advance):>16s} {wrong[group].mean():6.1%}")
