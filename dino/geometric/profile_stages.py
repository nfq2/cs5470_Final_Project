"""Where the time goes when one decision is made from image files.

python profile_stages.py     # GPU: all 416 decisions in dataset order, each stage timed separately, FP32

latency.py times the stages with the images already in memory, which is how the midpoint
classifiers were timed. This script runs every decision from start to finish, one after
another, and also times reading and decoding the PNG files. A decision whose roadmap was
already processed skips the vessel mask and the route search, as it would in a procedure.
Prints aggregate numbers only.
"""
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[2]))
from common.data import data_root, load_cases  # noqa: E402
import locator  # noqa: E402
import roadmap  # noqa: E402
from route import decision_features, load_gray, search_from  # noqa: E402


def t(fn):
    torch.cuda.synchronize(); s = time.perf_counter(); r = fn(); torch.cuda.synchronize()
    return r, (time.perf_counter() - s) * 1000

cases, root = load_cases(), data_root()
coarse, fine = locator.load_heads()
picked = list(range(len(cases)))
# warm-up on one case that is not timed
c = cases[1]; f = [locator.load(root / c["clean_paths"][k]) for k in (1, 6)]
for _ in range(5): locator.locate(f, coarse, fine)
roadmap.roadmap_mask_gpu(load_gray(root / c["clean_paths"][0]))
T = {k: [] for k in ("decode_2_frames", "tip_finder", "roadmap_decode", "vessel_mask", "route_search", "heading_and_features")}
seen, new, total_warm, total_new, decode_warm, decode_new = {}, 0, [], [], [], []
for i in picked:
    c = cases[i]; p = c["clean_paths"]; goal = np.array(c["goal_xy"], float)
    (f1, f6), a = t(lambda: (locator.load(root / p[1]), locator.load(root / p[6])))
    tips, b = t(lambda: locator.locate([f1, f6], coarse, fine))
    key = (p[0], tuple(goal)); extra = d1 = 0
    if key not in seen:
        new += 1
        g, d1 = t(lambda: load_gray(root / p[0]))
        m, d2 = t(lambda: roadmap.roadmap_mask_gpu(g))
        seen[key], d3 = t(lambda: search_from(m, goal))
        T["roadmap_decode"].append(d1); T["vessel_mask"].append(d2); T["route_search"].append(d3); extra = d1 + d2 + d3
    tip1, tip6 = (np.array(x[:2]) for x in tips)
    _, e = t(lambda: decision_features(seen[key], f6.cpu().numpy(), np.array([tip1] * 5 + [tip6]), goal, [float(c["depth_relative_mm"][0]), 0, 0, 0, 0, 0]))
    T["decode_2_frames"].append(a); T["tip_finder"].append(b); T["heading_and_features"].append(e)
    (total_new if extra else total_warm).append(b + e + extra - d1)
    (decode_new if extra else decode_warm).append(a + d1)
print(f"{torch.cuda.get_device_name(0)}; {len(picked)} cases from image files, FP32; {new} of them needed a new roadmap")
for k, v in T.items():
    print(f"   {k:<22s} median {st.median(v):7.1f} ms   (n={len(v)})")
print("per decision, start to finish, without decoding the PNG files:")
print(f"   roadmap already processed: median {st.median(total_warm):.1f} ms (n={len(total_warm)}), decoding adds {st.median(decode_warm):.1f} ms")
print(f"   new roadmap:               median {st.median(total_new):.1f} ms (n={len(total_new)}), decoding adds {st.median(decode_new):.1f} ms")
both = total_warm + total_new
print(f"   all decisions:             mean {sum(both) / len(both):.1f} ms, median {st.median(both):.1f} ms (n={len(both)})")
