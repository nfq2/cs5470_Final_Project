"""Route features without a vessel tree or a root: does the cheapest path from the wire tip
to the target start out forward along the wire, or back along it?

python route.py                 # CPU, all 416 cases -> WORK/features_gpu_fast.npz
python route.py --mask cached   # use the CPU masks cached by archive/dino_experiments/geo.py instead of roadmap.py's

Per roadmap (goal map), once:
  1. vessel mask: Frangi vesselness at vessel scale on the roadmap, hysteresis threshold,
     closing, small pieces removed (roadmap.py runs the filter on the GPU and saves the masks);
  2. cost grid at 1/3 resolution: 1 per pixel on a vessel, OFF_VESSEL off it, so gaps cost
     but stay passable;
  3. one minimum-cost search from the target, which gives the cheapest path from every pixel.
Per decision:
  4. wire heading: unit vector from the thin dark ridge 10-44 px behind the located tip to
     the tip (Frangi at wire scale on a 97x97 crop);
  5. trace the path from the tip to the target and compare its first 30/60/100 px with the
     heading (cosine near +1: target lies ahead; near -1: the wire must come back first).

Needs WORK/tips.json from locator.py and WORK/masks.npz from roadmap.py. Prints aggregate numbers only; features stay in $PSCRATCH.
"""
import argparse
import json
import os
import sys
import time
import warnings
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import apply_hysteresis_threshold
from skimage.graph import MCP_Geometric
from skimage.morphology import binary_closing, disk, remove_small_objects

sys.path.append(str(Path(__file__).resolve().parents[2]))
from common.data import data_root, load_cases  # noqa: E402

from paths import SCRATCH, WORK  # noqa: E402
GEO_CACHE = SCRATCH / "dino/geo"                # <case_id>.npz from archive/dino_experiments/geo.py

H, W, DS = 1050, 1065, 3                        # native frame; the path grid is 1/3 resolution
GRID_H, GRID_W = H // DS, W // DS
VESSEL_SIGMAS = np.arange(3, 14, 2)             # native px; contrast-filled vessels are ~10-40 px wide
WIRE_SIGMAS = (1.0, 1.5, 2.0)                   # the wire is 2-3 px wide
OFF_VESSEL = 30.0                               # cost per pixel off the mask (3, 10 and 100 are within 0.01 validation AUROC)
CROP = 48                                       # half-size of the heading crop
MM_PER_PX = 0.136
FEATURES = ["d6", "c30", "c60", "c100", "s60", "cgoal", "geod", "detour",          # frame 6 and the target
            "geod_prog", "eu", "push",                                             # + frame 1
            "m60", "n_prev_on_path", "backtrack"]                                  # + frames 2-5


def vesselness(image, sigmas, beta=0.5):
    """Frangi vesselness for dark ridges, from Gaussian second derivatives (largest over scales)."""
    out = np.zeros(image.shape, np.float32)
    for s in sigmas:
        hrr = ndi.gaussian_filter(image, s, order=(2, 0)) * s * s
        hcc = ndi.gaussian_filter(image, s, order=(0, 2)) * s * s
        hrc = ndi.gaussian_filter(image, s, order=(1, 1)) * s * s
        mean, root = (hrr + hcc) / 2, np.sqrt(((hrr - hcc) / 2) ** 2 + hrc ** 2)
        a, b = mean + root, mean - root
        big = np.where(np.abs(a) >= np.abs(b), a, b)          # curvature across the ridge
        small = np.where(np.abs(a) >= np.abs(b), b, a)        # curvature along it
        strength = big ** 2 + small ** 2
        gamma = max(float(np.sqrt(strength.max())) / 2, 1e-10)
        v = np.exp(-(small / (big + 1e-10)) ** 2 / (2 * beta ** 2)) * (1 - np.exp(-strength / (2 * gamma ** 2)))
        v[big <= 0] = 0                                       # a dark ridge curves upward across itself
        out = np.maximum(out, v.astype(np.float32))
    return out


def load_gray(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32) / 255


def pool(array, reduce):
    """Native-resolution array -> the 1/3-resolution grid."""
    return reduce(array[:GRID_H * DS, :GRID_W * DS].reshape(GRID_H, DS, GRID_W, DS), axis=(1, 3))


def clean_mask(response):
    """Native-resolution vesselness -> grid mask: hysteresis threshold, closing, small pieces removed."""
    response[: int(0.30 * H), int(0.86 * W):] = 0             # simulator overlays, top right
    high, low = np.percentile(response, [97, 92])
    mask = binary_closing(apply_hysteresis_threshold(response, low, high), disk(3))
    return pool(remove_small_objects(mask, 800), np.max)


def roadmap_mask(gray):
    """Vessel mask from the roadmap image on the CPU. Same recipe as archive/dino_experiments/geo.py; roadmap.py runs
    the same filter on the GPU."""
    from skimage.filters import frangi
    return clean_mask(frangi(gray, sigmas=VESSEL_SIGMAS, black_ridges=True))


def cached_mask(case_id):
    """The same mask as roadmap_mask, read from the cache archive/dino_experiments/geo.py wrote for this case."""
    saved = np.load(GEO_CACHE / f"{case_id}.npz")
    shape = tuple(saved["shape"])
    return pool(np.unpackbits(saved["mask"])[: shape[0] * shape[1]].reshape(shape), np.max).astype(bool)


def search_from(mask, goal_xy):
    """Minimum-cost search from the target over the grid; returns the object that traces paths."""
    cost = np.where(mask, 1.0, OFF_VESSEL)
    search = MCP_Geometric(cost, fully_connected=True)
    search.find_costs([cell(goal_xy)])
    return search


def cell(xy):
    return (int(np.clip(xy[1] / DS, 0, GRID_H - 1)), int(np.clip(xy[0] / DS, 0, GRID_W - 1)))


def path_to_target(search, xy):
    """Native-pixel points from xy to the target along the cheapest path, and arc length at each."""
    cells = np.array(search.traceback(cell(xy)))[::-1]        # traceback runs target -> xy
    points = np.c_[(cells[:, 1] + 0.5) * DS, (cells[:, 0] + 0.5) * DS]
    arc = np.r_[0.0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    points[0] = xy
    return points, arc


def wire_heading(frame, tip, method="fast"):
    """Unit vector along the wire at its tip, pointing the way the tip points; None if no wire is found."""
    x, y = int(round(tip[0])), int(round(tip[1]))
    x0, y0 = max(x - CROP, 0), max(y - CROP, 0)
    crop = frame[y0:y + CROP + 1, x0:x + CROP + 1]
    if min(crop.shape) < 40:
        return None
    if method == "fast":
        response = vesselness(crop, WIRE_SIGMAS)
    else:
        from skimage.filters import frangi
        response = frangi(crop, sigmas=list(WIRE_SIGMAS), black_ridges=True)
    rows, cols = np.mgrid[:crop.shape[0], :crop.shape[1]]
    dx, dy = cols - (x - x0), rows - (y - y0)
    radius = np.hypot(dx, dy)
    ring = (radius >= 10) & (radius < 44) & (response > np.percentile(response, 92))
    weight = response[ring]
    if ring.sum() < 4 or weight.sum() <= 0:
        return None
    back = np.array([(weight * dx[ring] / radius[ring]).sum(), (weight * dy[ring] / radius[ring]).sum()]) / weight.sum()
    norm = np.hypot(*back)
    return -back / norm if norm > 1e-3 else None


def decision_features(search, frame6, tips, goal, depth_mm, heading_method="fast"):
    """All features for one decision. tips: 6 x 2 located tips (f1..f6)."""
    tip = tips[5]
    points, arc = path_to_target(search, tip)
    keep = arc <= 420
    near, near_arc = points[keep], arc[keep]
    _, arc1 = path_to_target(search, tips[0])

    def direction(length):
        if near_arc[-1] < 6:                                   # already at the target
            return None
        v = near[min(int(np.searchsorted(near_arc, length)), len(near) - 1)] - tip
        n = np.hypot(*v)
        return v / n if n > 1e-6 else None

    heading = wire_heading(frame6, tip, heading_method)
    motion = None                                              # heading from recent tip motion
    for j in range(4, -1, -1):
        v = tip - tips[j]
        if 8 < np.hypot(*v) < 150:
            motion = v / np.hypot(*v)
            break
    cos = lambda a, b: float(a @ b) if a is not None and b is not None else np.nan            # noqa: E731
    sin = lambda a, b: float(abs(a[0] * b[1] - a[1] * b[0])) if a is not None and b is not None else np.nan   # noqa: E731
    to_goal = (goal - tip) / (np.hypot(*(goal - tip)) + 1e-9)
    d6 = float(np.hypot(*(tip - goal)))
    out = {"d6": d6, "geod": float(arc[-1]), "detour": float(arc[-1]) / max(d6, 1.0), "geod_prog": float(arc1[-1] - arc[-1]),
           "c30": cos(heading, direction(30)), "c60": cos(heading, direction(60)), "c100": cos(heading, direction(100)),
           "s60": sin(heading, direction(60)), "cgoal": cos(heading, to_goal), "m60": cos(motion, direction(60)),
           "eu": float(np.hypot(*(tip - tips[0]))) * MM_PER_PX, "push": float(-depth_mm[0])}
    # Where the tip was earlier is where the wire body lies now. If those points sit on the
    # path to the target, the path runs back along the wire.
    on_path, backtrack = 0, 0.0
    for k in range(5):
        d = np.hypot(*(near - tips[k]).T)
        j = int(d.argmin())
        if d[j] <= 15 and near_arc[j] > 10:
            on_path += 1
            backtrack = max(backtrack, float(near_arc[j]))
    out["n_prev_on_path"], out["backtrack"] = float(on_path), backtrack
    return out


def process_roadmap(job):
    """All decisions that share one roadmap image (and so one mask and one search)."""
    mask, heading_kind, root, goal_path, group = job
    first = group[0][0]
    if isinstance(mask, str):
        mask = cached_mask(first["case_id"]) if mask == "cached" else roadmap_mask(load_gray(root / goal_path))
    search = search_from(mask, first["goal_xy"])
    rows = []
    for case, tips in group:
        frame6 = load_gray(root / case["clean_paths"][6])
        features = decision_features(search, frame6, np.array([t[:2] for t in tips], float), np.array(case["goal_xy"], float),
                                     case["depth_relative_mm"], heading_kind)
        rows.append((case["case_id"], features))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mask", choices=["gpu", "cached", "compute"], default="gpu",
                        help="gpu: WORK/masks.npz from roadmap.py; cached: masks saved by archive/dino_experiments/geo.py; "
                             "compute: the same recipe on the CPU here (about 2.7 s per roadmap)")
    parser.add_argument("--heading", choices=["fast", "skimage"], default="fast",
                        help="wire-scale ridge filter: our Gaussian-derivative Frangi (default) or skimage's, 10x slower, same accuracy")
    parser.add_argument("--processes", type=int, default=16)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    cases, root = load_cases(), data_root()
    tips = json.load(open(WORK / "tips.json"))
    groups = defaultdict(list)
    for case in cases:
        groups[(case["clean_paths"][0], tuple(case["goal_xy"]))].append((case, tips[case["case_id"]]))
    start = time.time()
    with Pool(args.processes) as pool:
        saved = np.load(WORK / "masks.npz") if args.mask == "gpu" else None
        masks = dict(zip(saved["paths"], saved["masks"])) if saved is not None else {}
        results = pool.map(process_roadmap, [(masks.get(path, args.mask), args.heading, root, path, group)
                                             for (path, _), group in groups.items()], chunksize=2)
    by_id = dict(row for rows in results for row in rows)
    table = {name: np.array([by_id[c["case_id"]][name] for c in cases], float) for name in FEATURES}
    name = f"{args.mask}_{args.heading}"
    np.savez(WORK / f"features_{name}.npz", **table)
    forward = table["c60"] > 0.5
    labels = np.array([c["label"] for c in cases])
    print(f"{name}: {len(cases)} decisions on {len(groups)} roadmaps in {time.time() - start:.0f}s; heading found for "
          f"{np.isfinite(table['c60']).mean():.2f}; path to target starts forward along the wire for "
          f"{forward[labels == 1].mean():.2f} of advances and {forward[labels == 0].mean():.2f} of retracts")
