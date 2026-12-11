"""Vessel mask of every roadmap (goal map), with the Frangi filter on the GPU.

python roadmap.py     # GPU, seconds: WORK/masks.npz, one 350x355 mask per distinct roadmap

The mask recipe is the one in archive/dino_experiments/geo.py: Frangi vesselness at six vessel scales on the
native-resolution roadmap, hysteresis threshold, closing, small pieces removed. On one CPU
core the filter takes about 2.7 s per roadmap, which would dominate the pipeline whenever a
new roadmap arrives. frangi_gpu below is a line-for-line port of skimage.filters.frangi
(2-D, black ridges) to torch, including its two quirks: the Hessian is two successive
first-derivative Gaussian filters at sigma / sqrt(2) with an 8-sigma kernel, and gamma is
taken from the first scale and reused. The clean-up after the filter stays on the CPU.
Prints aggregate numbers only.
"""
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parents[2]))
from common.data import data_root, load_cases  # noqa: E402
from route import GEO_CACHE, VESSEL_SIGMAS, WORK, cached_mask, clean_mask, load_gray  # noqa: E402


def _filter(x, kernel, axis):
    """1-D convolution along rows (axis 0) or columns (axis 1) with scipy's 'reflect' border."""
    r = (len(kernel) - 1) // 2
    if axis == 0:
        x = torch.cat([x[..., :r, :].flip(-2), x, x[..., -r:, :].flip(-2)], -2)
        return F.conv2d(x, kernel.flip(0).view(1, 1, -1, 1))
    x = torch.cat([x[..., :r].flip(-1), x, x[..., -r:].flip(-1)], -1)
    return F.conv2d(x, kernel.flip(0).view(1, 1, 1, -1))


@torch.no_grad()
def frangi_gpu(image, sigmas, beta=0.5):
    """skimage.filters.frangi(image, sigmas=sigmas, black_ridges=True) for a 2-D float32 tensor."""
    x = image[None, None]
    out = torch.zeros_like(x)
    gamma = None
    for sigma in sigmas:
        s = float(sigma) / math.sqrt(2)
        radius = int(8 * s + 0.5)
        t = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
        smooth = torch.exp(-0.5 * t ** 2 / s ** 2)
        smooth = smooth / smooth.sum()
        deriv = -t / s ** 2 * smooth
        grad_r = _filter(_filter(x, deriv, 0), smooth, 1)
        grad_c = _filter(_filter(x, smooth, 0), deriv, 1)
        hrr = _filter(_filter(grad_r, deriv, 0), smooth, 1)
        hrc = _filter(_filter(grad_r, smooth, 0), deriv, 1)
        hcc = _filter(_filter(grad_c, smooth, 0), deriv, 1)
        mean, root = (hrr + hcc) / 2, torch.sqrt(((hrr - hcc) / 2) ** 2 + hrc ** 2)
        a, b = mean + root, mean - root
        big = torch.where(a.abs() >= b.abs(), a, b)           # larger in magnitude: across the ridge
        small = torch.where(a.abs() >= b.abs(), b, a)
        strength = a ** 2 + b ** 2
        if gamma is None:                                     # skimage sets gamma at the first scale only
            gamma = float(strength.max().sqrt()) / 2 or 1.0
        blob = small.abs() / big.clamp_min(1e-10)             # a negative `big` (bright ridge) underflows to 0
        out = torch.maximum(out, torch.exp(-blob ** 2 / (2 * beta ** 2)) * (1 - torch.exp(-strength / (2 * gamma ** 2))))
    return out[0, 0]


def roadmap_mask_gpu(gray):
    """Grid mask for one roadmap: gray is a native-resolution float32 array in [0, 1]."""
    response = frangi_gpu(torch.from_numpy(gray).to("cuda"), VESSEL_SIGMAS)
    return clean_mask(response.cpu().numpy())


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cases, root = load_cases(), data_root()
    first_case = {}
    for case in cases:
        first_case.setdefault(case["clean_paths"][0], case["case_id"])
    paths = sorted(first_case)
    start = time.time()
    masks = np.stack([roadmap_mask_gpu(load_gray(root / path)) for path in paths])
    elapsed = time.time() - start
    np.savez_compressed(WORK / "masks.npz", paths=np.array(paths), masks=masks)
    print(f"{len(paths)} roadmaps for {len(cases)} decisions in {elapsed:.1f}s including image loading; "
          f"vessel share of the grid: median {np.median(masks.mean((1, 2))):.3f}")
    if all((GEO_CACHE / f"{first_case[p]}.npz").exists() for p in paths):
        overlap = []
        for path, mask in zip(paths, masks):
            reference = cached_mask(first_case[path])
            overlap.append((mask & reference).sum() / max((mask | reference).sum(), 1))
        print(f"agreement with the CPU masks cached by archive/dino_experiments/geo.py (intersection over union): "
              f"median {np.median(overlap):.4f}, minimum {min(overlap):.4f}")
