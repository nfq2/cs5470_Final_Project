"""Latency of the geometric pipeline, stage by stage.

python latency.py                       # inside a GPU allocation; writes WORK/latency.json
python latency.py --compare-precision   # tip locator in FP32 and FP16, back to back on the same GPU;
                                        # writes WORK/precision_latency.json and nothing else

GPU stage (tip locator): the team protocol in common/latency.py. One decision, frames
already on the GPU, 20 warm-up and 100 timed forwards, synchronised before and after, median,
FP32 with TF32 off. Timed for 1, 2 and 6 frames, batched across frames.
CPU stages, single thread, median over a sample of cases:
  per decision  wire heading; path trace + features + classifier
  per roadmap   vessel mask (Frangi on the GPU, clean-up on the CPU); minimum-cost search from the target
A roadmap serves every decision made while it is on screen (416 decisions use 183 roadmaps
in this dataset), so the per-roadmap cost is reported separately and also amortised.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[2]))
from common.data import data_root, load_cases  # noqa: E402
from common.latency import forward_latency  # noqa: E402
import locator  # noqa: E402
from locator import WORK, backbone, load, load_heads, locate  # noqa: E402
from roadmap import roadmap_mask_gpu  # noqa: E402
from route import decision_features, load_gray, roadmap_mask, search_from, wire_heading  # noqa: E402


def median_ms(fn, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def compare_precision():
    """Time the tip locator in FP32 and in FP16 (autocast) in one process, same GPU, same frames."""
    cases, root = load_cases(), data_root()
    coarse, fine = load_heads()
    frames = [load(root / cases[0]["clean_paths"][k]) for k in range(1, 7)]
    out = {"gpu": torch.cuda.get_device_name(0), "backbone": locator.BACKBONE, "input_size": locator.S}
    for precision in ("fp32", "fp16", "fp32", "fp16"):            # twice each, interleaved, to show run-to-run spread
        locator.PRECISION = precision
        for count in (1, 2, 6):
            ms = forward_latency(lambda: locate(frames[-count:], coarse, fine))["median_ms"]
            out.setdefault(f"{precision}_locator_{count}_frames_ms", []).append(ms)
    json.dump(out, open(WORK / "precision_latency.json", "w"), indent=1)
    print(f"{out['gpu']}; {out['backbone']} at {out['input_size']}; tip locator, median of 100 forwards, two runs each")
    for count in (1, 2, 6):
        a, b = out[f"fp32_locator_{count}_frames_ms"], out[f"fp16_locator_{count}_frames_ms"]
        print(f"   {count} frame(s): FP32 {a[0]:.1f} / {a[1]:.1f} ms   FP16 {b[0]:.1f} / {b[1]:.1f} ms   speed-up {min(a) / min(b):.2f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare-precision", action="store_true", help="time the tip locator in FP32 and FP16 and exit")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    if args.compare_precision:
        compare_precision()
        sys.exit()
    cases, root = load_cases(), data_root()
    tips = json.load(open(WORK / "tips.json"))
    coarse, fine = load_heads()
    out = {"gpu": torch.cuda.get_device_name(0), "precision": f"{locator.PRECISION.upper()}, TF32 disabled",
           "backbone_parameters": sum(p.numel() for p in backbone().parameters()),
           "head_parameters_each": sum(p.numel() for p in coarse.parameters())}

    frames = [load(root / cases[0]["clean_paths"][k]) for k in range(1, 7)]
    for count in (1, 2, 6):
        timing = forward_latency(lambda: locate(frames[-count:], coarse, fine))
        out[f"locator_{count}_frames_ms"] = timing["median_ms"]

    sample = cases[:: max(len(cases) // 20, 1)][:20]
    mask_ms, mask_cpu_ms, search_ms, heading_ms, trace_ms = [], [], [], [], []

    def gpu_mask(gray):
        torch.cuda.synchronize()
        mask = roadmap_mask_gpu(gray)
        torch.cuda.synchronize()
        return mask
    for _ in range(5):                                         # warm up the GPU filter
        gpu_mask(load_gray(root / sample[0]["clean_paths"][0]))
    for case in sample:
        gray, frame6 = load_gray(root / case["clean_paths"][0]), load_gray(root / case["clean_paths"][6])
        case_tips = np.array([t[:2] for t in tips[case["case_id"]]], float)
        goal = np.array(case["goal_xy"], float)
        mask_ms.append(median_ms(lambda: gpu_mask(gray), 5))
        if len(mask_cpu_ms) < 3:
            mask_cpu_ms.append(median_ms(lambda: roadmap_mask(gray.copy()), 1))
        mask = gpu_mask(gray)
        search_ms.append(median_ms(lambda: search_from(mask, goal), 3))
        search = search_from(mask, goal)
        heading_ms.append(median_ms(lambda: wire_heading(frame6, case_tips[5]), 20))
        both = median_ms(lambda: decision_features(search, frame6, case_tips, goal, case["depth_relative_mm"]), 20)
        trace_ms.append(max(both - heading_ms[-1], 0.0))
    roadmaps = len({c["clean_paths"][0] for c in cases})
    out.update(heading_ms=statistics.median(heading_ms), trace_features_ms=statistics.median(trace_ms),
               roadmap_mask_ms=statistics.median(mask_ms), roadmap_mask_cpu_ms=statistics.median(mask_cpu_ms),
               roadmap_search_ms=statistics.median(search_ms),
               decisions=len(cases), roadmaps=roadmaps)
    per_roadmap = out["roadmap_mask_ms"] + out["roadmap_search_ms"]
    for count in (1, 2, 6):
        decision = out[f"locator_{count}_frames_ms"] + out["heading_ms"] + out["trace_features_ms"]
        out[f"per_decision_{count}_frames_ms"] = decision
        out[f"amortised_{count}_frames_ms"] = decision + per_roadmap * roadmaps / len(cases)
        out[f"new_roadmap_{count}_frames_ms"] = decision + per_roadmap
    json.dump(out, open(WORK / "latency.json", "w"), indent=1)
    print(f"{out['gpu']}; backbone {out['backbone_parameters'] / 1e6:.2f}M frozen, heads 2 x {out['head_parameters_each'] / 1e3:.0f}k")
    print(f"per roadmap: vessel mask {out['roadmap_mask_ms']:.1f} ms (filter on GPU + clean-up on CPU; {out['roadmap_mask_cpu_ms']:.0f} ms all on one CPU core) "
          f"+ search from target {out['roadmap_search_ms']:.1f} ms ({roadmaps} roadmaps for {len(cases)} decisions)")
    print(f"per decision: wire heading {out['heading_ms']:.2f} ms, path trace + features {out['trace_features_ms']:.2f} ms")
    for count in (1, 2, 6):
        print(f"   {count} frame(s): locator {out[f'locator_{count}_frames_ms']:.1f} ms | per decision {out[f'per_decision_{count}_frames_ms']:.1f} ms | "
              f"amortised over roadmaps {out[f'amortised_{count}_frames_ms']:.1f} ms | decision on a new roadmap {out[f'new_roadmap_{count}_frames_ms']:.1f} ms")
