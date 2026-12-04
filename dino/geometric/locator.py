"""Few-shot guidewire-tip locator on frozen DINOv2-S features.

python locator.py train     # GPU, ~1 min: fits the two heatmap heads, prints error on held-out clicks
python locator.py locate    # GPU, ~2 min: tip in all six history frames of every case

Frozen ViT-S/14 at 448. Tokens of blocks 6, 9 and 12 are concatenated (1152-d) on the 32x32
patch grid; last-block tokens alone do not localise the tip. A coarse head reads the whole
frame resized to 448. A fine head reads native-resolution 448 crops centred on the current
estimate, twice. A 5x5 soft-argmax around the heatmap peak gives the pixel.

Training tips: the 30 originally clicked cases (f1 and f6) and the advisor's long-horizon
tip labels. Validation tips: the 35 freshly clicked cases; their recordings are excluded
from training. Prints aggregate numbers only. Tips and weights stay in $PSCRATCH.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[2]))
from common.data import data_root, load_cases  # noqa: E402

from paths import PRECISION, SCRATCH, VARIANT, WORK  # noqa: E402
CLICKS = SCRATCH / "dino/geo/tips_clicked.json"        # training clicks (30 cases)
FRESH = SCRATCH / "dino/geo/tips_clicked_fresh.json"   # validation clicks (35 cases, unseen recordings)
ADVISOR = Path("/global/cfs/cdirs/m4999/studentdata/CS5470-long-horizon/dataset")
TOOL_ENDS = SCRATCH / "tiptool/tool_candidates.json"   # optional: wire-fragment endpoints from the advisor's tip tool

# Backbone variant, chosen with TIP_BACKBONE. "dinov2" is the reported model; the others are
# experiments and write to their own folder so the reported artifacts are never overwritten.
VARIANTS = {"dinov2": ("vit_small_patch14_dinov2.lvd142m", 448, 32),      # name, input size, patch grid
            "dinov3": ("vit_small_patch16_dinov3.lvd1689m", 448, 28),
            "dinov3-512": ("vit_small_patch16_dinov3.lvd1689m", 512, 32)}
BACKBONE, S, G = VARIANTS[VARIANT]
LAYERS = [5, 8, 11]                                    # blocks 6, 9, 12
C = 1152                                               # feature channels (3 x 384)
H, W = 1050, 1065                                      # native frame
FULL = (0, 0, W, H)
DEVICE = "cuda"
_backbone = None


def backbone():
    global _backbone
    if _backbone is None:
        _backbone = timm.create_model(BACKBONE, pretrained=True, num_classes=0, img_size=S).to(DEVICE).eval()
    return _backbone


def load(path):
    """Grayscale frame in [0, 1] on the GPU."""
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    if array.shape != (H, W):
        raise ValueError(f"expected a {W}x{H} frame, got {array.shape[::-1]}")
    return torch.from_numpy(array).to(DEVICE)


def window(image, win):
    """Crop (x0, y0, w, h) from a frame and resize to S x S if needed: 1 x 1 x S x S."""
    x0, y0, w, h = [int(round(v)) for v in win]
    crop = image[y0:y0 + h, x0:x0 + w][None, None]
    if (h, w) != (S, S):
        crop = F.interpolate(crop, size=(S, S), mode="bilinear", antialias=True, align_corners=False)
    return crop


@torch.no_grad()
def encode(crops):
    """B x 1 x S x S in [0, 1] -> B x C x G x G features."""
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(crops), 32):
        x = (crops[i:i + 32].expand(-1, 3, -1, -1) - mean) / std
        model = backbone()
        with torch.autocast("cuda", dtype=torch.float16, enabled=PRECISION == "fp16"):
            if hasattr(model, "get_intermediate_layers"):       # timm VisionTransformer (DINOv2)
                maps = model.get_intermediate_layers(x, n=LAYERS, reshape=True, norm=True)
            else:                                               # timm Eva (DINOv3): same maps, different method
                maps = model.forward_intermediates(x, indices=LAYERS, norm=True, output_fmt="NCHW", intermediates_only=True)
        out.append(torch.cat(maps, 1))
    return torch.cat(out)


class Head(nn.Module):
    """Heatmap head on the patch grid: 1x1, 3x3, 1x1 convolutions (295k parameters)."""

    def __init__(self, hidden=128):
        super().__init__()
        self.drop = nn.Dropout2d(0.1)
        self.c0 = nn.Conv2d(C, hidden, 1)
        self.c1 = nn.Conv2d(hidden, hidden, 3, padding=1)
        self.c2 = nn.Conv2d(hidden, 1, 1)

    def forward(self, features):
        return self.c2(F.relu(self.c1(F.relu(self.c0(self.drop(features.float())))))).squeeze(1)


def clamp_window(cx, cy):
    """Native-resolution S x S window centred on (cx, cy), kept inside the frame."""
    return (float(np.clip(cx - S / 2, 0, W - S)), float(np.clip(cy - S / 2, 0, H - S)), S, S)


@torch.no_grad()
def decode(logits, wins):
    """B x G x G logits -> [(x, y, peak probability)] in native pixels, 5x5 soft-argmax at the peak."""
    out = []
    prob = torch.sigmoid(logits)
    cells = torch.arange(G, device=DEVICE) + 0.5
    for b in range(len(prob)):
        iy, ix = divmod(int(prob[b].argmax()), G)
        ys, xs = slice(max(iy - 2, 0), iy + 3), slice(max(ix - 2, 0), ix + 3)
        w = prob[b][ys, xs]
        cy = (cells[ys][:, None] * w).sum() / w.sum()
        cx = (cells[xs][None, :] * w).sum() / w.sum()
        x0, y0, ww, hh = wins[b]
        out.append((x0 + float(cx) / G * ww, y0 + float(cy) / G * hh, float(prob[b].max())))
    return out


@torch.no_grad()
def locate(frames, coarse, fine):
    """Tips for a list of frames, batched: one coarse pass, then two fine passes."""
    current = decode(coarse(encode(torch.cat([window(f, FULL) for f in frames]))), [FULL] * len(frames))
    for _ in range(2):
        wins = [clamp_window(x, y) for x, y, _ in current]
        current = decode(fine(encode(torch.cat([window(f, w) for f, w in zip(frames, wins)]))), wins)
    return current


def load_heads(path=None):
    state = torch.load(path or WORK / "heads.pt", map_location=DEVICE, weights_only=True)
    coarse, fine = Head().to(DEVICE).eval(), Head().to(DEVICE).eval()
    coarse.load_state_dict(state["coarse"])
    fine.load_state_dict(state["fine"])
    return coarse, fine


# ---------------------------------------------------------------- training

def clicked_items(path, cases, root):
    """One item per clicked frame: f6 then f1 of each clicked case."""
    by_id = {c["case_id"]: c for c in cases}
    items = []
    for click in json.load(open(path)):
        case = by_id[click["case_id"]]
        for key, index in (("f6", 6), ("f1", 1)):
            if click[key] is not None:
                items.append({"path": str(root / case["clean_paths"][index]), "xy": click[key],
                              "recording": case["episode"], "frame": key})
    return items


def target(xy, win, sigma):
    """Gaussian on the patch grid at the tip; all zeros when the tip is outside the window."""
    x0, y0, w, h = win
    gx, gy = (xy[0] - x0) / w * G, (xy[1] - y0) / h * G
    if not (0 <= gx < G and 0 <= gy < G):
        return torch.zeros(G, G)
    c = torch.arange(G) + 0.5
    return torch.exp(-((c[None, :] - gx) ** 2 + (c[:, None] - gy) ** 2) / (2 * sigma ** 2))


def coarse_windows(xy, count, rng):
    """The full frame, plus random 75-100% windows that keep the tip inside."""
    wins = [FULL]
    while len(wins) < count:
        s = rng.uniform(0.75, 1.0)
        w, h = W * s, H * s
        x0, y0 = rng.uniform(0, W - w), rng.uniform(0, H - h)
        if x0 + 0.05 * w < xy[0] < x0 + 0.95 * w and y0 + 0.05 * h < xy[1] < y0 + 0.95 * h:
            wins.append((x0, y0, w, h))
    return wins


def fine_windows(xy, ends, rng, positives=10, negatives=6):
    """Native crops jittered around the tip, around each tool endpoint (so the head learns
    which end of a wire fragment is the tip), and at random places."""
    wins = [clamp_window(xy[0] + rng.uniform(-180, 180), xy[1] + rng.uniform(-180, 180)) for _ in range(positives)]
    for end in ends:
        wins += [clamp_window(end[0] + rng.uniform(-60, 60), end[1] + rng.uniform(-60, 60)) for _ in range(2)]
    wins += [(float(rng.uniform(0, W - S)), float(rng.uniform(0, H - S)), S, S) for _ in range(negatives)]
    return wins


def build(items, make_windows, sigma, rng):
    """Cached features and heatmap targets for every training crop."""
    features, targets = [], []
    for item in items:
        image = load(item["path"])
        crops = []
        for win in make_windows(item):
            gain, offset = rng.uniform(0.8, 1.2), rng.uniform(-0.08, 0.08)   # contrast jitter
            crops.append((window(image, win) * gain + offset).clamp(0, 1))
            targets.append(target(item["xy"], win, sigma))
        features.append(encode(torch.cat(crops)).half())
    return torch.cat(features), torch.stack(targets).to(DEVICE)


def fit(features, targets, steps=2500, batch=64):
    head = Head().to(DEVICE)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    positive_weight = torch.tensor(10.0, device=DEVICE)
    for _ in range(steps):
        i = torch.randint(0, len(features), (batch,), device=DEVICE)
        loss = F.binary_cross_entropy_with_logits(head(features[i]), targets[i], pos_weight=positive_weight)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return head.eval()


def train():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    cases, root = load_cases(), data_root()
    held_out = clicked_items(FRESH, cases, root)
    held_out_recordings = {item["recording"] for item in held_out}
    items = clicked_items(CLICKS, cases, root)
    if {item["recording"] for item in items} & held_out_recordings:
        raise ValueError("training and validation clicks share a recording")
    clicked = len(items)
    dropped = 0
    for row in csv.DictReader(open(ADVISOR / "labels.csv")):
        recording = row["case"].rsplit("_f", 1)[0]
        if recording in held_out_recordings:
            dropped += 1
            continue
        items.append({"path": str(ADVISOR / "frames" / f"{row['case']}.png"),
                      "xy": [float(row["tip_x"]), float(row["tip_y"])], "recording": recording, "frame": "advisor"})
    ends = json.load(open(TOOL_ENDS)) if TOOL_ENDS.exists() else {}
    tool_key = lambda path: path.replace(str(root), str(SCRATCH / "shorthorizon2"))   # noqa: E731  cache keys use $PSCRATCH
    with_ends = sum(bool(ends.get(tool_key(item["path"]), {}).get("ends")) for item in items)
    print(f"training tips {len(items)} (clicked {clicked}, advisor {len(items) - clicked}; {dropped} advisor frames dropped "
          f"for sharing a validation recording; tool endpoints for {with_ends}); validation tips {len(held_out)}")

    start = time.time()
    backbone()
    coarse_data = build(items, lambda item: coarse_windows(item["xy"], 8, rng), 0.7, rng)
    fine_data = build(items, lambda item: fine_windows(item["xy"], ends.get(tool_key(item["path"]), {"ends": []})["ends"][:6], rng), 1.0, rng)
    coarse, fine = fit(*coarse_data), fit(*fine_data)
    print(f"{len(coarse_data[0])} coarse and {len(fine_data[0])} fine crops; trained in {time.time() - start:.0f}s")

    errors, frames = [], []
    for item in held_out:
        x, y, _ = locate([load(item["path"])], coarse, fine)[0]
        errors.append(float(np.hypot(x - item["xy"][0], y - item["xy"][1])))
        frames.append(item["frame"])
    errors, frames = np.array(errors), np.array(frames)
    print("validation clicks, recordings never seen in training:")
    for name, keep in (("all", np.ones(len(errors), bool)), ("f6", frames == "f6"), ("f1", frames == "f1")):
        e = errors[keep]
        print(f"   {name:<3s} n={len(e):3d}  median {np.median(e):5.1f} px | within 10 px {np.mean(e <= 10):.2f}, "
              f"20 px {np.mean(e <= 20):.2f}, 50 px {np.mean(e <= 50):.2f} | beyond 100 px {np.mean(e > 100):.2f}")
    WORK.mkdir(parents=True, exist_ok=True)
    torch.save({"coarse": coarse.state_dict(), "fine": fine.state_dict()}, WORK / "heads.pt")
    json.dump({"n": len(errors), "median_px": float(np.median(errors)), "within_20px": float(np.mean(errors <= 20)),
               "f6_median_px": float(np.median(errors[frames == "f6"])), "f6_within_20px": float(np.mean(errors[frames == "f6"] <= 20)),
               "f1_median_px": float(np.median(errors[frames == "f1"])), "f1_within_20px": float(np.mean(errors[frames == "f1"] <= 20)),
               "training_tips": len(items)}, open(WORK / "locator_validation.json", "w"), indent=1)
    print("saved", WORK / "heads.pt")


def locate_all():
    """Tip (x, y, confidence) in the six history frames of every case -> WORK/tips.json."""
    cases, root = load_cases(), data_root()
    coarse, fine = load_heads()
    start = time.time()
    cache, tips = {}, {}
    for case in cases:
        row = []
        for index in range(1, 7):
            path = str(root / case["clean_paths"][index])
            if path not in cache:
                cache[path] = list(locate([load(path)], coarse, fine)[0])
            row.append(cache[path])
        tips[case["case_id"]] = row
    json.dump(tips, open(WORK / "tips.json", "w"))
    steps = np.array([[np.hypot(r[k + 1][0] - r[k][0], r[k + 1][1] - r[k][1]) for k in range(5)] for r in tips.values()])
    print(f"{len(tips)} cases x 6 frames ({len(cache)} unique frames) in {time.time() - start:.0f}s; "
          f"median tip move per step {np.median(steps):.0f} px; steps over 150 px {np.mean(steps > 150):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["train", "locate"])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA unavailable; run inside a GPU allocation")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    train() if args.command == "train" else locate_all()
