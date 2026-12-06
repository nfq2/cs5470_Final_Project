"""Accuracy versus latency: midpoint baselines, the Route-Heading (geometric) pipeline, and GPT-6 Astra.

python plot.py     # no dependencies; writes results/dino/geometric/accuracy_vs_latency.svg

Numbers are pooled five-fold test results on the 416 decisions (A100-SXM4-40GB, FP32):
baselines from results/summary.csv, Route-Heading from results/dino/geometric/summary.json,
GPT-6 Astra from the project brief (not measured by us; its case set is unconfirmed).
The same chart is drawn natively on the poster. It shows the two-frame model only; the
1- and 6-frame variants and the new-roadmap latency are in the README table.
"""
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results/dino/geometric/accuracy_vs_latency.svg"
W, H, L, R, T, B = 1200, 700, 110, 40, 80, 110
X0, X1, Y0, Y1 = 1.0, 10000.0, 50.0, 90.0
INK, MUTED, GRID, AXIS = "#000000", "#666666", "#e3e3e3", "#8a8a8a"
OURS, ASTRA, BASE = "#990000", "#1155cc", "#7a7a7a"          # poster crimson, blue, grey
FLOOR = 62.3


def x(ms):
    return L + (math.log10(ms) - math.log10(X0)) / (math.log10(X1) - math.log10(X0)) * (W - L - R)


def y(acc):
    return H - B - (acc - Y0) / (Y1 - Y0) * (H - T - B)


def text(px, py, s, size=22, fill=INK, anchor="start", weight="400"):
    return f'<text x="{px:.1f}" y="{py:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


if __name__ == "__main__":
    summary = json.load(open(REPO / "results/dino/geometric/summary.json"))
    ours_ms = summary["latency"]["per_decision_2_frames_ms"]
    ours_acc = 100 * summary["models"]["2 frames (f6 + f1)"]["test"]["overall_accuracy"]
    base = [(4.34, 58.2), (6.15, 62.3), (10.75, 62.3), (28.98, 61.5)]   # MobileNetV3-S, ResNet-18, RepViT-M0.9, DINOv2-S classifier
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Hanken Grotesk, Helvetica, Arial, sans-serif">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         text(20, 44, "Accuracy vs. latency per decision", 30, weight="700")]
    for acc in (60, 70, 80):
        s.append(f'<line x1="{L}" x2="{W - R}" y1="{y(acc):.1f}" y2="{y(acc):.1f}" stroke="{GRID}" stroke-width="2"/>')
        s.append(text(L - 14, y(acc) + 8, f"{acc}%", 24, MUTED, "end"))
    s.append(f'<line x1="{L}" x2="{W - R}" y1="{H - B}" y2="{H - B}" stroke="{AXIS}" stroke-width="3"/>')
    for ms, label in ((1, "1 ms"), (10, "10 ms"), (100, "100 ms"), (1000, "1 s"), (10000, "10 s")):
        s.append(text(x(ms), H - B + 38, label, 24, MUTED, "middle"))
    s.append(text((L + W - R) / 2, H - 22, "Latency per decision (log scale)", 24, MUTED, "middle"))
    s.append(f'<line x1="{L}" x2="{W - R}" y1="{y(FLOOR):.1f}" y2="{y(FLOOR):.1f}" stroke="#333333" stroke-width="3" stroke-dasharray="12 8"/>')
    s.append(text(W - R, y(FLOOR) - 14, f"always advance, {FLOOR}%", 24, "#333333", "end"))
    for ms, acc in base:
        s.append(f'<circle cx="{x(ms):.1f}" cy="{y(acc):.1f}" r="14" fill="{BASE}"/>')
    s.append(text(x(2.2), y(58.2) + 50, "4 midpoint classifiers", 26, "#333333"))
    ax, ay = x(3500), y(82)
    s.append(f'<circle cx="{ax:.1f}" cy="{ay:.1f}" r="18" fill="{ASTRA}"/>')
    s.append(text(ax - 32, ay - 12, "GPT-6 Astra", 26, INK, "end", "700"))
    s.append(text(ax - 32, ay + 20, "82% at 3–4 s", 26, INK, "end"))
    ox, oy = x(ours_ms), y(ours_acc)
    s.append(f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="24" fill="{OURS}" stroke="#ffffff" stroke-width="5"/>')
    s.append(text(ox + 40, oy - 10, "Route-Heading (ours)", 28, INK, weight="700"))
    s.append(text(ox + 40, oy + 24, f"{ours_acc:.1f}% at {ours_ms:.0f} ms", 28, INK))
    s.append("</svg>")
    OUT.write_text("\n".join(s))
    print("wrote", OUT.relative_to(REPO))
