"""Accuracy versus latency: midpoint baselines, the Route-Heading (geometric) pipeline, and the VLM references.

python plot.py     # no dependencies; writes results/dino/geometric/accuracy_vs_latency.svg

Numbers are pooled five-fold test results on the 416 decisions (A100-SXM4-40GB, FP32):
baselines from results/summary.csv, the Route-Heading rows from results/dino/geometric/summary.json,
the VLM references from the project brief (not measured by us; their case set is unconfirmed).
"""
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results/dino/geometric/accuracy_vs_latency.svg"
W, H, L, R, T, B = 1200, 760, 130, 40, 90, 120
X0, X1, Y0, Y1 = 2.0, 150000.0, 50.0, 90.0
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
OURS, VLM, BASE = "#2a78d6", "#eb6834", "#7a7972"
FLOOR = 62.3


def x(ms):
    return L + (math.log10(ms) - math.log10(X0)) / (math.log10(X1) - math.log10(X0)) * (W - L - R)


def y(acc):
    return H - B - (acc - Y0) / (Y1 - Y0) * (H - T - B)


def text(px, py, s, size=20, fill=INK, anchor="start", weight="400"):
    return f'<text x="{px:.1f}" y="{py:.1f}" font-size="{size * 1.3:.0f}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


if __name__ == "__main__":
    models = json.load(open(REPO / "results/dino/geometric/summary.json"))
    lat, mod = models["latency"], models["models"]
    ours = [(lat[f"per_decision_{n}_frames_ms"], 100 * mod[name]["test"]["overall_accuracy"], label)
            for n, name, label in ((1, "1 frame (f6 + target)", "1 frame"), (2, "2 frames (f6 + f1)", "2 frames"), (6, "6 frames", "6 frames"))]
    cold = lat["new_roadmap_2_frames_ms"]
    base = [(4.34, 58.2, "MobileNetV3-S", 0, 30, "middle"), (6.15, 62.3, "ResNet-18", -6, -16, "end"),
            (10.75, 62.3, "RepViT-M0.9", 6, -16, "start"), (28.98, 61.5, "DINOv2-S, image classifier", 8, 28, "start")]
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         text(L, 38, "Accuracy versus latency per decision", 26, weight="700"),
         text(L, 70, "416 decisions, five folds pooled, one A100. Up and to the left is better.", 18, MUTED)]
    for acc in range(50, 91, 10):
        s.append(f'<line x1="{L}" x2="{W - R}" y1="{y(acc):.1f}" y2="{y(acc):.1f}" stroke="{GRID}"/>')
        s.append(text(L - 12, y(acc) + 6, f"{acc}%", 18, MUTED, "end"))
    for ms, label in ((10, "10 ms"), (100, "100 ms"), (1000, "1 s"), (10000, "10 s"), (100000, "100 s")):
        s.append(f'<line x1="{x(ms):.1f}" x2="{x(ms):.1f}" y1="{T}" y2="{H - B}" stroke="{GRID}"/>')
        s.append(text(x(ms), H - B + 34, label, 18, MUTED, "middle"))
    s.append(text((L + W - R) / 2, H - 30, "Latency per decision (log scale)", 20, MUTED, "middle"))
    s.append(f'<text transform="translate(34 {(T + H - B) / 2:.0f}) rotate(-90)" font-size="20" fill="{MUTED}" text-anchor="middle">Accuracy</text>')
    s.append(f'<line x1="{L}" x2="{W - R}" y1="{y(FLOOR):.1f}" y2="{y(FLOOR):.1f}" stroke="{INK}" stroke-width="1.5" stroke-dasharray="7 6"/>')
    s.append(text(W - R - 6, y(FLOOR) + 24, "always advance, 62.3%", 18, INK, "end"))
    for ms, acc, label, dx, dy, anchor in base:
        s.append(f'<rect x="{x(ms) - 8:.1f}" y="{y(acc) - 8:.1f}" width="16" height="16" fill="{BASE}" stroke="#ffffff" stroke-width="2"/>')
        s.append(text(x(ms) + dx, y(acc) + dy, label, 18, MUTED, anchor))
    two = ours[1]
    s.append(f'<line x1="{x(two[0]):.1f}" x2="{x(cold):.1f}" y1="{y(two[1]):.1f}" y2="{y(two[1]):.1f}" stroke="{OURS}" stroke-width="2" stroke-dasharray="3 5"/>')
    s.append(f'<circle cx="{x(cold):.1f}" cy="{y(two[1]):.1f}" r="8" fill="#ffffff" stroke="{OURS}" stroke-width="2.5"/>')
    s.append(text(x(cold) + 14, y(two[1]) + 26, f"on a new roadmap, {cold:.0f} ms", 18, MUTED))
    s.append(f'<polyline points="{" ".join(f"{x(a):.1f},{y(b):.1f}" for a, b, _ in ours)}" fill="none" stroke="{OURS}" stroke-width="2"/>')
    for ms, acc, label in ours:
        big = label == "2 frames"
        s.append(f'<circle cx="{x(ms):.1f}" cy="{y(acc):.1f}" r="{12 if big else 9}" fill="{OURS}" stroke="#ffffff" stroke-width="2"/>')
    s.append(text(x(ours[0][0]) - 14, y(ours[0][1]) + 6, f"1 frame, {ours[0][1]:.1f}%", 18, MUTED, "end"))
    s.append(text(x(two[0]), y(two[1]) - 54, "Route-Heading, 2 frames", 22, INK, "middle", "700"))
    s.append(text(x(two[0]), y(two[1]) - 22, f"{two[1]:.1f}% at {two[0]:.0f} ms", 22, INK, "middle", "700"))
    s.append(text(x(ours[2][0]), y(ours[2][1]) + 32, "6 frames", 18, MUTED, "middle"))
    ax, ay = x(3500), y(82)
    s.append(f'<line x1="{x(3000):.1f}" x2="{x(4000):.1f}" y1="{ay:.1f}" y2="{ay:.1f}" stroke="{VLM}" stroke-width="3"/>')
    s.append(f'<path d="M{ax:.1f} {ay - 12:.1f} L{ax + 12:.1f} {ay:.1f} L{ax:.1f} {ay + 12:.1f} L{ax - 12:.1f} {ay:.1f} Z" fill="{VLM}" stroke="#ffffff" stroke-width="2"/>')
    s.append(text(ax, ay - 24, "GPT-6 Astra, 82% at 3 to 4 s", 20, INK, "middle"))
    ox, oy = x(60000), y(56)
    s.append(f'<path d="M{ox:.1f} {oy - 12:.1f} L{ox + 12:.1f} {oy:.1f} L{ox:.1f} {oy + 12:.1f} L{ox - 12:.1f} {oy:.1f} Z" fill="{VLM}" stroke="#ffffff" stroke-width="2"/>')
    s.append(text(ox + 16, oy + 34, "best open-weight VLM, 56% at about 1 min", 18, MUTED, "end"))
    lx, ly = L + 16, T + 22
    s.append(f'<circle cx="{lx}" cy="{ly}" r="8" fill="{OURS}"/>' + text(lx + 16, ly + 6, "route-heading pipeline (ours)", 18))
    s.append(f'<rect x="{lx - 7}" y="{ly + 22}" width="14" height="14" fill="{BASE}"/>' + text(lx + 16, ly + 36, "midpoint image classifiers (ours)", 18))
    s.append(f'<path d="M{lx} {ly + 50} L{lx + 10} {ly + 60} L{lx} {ly + 70} L{lx - 10} {ly + 60} Z" fill="{VLM}"/>' + text(lx + 16, ly + 66, "vision-language models (project brief)", 18))
    s.append("</svg>")
    OUT.write_text("\n".join(s))
    print("wrote", OUT.relative_to(REPO))
