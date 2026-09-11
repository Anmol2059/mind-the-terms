#!/usr/bin/env python3
"""The headroom chart: logit-bias ASR-side gain vs baseline accuracy on the
proposed terms, across three model scales. This is the deck's hero chart —
built specifically for the presentation, same palette as make_thesis_
figures_v2.py so it drops into the same deck cleanly.

Data sources:
  large-v3: results/tables/exp12_asr_side_push_check.md (original run)
  base/small: experiments/exp12_asr_side_push_check/results/asr_side_whisper-{base,small}_fused_sugd_llm_*.json
    (overnight run, 2026-08-31/09-01)
"""
import json
import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path("/mnt/thau08a/aguragain/TFM")
OUT = ROOT / "results/figures/headroom_effect.png"

NAVY = "#1F3864"
BLUE = "#2E75B6"
RED = "#B03A2E"
GREEN = "#2C7A4B"
GREY = "#7F7F7F"
LGREY = "#D9D9D9"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 11,
    "axes.edgecolor": "#444444", "axes.linewidth": 0.8,
    "xtick.color": "#333333", "ytick.color": "#333333",
    "legend.frameon": False, "figure.dpi": 200, "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

points = [
    {"label": "large-v3 (1.55B)", "x": 0.9569, "y": -0.0066, "ci": None,
     "p": 0.6268, "sig": False, "labelpos": (18, -22), "ha": "left", "va": "top"},
]
label_pos = {
    "small": ("small (244M)", (26, -20), "left", "top"),
    "base": ("base (74M)", (-16, 0), "right", "center"),
}
for tag in ("small", "base"):
    disp, lp, ha, va = label_pos[tag]
    f = sorted(glob.glob(str(ROOT / f"experiments/exp12_asr_side_push_check/results/asr_side_whisper-{tag}_fused_sugd_llm_*.json")))[-1]
    d = json.loads(Path(f).read_text())
    v = d["arms"]["logit"]
    points.append({"label": disp, "x": d["baseline_accuracy_on_candidates"],
                   "y": v["delta"], "ci": v["ci"], "p": v["p"], "sig": v["p"] < 0.05,
                   "labelpos": lp, "ha": ha, "va": va})

points.sort(key=lambda p: p["x"])

fig, ax = plt.subplots(figsize=(7.6, 4.6))

xs = [p["x"] for p in points]
ys = [p["y"] for p in points]
ax.plot(xs, ys, "-", color=NAVY, linewidth=1.8, zorder=2, alpha=0.55)
ax.axhline(0, color="#333333", linewidth=1.0, zorder=1)

for p in points:
    col = GREEN if p["sig"] else GREY
    if p["ci"]:
        lo, hi = p["ci"]
        ax.plot([p["x"], p["x"]], [lo, hi], color=col, linewidth=2.2, zorder=3)
        ax.plot([p["x"] - 0.006, p["x"] + 0.006], [lo, lo], color=col, linewidth=1.6)
        ax.plot([p["x"] - 0.006, p["x"] + 0.006], [hi, hi], color=col, linewidth=1.6)
    ax.plot(p["x"], p["y"], "o", color=col, markersize=13,
            markeredgecolor="white", markeredgewidth=1.4, zorder=4)
    star = "significant" if p["sig"] else "n.s."
    p_str = f"p={p['p']:.4f}" if p["p"] < 1 else "n.s."
    ax.annotate(f"{p['label']}\nΔ={p['y']:+.4f}  ({p_str}, {star})",
               xy=(p["x"], p["y"]), xytext=p["labelpos"],
               textcoords="offset points", ha=p["ha"], va=p["va"], fontsize=10,
               color=col, fontweight="bold" if p["sig"] else "normal")

ax.annotate("weaker ASR  =  more headroom  =  bigger gain", xy=(0.905, 0.078),
           fontsize=10.5, color=NAVY, ha="center", style="italic")
ax.annotate("", xy=(0.855, 0.073), xytext=(0.955, 0.073),
           arrowprops=dict(arrowstyle="->", color=NAVY, linewidth=1.3))

ax.set_xlabel("baseline ASR accuracy on the proposed terms  (before any injection)")
ax.set_ylabel("effect of logit biasing on term accuracy")
ax.invert_xaxis()
ax.set_xlim(0.978, 0.825)
ax.set_ylim(-0.03, 0.082)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.grid(axis="y", color=LGREY, linewidth=0.6)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)

fig.savefig(OUT, facecolor="white")
print("wrote", OUT)
