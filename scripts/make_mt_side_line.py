"""Regenerates mt_side_headline_line.png (Table~\\ref{tab:ch7-mt-side}, Ch.7)
with significance markers added, matching the table's own paired-bootstrap
result exactly rather than recomputing it. Values and p-values below are
copied from tab:ch7-mt-side in chapters/chapter7.tex; do not edit one
without the other.

Usage: python scripts/make_mt_side_line.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "results/figures"
THESIS_IMG_DIR = REPO_ROOT / "thesis_overleaf/Public-Images"

NAVY = "#1F3864"
BRICK = "#A6353A"
GREEN = "#2E6B3E"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.alpha": 0.3,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

CONDITIONS = ["No bias", "ASR bias\nonly", "MT bias\nonly", "Both"]

MODELS = {
    "large-v3": {"values": [0.8511, 0.8579, 0.9036, 0.9154], "color": NAVY, "marker": "o"},
    "whisper-small": {"values": [0.8443, 0.8494, 0.9036, 0.9002], "color": BRICK, "marker": "s"},
    "whisper-base": {"values": [0.8460, 0.8426, 0.9205, 0.9154], "color": GREEN, "marker": "^"},
}

# Same significance pattern holds on all three models at each condition
# (Table 7.4's footnote): ASR-bias-only is not significant anywhere; MT-bias
# -only and Both are p<0.001 everywhere.
SIG_LABEL = {
    1: "n.s. on all 3 models\n(p=0.40-0.84)",
    2: "*** on all 3 models\n(p<0.001)",
    3: "*** on all 3 models\n(p<0.001)",
}


def main():
    fig, ax = plt.subplots(figsize=(9, 5.5))

    x = range(len(CONDITIONS))
    ax.axvspan(1.5, 3.3, color=GREEN, alpha=0.07, zorder=0)
    ax.annotate("MT-side bias active", xy=(2.4, 0.965), fontsize=11, style="italic",
                color=GREEN, ha="center")

    for name, spec in MODELS.items():
        ax.plot(x, spec["values"], marker=spec["marker"], color=spec["color"],
                 markersize=9, markerfacecolor="white", markeredgewidth=2,
                 linewidth=2, label=name)

    for i in (1, 2, 3):
        ax.annotate(SIG_LABEL[i], xy=(i, 0.812), fontsize=8.5, ha="center",
                     color="#555555")

    ax.set_xticks(list(x))
    ax.set_xticklabels(CONDITIONS)
    ax.set_ylabel("Grounded TermAcc")
    ax.set_ylim(0.80, 0.98)
    ax.set_xlim(-0.3, 3.3)
    ax.legend(title="Whisper scale", loc="upper left", fontsize=10, title_fontsize=10)

    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    THESIS_IMG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "mt_side_headline_line.png"
    fig.savefig(out)
    dest = THESIS_IMG_DIR / out.name
    fig.savefig(dest)
    plt.close(fig)
    print(f"wrote {out} and {dest}")


if __name__ == "__main__":
    main()
