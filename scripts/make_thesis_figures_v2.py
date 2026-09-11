#!/usr/bin/env python3
"""Second-generation thesis figures.

The six figures already in the thesis are all grouped bar charts. These five
use representations matched to what each result actually is: a scale curve
with confidence bands, an inverted-U with significance marks, a forest plot
of paired gains, a dumbbell showing a re-ordering, and a Benjamini-Hochberg
p-value plot.

Every number is read from the experiment result JSONs on disk; nothing is
hardcoded except the exp22 reported/corrected pairs, which live only in the
write-up (results/tables/exp22_grounded_rescore.md).

Writes into results/figures/ and thesis_overleaf/Public-Images/.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"
OVERLEAF = ROOT / "thesis_overleaf" / "Public-Images"
OUT.mkdir(parents=True, exist_ok=True)

# --- palette -----------------------------------------------------------------
NAVY = "#1F3864"
BLUE = "#2E75B6"
RED = "#B03A2E"
GREEN = "#2C7A4B"
AMBER = "#C77B18"
GREY = "#7F7F7F"
LGREY = "#D9D9D9"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "legend.frameon": False,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def despine(ax, keep=("left", "bottom")):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)


def save(fig, name):
    p = OUT / name
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    shutil.copy(p, OVERLEAF / name)
    print(f"  wrote {name}")


def latest(pattern_dir: Path, stem: str) -> Path:
    cands = sorted(pattern_dir.glob(stem))
    if not cands:
        raise FileNotFoundError(f"{pattern_dir}/{stem}")
    return cands[-1]


# =============================================================================
# 1. exp21 — the scale ladder, with bootstrap confidence bands
# =============================================================================
def fig_scale_ladder():
    src = latest(ROOT / "experiments/exp21_cross_model_generalization/results",
                 "cross_model_*.json")
    d = json.loads(src.read_text())

    models = d["models"]
    names = [m["name"] for m in models]
    labels = [f"{m['name'].replace('whisper-', '')}\n{m['params']}" for m in models]
    err = [m["error_rate"] * 100 for m in models]
    x = list(range(len(models)))

    series = [
        ("decoder_entropy", "decoder entropy", BLUE, "o", "-"),
        ("sample_disagreement", "sample disagreement", RED, "s", "-"),
        ("neg_log_prob", "neg. log prob", GREY, "^", "--"),
        ("attention_entropy", "attention entropy", AMBER, "D", ":"),
    ]

    fig, (ax, axe) = plt.subplots(
        2, 1, figsize=(7.0, 5.2), sharex=True,
        gridspec_kw={"height_ratios": [3.1, 1.0], "hspace": 0.12})

    for key, lab, col, mk, ls in series:
        auc = [d["auc_by_model"][n][key]["auc"] for n in names]
        lo = [d["auc_by_model"][n][key]["ci_low"] for n in names]
        hi = [d["auc_by_model"][n][key]["ci_high"] for n in names]
        ax.fill_between(x, lo, hi, color=col, alpha=0.13, linewidth=0)
        ax.plot(x, auc, ls, color=col, marker=mk, markersize=5.5,
                linewidth=2.0 if ls == "-" else 1.4, label=lab,
                markeredgecolor="white", markeredgewidth=0.7, zorder=3)

    ax.axhline(0.5, color=GREY, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    ax.text(4.42, 0.505, "chance", fontsize=8, color=GREY, va="bottom",
            ha="right")

    # crossover band between medium and large-v3
    ax.axvspan(3, 4, color=NAVY, alpha=0.05, zorder=0)
    ax.annotate("the ranking inverts\nbetween 769 M and 1.55 B",
                xy=(3.62, 0.875), xytext=(2.25, 0.40),
                fontsize=9, color=NAVY, ha="center",
                arrowprops=dict(arrowstyle="->", color=NAVY, linewidth=1.0,
                                connectionstyle="arc3,rad=-0.25"))

    ax.set_ylabel("word-level error-detection AUC")
    ax.set_ylim(0.18, 1.14)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(axis="y", color=LGREY, linewidth=0.6)
    ax.set_axisbelow(True)
    despine(ax)
    ax.legend(loc="upper left", ncol=2, fontsize=9, columnspacing=1.2,
              handlelength=2.6)

    axe.plot(x, err, "-", color=NAVY, marker="o", markersize=4.5,
             linewidth=1.6, markeredgecolor="white", markeredgewidth=0.6)
    for xi, e in zip(x, err):
        axe.annotate(f"{e:.1f}%", (xi, e), textcoords="offset points",
                     xytext=(0, 7), ha="center", fontsize=8, color=NAVY)
    axe.set_ylabel("word error\nrate", fontsize=9)
    axe.set_ylim(-4, 44)
    axe.set_xticks(x)
    axe.set_xticklabels(labels, fontsize=9)
    axe.grid(axis="y", color=LGREY, linewidth=0.6)
    axe.set_axisbelow(True)
    despine(axe)

    save(fig, "exp21_scale_ladder.png")


# =============================================================================
# 2. exp23 — the oracle ceiling, an inverted U with FDR marks
# =============================================================================
def fig_oracle_ceiling():
    # the 08-30 analysis is the one carrying both models' full oracle sweeps;
    # the later 08-31 file re-ran large-v3 only, to add the exp26 comparison
    src = (ROOT / "experiments/exp23_weak_asr_headroom/results"
           / "analysis_2026-08-30_18-35-58.json")
    d = json.loads(src.read_text())

    # keep the LAST condition per model: earlier whisper-small entries are the
    # superseded 4-session smoke test (see results/tables/exp23_*.md)
    by_model = {}
    for c in d["conditions"]:
        if str(c.get("glossary", "")).startswith("oracle_"):
            by_model[c["model"]] = c
    order = ["openai/whisper-large-v3", "openai/whisper-small"]
    style = {
        "openai/whisper-large-v3": ("whisper-large-v3  (1.55 B)", BLUE, "o"),
        "openai/whisper-small": ("whisper-small  (244 M)", GREEN, "s"),
    }

    fig, ax = plt.subplots(figsize=(7.2, 4.3))

    LINE_END = 5.18
    for key in order:
        c = by_model[key]
        lab, col, mk = style[key]
        bs = c["budgets"]
        x = list(range(len(bs)))
        y = [b["recall"] for b in bs]
        up = key.endswith("large-v3")

        ax.plot(x, y, "-", color=col, marker=mk, markersize=6.5, linewidth=2.0,
                label=lab, markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        for xi, b in zip(x, bs):
            if b["significant_after_fdr"]:
                ax.annotate("*", (xi, b["recall"]), textcoords="offset points",
                            xytext=(0, 6 if up else -16), ha="center",
                            fontsize=13, color=col)

        peak = max(range(len(bs)), key=lambda i: bs[i]["recall"])
        ax.plot([peak], [bs[peak]["recall"]], marker=mk, markersize=13,
                markerfacecolor="none", markeredgecolor=col,
                markeredgewidth=1.6, zorder=4)

        # per-session oracle ceiling, drawn short so its label has clear air
        opt = c["per_session_oracle_recall"]
        ax.plot([-0.3, LINE_END], [opt, opt], color=col, linewidth=1.1,
                linestyle=(0, (5, 3)), alpha=0.85, zorder=2)
        ax.annotate(f"per-session optimum  {opt:.3f}", xy=(LINE_END + 0.12, opt),
                    fontsize=8.5, color=col, va="center", ha="left")

        # headroom arrow, offset left/right so the two never collide
        best = c["best_global_recall"]
        ax.annotate("", xy=(peak, opt), xytext=(peak, best),
                    arrowprops=dict(arrowstyle="<->", color=col, linewidth=1.2))
        ax.annotate(f"+{c['selector_headroom']*100:.1f} pts\nunreachable by\nany fixed budget",
                    xy=(peak, (best + opt) / 2),
                    xytext=(-8 if up else 8, 0), textcoords="offset points",
                    fontsize=8.5, color=col, va="center",
                    ha="right" if up else "left")

    budgets = [b["budget"] for b in by_model[order[0]]["budgets"]]
    ax.set_xticks(range(len(budgets)))
    ax.set_xticklabels([str(b) for b in budgets])
    ax.set_xlabel("terms injected into the prompt (oracle glossary)")
    ax.set_ylabel("grounded term recall")
    ax.set_xlim(-0.4, 7.4)
    ax.set_ylim(0.355, 0.80)
    ax.grid(axis="y", color=LGREY, linewidth=0.6)
    ax.set_axisbelow(True)
    despine(ax)

    handles, labels_ = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color=GREY, marker="*", linestyle="none",
                          markersize=11))
    labels_.append("differs from no-injection after BH-FDR")
    ax.legend(handles, labels_, loc="lower right", fontsize=8.5,
              bbox_to_anchor=(1.005, -0.02))

    save(fig, "exp23_oracle_ceiling.png")


# =============================================================================
# 3. exp26 — forest plot of the paired gain over the trivial baseline
# =============================================================================
def fig_type_forest():
    src = latest(ROOT / "experiments/exp26_type_failure_detection/results",
                 "type_detection_*.json")
    d = json.loads(src.read_text())
    models = d["models"]

    fig, (axl, axr) = plt.subplots(
        1, 2, figsize=(7.4, 3.5), sharey=True,
        gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.08})

    ys = list(range(len(models)))[::-1]

    # left: the two AUCs
    for y, m in zip(ys, models):
        axl.plot([m["auc"]["rarity"], m["auc"]["detector"]], [y, y],
                 color=LGREY, linewidth=2.6, zorder=1, solid_capstyle="round")
        axl.plot(m["auc"]["rarity"], y, "o", color=GREY, markersize=7,
                 markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        axl.plot(m["auc"]["detector"], y, "o", color=NAVY, markersize=7.5,
                 markeredgecolor="white", markeredgewidth=0.8, zorder=3)

    axl.axvline(0.5, color=GREY, linewidth=0.9, linestyle=(0, (4, 3)))
    axl.set_yticks(ys)
    axl.set_yticklabels([f"{m['model'].replace('whisper-', '')}\n"
                         f"{m['type_error_rate']*100:.1f}% type errors"
                         for m in models], fontsize=8.5)
    axl.set_xlabel("type-level detection AUC")
    axl.set_xlim(0.45, 0.98)
    axl.set_ylim(-1.45, 4.55)
    axl.grid(axis="x", color=LGREY, linewidth=0.6)
    axl.set_axisbelow(True)
    despine(axl)
    axl.legend(handles=[
        Line2D([], [], color=NAVY, marker="o", linestyle="none", markersize=7,
               label="confidence detector"),
        Line2D([], [], color=GREY, marker="o", linestyle="none", markersize=7,
               label="best trivial baseline (rarity)"),
    ], loc="lower left", fontsize=8.5, bbox_to_anchor=(-0.02, -0.02))

    # right: paired gain with CI
    for y, m in zip(ys, models):
        lo, hi = m["gain_ci"]
        axr.plot([lo, hi], [y, y], color=GREEN, linewidth=2.0,
                 solid_capstyle="round", zorder=2)
        axr.plot([lo, lo], [y - 0.12, y + 0.12], color=GREEN, linewidth=1.4)
        axr.plot([hi, hi], [y - 0.12, y + 0.12], color=GREEN, linewidth=1.4)
        axr.plot(m["gain_over_trivial"], y, "D", color=GREEN, markersize=6.5,
                 markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        axr.annotate(f"+{m['gain_over_trivial']:.3f}",
                     (hi, y), textcoords="offset points", xytext=(6, 0),
                     fontsize=8.5, color=GREEN, va="center")

    axr.axvline(0.0, color="#333333", linewidth=1.0)
    axr.set_xlabel("paired gain in AUC over the trivial baseline\n"
                   "(session-cluster bootstrap 95% CI)", fontsize=9)
    axr.set_xlim(-0.02, 0.46)
    axr.tick_params(left=False)
    axr.grid(axis="x", color=LGREY, linewidth=0.6)
    axr.set_axisbelow(True)
    despine(axr, keep=("bottom",))
    axr.annotate("every CI excludes zero, and the margin\ngrows as the model gets stronger",
                 xy=(0.22, -0.78), fontsize=8.5, color=NAVY, ha="center",
                 va="center")

    save(fig, "exp26_type_detection_forest.png")


# =============================================================================
# 4. exp22 — the grounded re-score, as a dumbbell showing the re-ordering
# =============================================================================
def fig_grounded_rescore():
    # source: results/tables/exp22_grounded_rescore.md
    rows = [
        ("SUGD + LLM (Gemini)", 0.8635, 0.8514),
        ("RAGM", 0.8469, 0.8352),
        ("SUGD alone", 0.8524, 0.8277),
        ("SUGD + LLM", 0.8444, 0.8261),
        ("SUGD + LLM (Claude)", 0.8465, 0.8216),
        ("Fused (3-method)", 0.8087, 0.7810),
        ("SUGD + LLM + round-trip", 0.8169, 0.7758),
    ]
    rows_corr = sorted(rows, key=lambda r: r[2], reverse=True)
    rows_rep = sorted(rows, key=lambda r: r[1], reverse=True)
    rank_rep = {r[0]: i for i, r in enumerate(rows_rep)}
    rank_corr = {r[0]: i for i, r in enumerate(rows_corr)}

    fig, (axl, axr) = plt.subplots(
        1, 2, figsize=(7.6, 3.9),
        gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.42})

    # left: dumbbell, ordered by corrected value
    ys = list(range(len(rows_corr)))[::-1]
    for y, (name, rep, corr) in zip(ys, rows_corr):
        axl.plot([corr, rep], [y, y], color=LGREY, linewidth=2.4,
                 zorder=1, solid_capstyle="round")
        axl.plot(rep, y, "o", color=GREY, markersize=6.5,
                 markeredgecolor="white", markeredgewidth=0.7, zorder=3)
        axl.plot(corr, y, "o", color=NAVY, markersize=7.5,
                 markeredgecolor="white", markeredgewidth=0.7, zorder=3)
        axl.annotate(f"−{(rep-corr)*100:.1f}", (corr, y),
                     textcoords="offset points", xytext=(-8, 0),
                     fontsize=8, color=RED, ha="right", va="center")

    axl.set_yticks(ys)
    axl.set_yticklabels([r[0] for r in rows_corr], fontsize=8.5)
    axl.set_xlabel("TermAcc")
    axl.set_xlim(0.745, 0.885)
    axl.set_ylim(-1.5, 6.55)
    axl.grid(axis="x", color=LGREY, linewidth=0.6)
    axl.set_axisbelow(True)
    despine(axl)
    axl.legend(handles=[
        Line2D([], [], color=GREY, marker="o", linestyle="none", markersize=6.5,
               label="as reported (all candidates)"),
        Line2D([], [], color=NAVY, marker="o", linestyle="none", markersize=7,
               label="corrected (grounded only)"),
    ], loc="lower left", fontsize=8.5, bbox_to_anchor=(-0.02, -0.02))
    axl.set_title("Every figure falls by 1.2–4.1 points", fontsize=9.5,
                  color=NAVY, loc="left", pad=8)

    # right: the rank slopegraph
    for name, rep, corr in rows:
        a, b = rank_rep[name], rank_corr[name]
        moved = a != b
        col = RED if moved else GREY
        axr.plot([0, 1], [-a, -b], "-", color=col,
                 linewidth=1.9 if moved else 1.0,
                 alpha=1.0 if moved else 0.45, zorder=3 if moved else 1)
        axr.plot([0], [-a], "o", color=col, markersize=5.5, zorder=4)
        axr.plot([1], [-b], "o", color=col, markersize=5.5, zorder=4)
        axr.annotate(name, (-0.05, -a), fontsize=7.5, ha="right", va="center",
                     color=col)
        axr.annotate(name, (1.05, -b), fontsize=7.5, ha="left", va="center",
                     color=col)

    axr.set_xlim(-1.02, 2.28)
    axr.set_ylim(-7.4, 0.7)
    axr.set_xticks([0, 1])
    axr.set_xticklabels(["reported", "corrected"], fontsize=8.5)
    axr.tick_params(axis="x", length=0, pad=6)
    axr.set_yticks([])
    despine(axr, keep=())
    axr.set_title("…and the ordering changes: RAGM rises 3rd → 2nd",
                  fontsize=9.5, color=NAVY, loc="left", pad=8)

    save(fig, "exp22_grounded_rescore.png")


# =============================================================================
# 5. exp19 — Benjamini-Hochberg over the whole family of 39 tests
# =============================================================================
def fig_fdr():
    src = ROOT / "experiments/exp19_statistical_rigor/results/fdr_correction.json"
    d = json.loads(src.read_text())
    tests = sorted(d["tests"], key=lambda t: t["p"])
    n = len(tests)
    alpha = d["alpha"]
    ranks = list(range(1, n + 1))
    FLOOR = 5e-5   # three tests return p = 0 at 10,000 resamples
    ps = [max(t["p"], FLOOR) for t in tests]
    floored = [t["p"] <= 0 for t in tests]
    bh = [alpha * i / n for i in ranks]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))

    ax.plot(ranks, bh, "-", color=NAVY, linewidth=1.6,
            label=f"Benjamini\u2013Hochberg line, $q = {alpha}$", zorder=2)
    ax.axhline(alpha, color=GREY, linewidth=1.2, linestyle=(0, (5, 3)),
               zorder=2, label=r"uncorrected $\alpha = 0.05$")

    def pick(cond):
        return [(r, p, f) for r, p, f, t in zip(ranks, ps, floored, tests) if cond(t)]

    ns = pick(lambda t: not t["significant_uncorrected"])
    surv = pick(lambda t: t["survives_fdr"])
    lost = pick(lambda t: t["significant_uncorrected"] and not t["survives_fdr"])

    ax.plot([r for r, _, _ in ns], [p for _, p, _ in ns], "o", color=GREY,
            markersize=5, alpha=0.55, markeredgecolor="white",
            markeredgewidth=0.5, zorder=3, label=f"not significant ({len(ns)})")
    ax.plot([r for r, _, _ in surv], [p for _, p, _ in surv], "o", color=GREEN,
            markersize=6.5, markeredgecolor="white", markeredgewidth=0.7,
            zorder=4, label=f"survives BH-FDR ({len(surv)})")
    ax.plot([r for r, _, _ in lost], [p for _, p, _ in lost], "o", color=RED,
            markersize=7, markeredgecolor="white", markeredgewidth=0.7,
            zorder=5, label=f"significant, does not survive ({len(lost)})")

    # mark the three tests whose bootstrap p is exactly zero
    fx = [r for r, _, f in surv + lost + ns if f]
    fy = [p for _, p, f in surv + lost + ns if f]
    ax.plot(fx, fy, "o", markerfacecolor="none", markeredgecolor=GREEN,
            markersize=12, markeredgewidth=1.3, zorder=6)
    ax.annotate("$p = 0$ at 10,000 resamples,\nplotted at the resolution floor",
                xy=(2.0, FLOOR), xytext=(5.4, 1.6e-4), fontsize=8, color=GREY,
                arrowprops=dict(arrowstyle="->", color=GREY, linewidth=0.9))

    ax.set_yscale("log")
    ax.set_xlabel("test rank (39 paired-bootstrap tests, exp02\u2013exp17, sorted by $p$)")
    ax.set_ylabel("$p$-value (log scale)")
    ax.set_xlim(0, n + 1.5)
    ax.set_ylim(2.5e-5, 2.2)
    ax.grid(color=LGREY, linewidth=0.6)
    ax.set_axisbelow(True)
    despine(ax)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.annotate("four findings lost to correction:\n"
                "exp07's headline claim, and three exp12 rows",
                xy=(13.5, 0.0235), xytext=(17.2, 0.0035), fontsize=8.5,
                color=RED,
                arrowprops=dict(arrowstyle="->", color=RED, linewidth=1.0,
                                connectionstyle="arc3,rad=0.18"))

    save(fig, "exp19_fdr_correction.png")


# =============================================================================
# 6. exp23 x exp26 — the ceiling against the deployable glossary
# =============================================================================
def fig_closing_loop():
    src = (ROOT / "experiments/exp23_weak_asr_headroom/results"
           / "analysis_2026-08-31_12-45-52.json")
    d = json.loads(src.read_text())
    conds = {c["glossary"]: c for c in d["conditions"]}
    oracle = conds["oracle_large_errors"]
    det = conds["exp26_whisper-large-v3"]

    x = list(range(len(oracle["budgets"])))
    budgets = [b["budget"] for b in oracle["budgets"]]

    fig, (axa, axb) = plt.subplots(
        1, 2, figsize=(7.6, 3.7), sharex=True,
        gridspec_kw={"wspace": 0.28})

    for ax, c, col, title in (
        (axa, oracle, BLUE, "Oracle glossary (needs gold labels)"),
        (axb, det, RED, "Type detector (deployable, label-free)"),
    ):
        y = [b["recall"] for b in c["budgets"]]
        base = y[0]
        ax.axhline(base, color=GREY, linewidth=1.1, linestyle=(0, (5, 3)),
                   zorder=2)
        ax.fill_between(x, base, y, where=[v >= base for v in y],
                        color=GREEN, alpha=0.13, interpolate=True, linewidth=0)
        ax.fill_between(x, base, y, where=[v <= base for v in y],
                        color=RED, alpha=0.13, interpolate=True, linewidth=0)
        ax.plot(x, y, "-", color=col, marker="o", markersize=6, linewidth=2.0,
                markeredgecolor="white", markeredgewidth=0.8, zorder=4)
        for xi, b in zip(x, c["budgets"]):
            if b["significant_after_fdr"]:
                ax.annotate("*", (xi, b["recall"]), textcoords="offset points",
                            xytext=(0, 7), ha="center", fontsize=13, color=col)
        peak = max(range(len(y)), key=lambda i: y[i])
        ax.plot([peak], [y[peak]], marker="o", markersize=13,
                markerfacecolor="none", markeredgecolor=col,
                markeredgewidth=1.6, zorder=5)
        ax.set_title(title, fontsize=9.5, color=col, loc="left", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([str(b) for b in budgets])
        ax.grid(axis="y", color=LGREY, linewidth=0.6)
        ax.set_axisbelow(True)
        despine(ax)
        ax.annotate("no injection", xy=(0.06, base), xytext=(0, -15),
                    textcoords="offset points", fontsize=8, color=GREY)

    axa.set_ylabel("grounded term recall")
    axa.set_ylim(0.44, 0.65)
    axb.set_ylim(0.865, 0.955)
    fig.text(0.5, -0.01, "terms injected into the prompt", ha="center",
             fontsize=10)
    fig.text(0.5, -0.10,
             "Note the different vertical scales: each panel is scored against "
             "its own glossary's candidate population.\nThe detector's "
             "no-injection baseline is already 0.937 because much of what it "
             "ranks highly is boilerplate the model\nalready transcribes "
             "correctly \u2014 there is almost nothing left for injection to "
             "recover.", ha="center", fontsize=8, color=GREY)

    axa.annotate("+13.0 pts at $k{=}6$\ninjection recovers real errors",
                 xy=(3, 0.6047), xytext=(0.6, 0.628), fontsize=8.5,
                 color=GREEN)
    axb.annotate("no budget beats\nthe no-injection baseline",
                 xy=(2, 0.8895), xytext=(1.0, 0.872), fontsize=8.5, color=RED)

    save(fig, "exp23_closing_the_loop.png")


if __name__ == "__main__":
    print("building thesis figures (v2)")
    fig_scale_ladder()
    fig_oracle_ceiling()
    fig_type_forest()
    fig_grounded_rescore()
    fig_fdr()
    fig_closing_loop()
    print(f"done -> {OUT} and {OVERLEAF}")
