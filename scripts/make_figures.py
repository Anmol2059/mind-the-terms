"""Publication-quality figures for thesis Ch.7 real results.

Conventions matched to what an ICASSP/journal reviewer expects: serif
font, muted academic color palette, value labels on bars, asterisks for
statistical significance (paired bootstrap vs. the exp01 baseline,
already computed by the experiment scripts), no chart-junk (no 3D, no
unnecessary gridlines, no default matplotlib blue/orange).

Outputs to results/figures/*.png (300 DPI) and copies into
thesis_overleaf/Public-Images/ for direct \\includegraphics use.

Usage
-----
    python scripts/make_figures.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
FIG_DIR = REPO_ROOT / "results/figures"
THESIS_IMG_DIR = REPO_ROOT / "thesis_overleaf/Public-Images"

# Muted, colorblind-safe academic palette.
COLOR_MAIN = "#4C72B0"
COLOR_BASELINE = "#8C8C8C"
COLOR_HIGHLIGHT = "#55A868"
COLOR_WARN = "#C44E52"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.alpha": 0.3,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def sig_marker(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def wilson_ci(hits: int, total: int, z: float = 1.96):
    """95% Wilson score interval for a proportion. Used wherever a bar is an
    occurrence-counted rate (hits/total) rather than a mean of independent
    draws, so a normal-approximation CI would misbehave near 0 or 1."""
    if total == 0:
        return (0.0, 0.0)
    phat = hits / total
    denom = 1 + z * z / total
    center = (phat + z * z / (2 * total)) / denom
    margin = z * ((phat * (1 - phat) / total + z * z / (4 * total * total)) ** 0.5) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def two_proportion_p(hits1: int, total1: int, hits2: int, total2: int) -> float:
    """Two-sided p-value for a two-proportion z-test."""
    from scipy.stats import norm

    p1, p2 = hits1 / total1, hits2 / total2
    pooled = (hits1 + hits2) / (total1 + total2)
    se = (pooled * (1 - pooled) * (1 / total1 + 1 / total2)) ** 0.5
    if se == 0:
        return 1.0
    z = (p1 - p2) / se
    return 2 * (1 - norm.cdf(abs(z)))


def annotate_bars(ax, bars, values, fmt="{:.3f}"):
    for bar, v in zip(bars, values):
        ax.annotate(fmt.format(v), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     ha="center", va="bottom", fontsize=9)


def _latest_exp02_result(condition: str) -> dict:
    """Most recent scored result for a discovery condition (sugd/fused were
    rescored after the SUGD truncation-bug fix; tfidf/llm_proposal weren't).

    The glob must not match a longer condition name that happens to start
    with this one, e.g. condition="fused" must not pick up
    "fused_sugd_tfidf_*.json" (a different, two-method condition) just
    because it sorts after the real "fused_*.json" files. Every real
    result file's name is "{condition}_{timestamp}.json" with the
    timestamp starting "20...", so requiring that next character pins the
    match to the exact condition.
    """
    files = sorted((REPO_ROOT / "experiments/exp02_discovery_fusion/results").glob(f"{condition}_2*.json"))
    return json.loads(files[-1].read_text())


def fig_exp02_discovery():
    conditions = ["SUGD\nalone", "TF-IDF\nalone", "LLM proposal\nalone", "Fused\n(this thesis)"]
    files = ["sugd", "tfidf", "llm_proposal", "fused"]
    data = [_latest_exp02_result(f) for f in files]

    term_acc = [d["term_acc"] for d in data]
    kiwi = [d["comet_kiwi"] for d in data]
    p_values = [d["vs_baseline_comet_kiwi"]["p_value"] for d in data]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    colors = [COLOR_HIGHLIGHT, COLOR_MAIN, COLOR_MAIN, COLOR_MAIN]  # highlight the best (SUGD-alone, post truncation-fix)
    bars0 = axes[0].bar(conditions, term_acc, color=colors, edgecolor="black", linewidth=0.6)
    axes[0].set_ylabel("TermAcc")
    axes[0].set_title("(a) TermAcc on each condition's own\ndiscovered glossary")
    axes[0].set_ylim(0, 1.0)
    annotate_bars(axes[0], bars0, term_acc)

    bars1 = axes[1].bar(conditions, kiwi, color=colors, edgecolor="black", linewidth=0.6)
    axes[1].axhline(0.531, color=COLOR_BASELINE, linestyle="--", linewidth=1.2, label="Baseline (no injection), 0.531")
    axes[1].set_ylabel("COMET-Kiwi")
    axes[1].set_title("(b) Translation quality vs. baseline")
    axes[1].set_ylim(0.45, 0.55)
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].tick_params(axis="x", labelsize=9)
    for bar, v, p in zip(bars1, kiwi, p_values):
        axes[1].annotate(f"{v:.3f}\n{sig_marker(p)}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                          ha="center", va="bottom", fontsize=8)

    fig.suptitle("Discovery method comparison (126 sessions; injection held fixed at prompt-based biasing)", fontsize=12, y=1.03)
    fig.tight_layout()
    out = FIG_DIR / "exp02_discovery_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_exp03_ranking():
    conditions = ["Unranked\n(fusion order)", "ASR-side\n(WER proxy)"]
    files = ["unranked", "wer"]
    data = [json.loads(sorted((REPO_ROOT / "experiments/exp03_ranking/results").glob(f"{f}_*.json"))[-1].read_text()) for f in files]

    comet_delta_files = sorted((REPO_ROOT / "experiments/exp03_ranking/results").glob("comet_delta_*.json"))
    if comet_delta_files:
        conditions.append("COMET-Kiwi delta\n(this thesis)")
        data.append(json.loads(comet_delta_files[-1].read_text()))

    term_acc = [d["term_acc"] for d in data]
    kiwi = [d["comet_kiwi"] for d in data]
    p_values = [d["vs_baseline_comet_kiwi"]["p_value"] for d in data]
    colors = [COLOR_MAIN, COLOR_WARN] + ([COLOR_HIGHLIGHT] if len(data) > 2 else [])

    fig_width = 8 if len(data) <= 2 else 10.5
    fig, axes = plt.subplots(1, 2, figsize=(fig_width, 4))
    bars0 = axes[0].bar(conditions, term_acc, color=colors, edgecolor="black", linewidth=0.6)
    axes[0].set_ylabel("TermAcc")
    axes[0].set_title("(a) Term accuracy (TermAcc)")
    axes[0].set_ylim(0, 1.0)
    axes[0].tick_params(axis="x", labelsize=9)
    annotate_bars(axes[0], bars0, term_acc)

    bars1 = axes[1].bar(conditions, kiwi, color=colors, edgecolor="black", linewidth=0.6)
    axes[1].axhline(0.531, color=COLOR_BASELINE, linestyle="--", linewidth=1.2, label="Baseline, 0.531")
    axes[1].set_ylabel("COMET-Kiwi")
    axes[1].set_title("(b) Translation quality vs. baseline")
    axes[1].set_ylim(0.45, 0.55)
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].tick_params(axis="x", labelsize=9)
    for bar, v, p in zip(bars1, kiwi, p_values):
        axes[1].annotate(f"{v:.3f}\n{sig_marker(p)}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                          ha="center", va="bottom", fontsize=8)

    fig.suptitle("Ranking method comparison (fused glossary discovery and prompt-based term injection held fixed)", fontsize=12, y=1.03)
    fig.tight_layout()
    out = FIG_DIR / "exp03_ranking_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_exp04_injection():
    import collections

    logit_files = sorted((REPO_ROOT / "experiments/exp04_injection_ablation/results").glob("logit_only_fixed_*.json"))
    if not logit_files:
        return None
    logit = json.loads(logit_files[-1].read_text())

    dynamic_files = sorted((REPO_ROOT / "experiments/exp04_injection_ablation/results").glob("dynamic_tau0.01_beta100.0_*.json"))
    dynamic = json.loads(dynamic_files[-1].read_text()) if dynamic_files else None

    fused = _latest_exp02_result("fused")
    baseline = [json.loads(l) for l in (REPO_ROOT / "experiments/exp01_baseline/results/per_utterance_2026-08-23_09-20-39.jsonl").open()]
    baseline_by_id = {b["source_text_id"]: b for b in baseline}

    def max_repeated_ngram(text, n=3):
        words = text.lower().split()
        if len(words) < n:
            return 0
        counts = collections.Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
        return counts.most_common(1)[0][1] if counts else 0

    degenerate_ids = {u["source_text_id"] for u in logit["per_utterance"] if max_repeated_ngram(u["mt_output"]) >= 10}
    clean = [u for u in logit["per_utterance"] if u["source_text_id"] not in degenerate_ids]
    refs = [baseline_by_id[u["source_text_id"]]["reference_normalized"] for u in clean]
    hyps = [u["mt_output"] for u in clean]

    from methods.eval.bleu_chrf import corpus_bleu

    clean_bleu = corpus_bleu(refs, hyps, normalize=False)

    n_logit_clean = len(clean)
    n_logit_degen = len(degenerate_ids)
    labels = ["No injection\n(baseline)", "Prompt-only\nfixed", "Logit-only fixed\n(all 126)", f"Logit-only fixed\n({n_logit_clean}, degenerate excl.)"]
    bleu_vals = [16.67, fused["bleu"], logit["bleu"], clean_bleu]
    colors = [COLOR_BASELINE, COLOR_MAIN, COLOR_WARN, COLOR_HIGHLIGHT]
    # COMET-Kiwi significance vs. baseline (Table 7.2), shown as a secondary
    # annotation: this chart's own axis is BLEU, so these marks are labelled
    # explicitly rather than presented as if they tested BLEU itself.
    kiwi_sig = [None, sig_marker(fused["vs_baseline_comet_kiwi"]["p_value"]),
                sig_marker(logit["vs_baseline_comet_kiwi"]["p_value"]), None]
    title = (f"Uniform Logit Biasing Degenerates on {n_logit_degen}/126 Sessions ({100*n_logit_degen/126:.1f}%)\n"
             f"Excluding them recovers BLEU to match prompt-only injection")

    if dynamic is not None:
        dyn_degenerate_ids = {u["source_text_id"] for u in dynamic["per_utterance"] if max_repeated_ngram(u["mt_output"]) >= 10}
        dyn_clean = [u for u in dynamic["per_utterance"] if u["source_text_id"] not in dyn_degenerate_ids]
        dyn_refs = [baseline_by_id[u["source_text_id"]]["reference_normalized"] for u in dyn_clean]
        dyn_hyps = [u["mt_output"] for u in dyn_clean]
        dyn_clean_bleu = corpus_bleu(dyn_refs, dyn_hyps, normalize=False)
        n_dyn_clean = len(dyn_clean)
        n_dyn_degen = len(dyn_degenerate_ids)
        labels += ["Dynamic policy\n(all 126)", f"Dynamic policy\n({n_dyn_clean}, degenerate excl.)"]
        bleu_vals += [dynamic["bleu"], dyn_clean_bleu]
        colors += [COLOR_MAIN, COLOR_HIGHLIGHT]
        kiwi_sig += [sig_marker(dynamic["vs_baseline_comet_kiwi"]["p_value"]), None]
        title = (f"Dynamic Policy Degenerates on Fewer Sessions ({n_dyn_degen}/126, "
                 f"{100*n_dyn_degen/126:.1f}%) Than Uniform Logit Biasing ({n_logit_degen}/126, {100*n_logit_degen/126:.1f}%)")

    fig, ax = plt.subplots(figsize=(11, 4.8) if dynamic is not None else (8, 4.8))
    bars = ax.bar(labels, bleu_vals, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_ylabel("BLEU")
    ax.set_title(title + "\n(gray tags: COMET-Kiwi significance vs. baseline, Table 7.2, not a test on BLEU itself)", fontsize=10.5)
    ax.tick_params(axis="x", labelsize=9)
    annotate_bars(ax, bars, bleu_vals, fmt="{:.2f}")
    for bar, v, s in zip(bars, bleu_vals, kiwi_sig):
        if s is None:
            continue
        ax.annotate(f"Kiwi: {s}", (bar.get_x() + bar.get_width() / 2, bar.get_height() - 1.1),
                     ha="center", va="top", fontsize=7.5, color="#555555")
    fig.tight_layout()
    out = FIG_DIR / "exp04_injection_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_finetune_comparison():
    d = json.loads(sorted((REPO_ROOT / "experiments/exp_finetune_baseline/results").glob("lora_vs_baseline_*.json"))[-1].read_text())
    labels = ["Baseline\n(no adaptation)", "LoRA fine-tuned\n(7 min audio, 42s train)"]
    kiwi = [d["baseline"]["comet_kiwi"], d["lora_finetuned"]["comet_kiwi"]]
    p = d["lora_vs_baseline_significance"]["p_value"]

    fig, ax = plt.subplots(figsize=(4.5, 4))
    bars = ax.bar(labels, kiwi, color=[COLOR_BASELINE, COLOR_MAIN], edgecolor="black", linewidth=0.6, width=0.55)
    ax.set_ylabel("COMET-Kiwi")
    ax.set_ylim(0.40, 0.55)
    ax.set_title(f"Fine-Tuning at Small Data Scale\n(106-pair held-out eval, {sig_marker(p)})")
    annotate_bars(ax, bars, kiwi)
    fig.tight_layout()
    out = FIG_DIR / "finetune_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_cross_domain():
    pairs = {json.loads(l)["source_text_id"]: json.loads(l) for l in (REPO_ROOT / "data/eval_subset/es_en_pairs.jsonl").open()}
    fused = _latest_exp02_result("fused")

    import collections
    by_domain = collections.defaultdict(lambda: [0, 0])
    domain_n = collections.Counter()
    for sid, p in pairs.items():
        for dom in (p.get("topic_domain") or ["unknown"]):
            domain_n[dom] += 1
    for u in fused["per_utterance"]:
        sid = u["source_text_id"]
        for dom in (pairs[sid].get("topic_domain") or ["unknown"]):
            by_domain[dom][0] += u["term_hits"]
            by_domain[dom][1] += u["term_total"]

    items = sorted(by_domain.items(), key=lambda x: -x[1][1])
    labels = [f"{d}\n(n={domain_n[d]})" for d, _ in items]
    values = [h / t if t else 0 for d, (h, t) in items]
    cis = [wilson_ci(h, t) for d, (h, t) in items]
    err_low = [v - lo for v, (lo, hi) in zip(values, cis)]
    err_high = [hi - v for v, (lo, hi) in zip(values, cis)]

    fig, ax = plt.subplots(figsize=(8, 4.3))
    bars = ax.bar(labels, values, color=COLOR_MAIN, edgecolor="black", linewidth=0.6,
                   yerr=[err_low, err_high], capsize=4,
                   error_kw={"elinewidth": 1.2, "ecolor": "#333333"})
    ax.set_ylabel("TermAcc")
    ax.set_ylim(0, 1.0)
    ax.set_title("TermAcc by EPIC v2.0 Topic Domain (fused discovery, no per-domain training)\nerror bars: 95% Wilson interval on occurrence-counted TermAcc")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=8)
    for bar, v, (lo, hi) in zip(bars, values, cis):
        ax.annotate(f"{v:.3f}", (bar.get_x() + bar.get_width() / 2, hi),
                     ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    out = FIG_DIR / "cross_domain_generalization.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_fusion_vs_sugd_dynamic():
    sugd_files = sorted((REPO_ROOT / "experiments/exp04_injection_ablation/results").glob("dynamic_sugd_tau0.01_beta100.0_*.json"))
    fused_files = sorted((REPO_ROOT / "experiments/exp04_injection_ablation/results").glob("dynamic_tau0.01_beta100.0_*.json"))
    if not sugd_files or not fused_files:
        return None
    sugd = json.loads(sugd_files[-1].read_text())
    fused = json.loads(fused_files[-1].read_text())

    conditions = ["SUGD alone", "Fused\n(this thesis)"]
    term_acc = [sugd["term_acc"], fused["term_acc"]]
    kiwi = [sugd["comet_kiwi"], fused["comet_kiwi"]]
    p_values = [sugd["vs_baseline_comet_kiwi"]["p_value"], fused["vs_baseline_comet_kiwi"]["p_value"]]
    colors = [COLOR_HIGHLIGHT, COLOR_MAIN]

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4))

    bars0 = axes[0].bar(conditions, term_acc, color=colors, edgecolor="black", linewidth=0.6)
    axes[0].set_ylabel("TermAcc")
    axes[0].set_title("(a) TermAcc, same ranking +\ndynamic-injection pipeline")
    axes[0].set_ylim(0, 1.0)
    annotate_bars(axes[0], bars0, term_acc)

    bars1 = axes[1].bar(conditions, kiwi, color=colors, edgecolor="black", linewidth=0.6)
    axes[1].axhline(0.531, color=COLOR_BASELINE, linestyle="--", linewidth=1.2, label="Baseline (no injection), 0.531")
    axes[1].set_ylabel("COMET-Kiwi")
    axes[1].set_title("(b) Translation quality vs. baseline")
    axes[1].set_ylim(0.45, 0.55)
    axes[1].legend(fontsize=8, loc="lower right")
    for bar, v, p in zip(bars1, kiwi, p_values):
        axes[1].annotate(f"{v:.3f}\n{sig_marker(p)}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                          ha="center", va="bottom", fontsize=8)

    fig.suptitle("Discovery glossary: SUGD alone vs. Fused (3-method) under the ranking + dynamic-injection pipeline", fontsize=11, y=1.03)
    fig.tight_layout()
    out = FIG_DIR / "fusion_vs_sugd_dynamic.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_sugd_llm_dynamic():
    sugd_files = sorted((REPO_ROOT / "experiments/exp04_injection_ablation/results").glob("dynamic_sugd_tau0.01_beta100.0_*.json"))
    fused_files = sorted((REPO_ROOT / "experiments/exp04_injection_ablation/results").glob("dynamic_tau0.01_beta100.0_*.json"))
    sugd_llm_files = sorted((REPO_ROOT / "experiments/exp04_injection_ablation/results").glob("dynamic_fused_sugd_llm_tau0.01_beta100.0_*.json"))
    if not sugd_files or not fused_files or not sugd_llm_files:
        return None
    sugd = json.loads(sugd_files[-1].read_text())
    fused = json.loads(fused_files[-1].read_text())
    sugd_llm = json.loads(sugd_llm_files[-1].read_text())

    conditions = ["SUGD alone", "Fused\n(3-method)", "SUGD+LLM\n(2-method)"]
    term_acc = [sugd["term_acc"], fused["term_acc"], sugd_llm["term_acc"]]
    kiwi = [sugd["comet_kiwi"], fused["comet_kiwi"], sugd_llm["comet_kiwi"]]
    p_values = [sugd["vs_baseline_comet_kiwi"]["p_value"], fused["vs_baseline_comet_kiwi"]["p_value"],
                sugd_llm["vs_baseline_comet_kiwi"]["p_value"]]
    colors = [COLOR_MAIN, COLOR_BASELINE, COLOR_HIGHLIGHT]

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4))

    bars0 = axes[0].bar(conditions, term_acc, color=colors, edgecolor="black", linewidth=0.6)
    axes[0].set_ylabel("TermAcc")
    axes[0].set_title("(a) TermAcc, same ranking +\ndynamic-injection pipeline")
    axes[0].set_ylim(0, 1.0)
    annotate_bars(axes[0], bars0, term_acc)

    bars1 = axes[1].bar(conditions, kiwi, color=colors, edgecolor="black", linewidth=0.6)
    axes[1].axhline(0.531, color=COLOR_BASELINE, linestyle="--", linewidth=1.2, label="Baseline (no injection), 0.531")
    axes[1].set_ylabel("COMET-Kiwi")
    axes[1].set_title("(b) Translation quality vs. baseline")
    axes[1].set_ylim(0.45, 0.55)
    axes[1].legend(fontsize=8, loc="lower right")
    for bar, v, p in zip(bars1, kiwi, p_values):
        axes[1].annotate(f"{v:.3f}\n{sig_marker(p)}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                          ha="center", va="bottom", fontsize=8)

    fig.suptitle("SUGD+LLM Fusion Has the Smallest COMET-Kiwi Cost vs. No Injection; SUGD Alone Retains the Highest TermAcc", fontsize=10.5, y=1.03)
    fig.tight_layout()
    out = FIG_DIR / "sugd_llm_dynamic_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_coldstart():
    f = REPO_ROOT / "experiments/exp05_coldstart_analysis/results/coldstart_result.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())

    conditions = ["SUGD alone", "Fused"]
    singleton = [d["sugd"]["singleton_term_acc"], d["fused"]["singleton_term_acc"]]
    recurring = [d["sugd"]["recurring_term_acc"], d["fused"]["recurring_term_acc"]]
    singleton_ci = [wilson_ci(d["sugd"]["singleton_hits"], d["sugd"]["singleton_total"]),
                     wilson_ci(d["fused"]["singleton_hits"], d["fused"]["singleton_total"])]
    recurring_ci = [wilson_ci(d["sugd"]["recurring_hits"], d["sugd"]["recurring_total"]),
                     wilson_ci(d["fused"]["recurring_hits"], d["fused"]["recurring_total"])]
    sig = [sig_marker(two_proportion_p(d["sugd"]["singleton_hits"], d["sugd"]["singleton_total"],
                                        d["sugd"]["recurring_hits"], d["sugd"]["recurring_total"])),
           sig_marker(two_proportion_p(d["fused"]["singleton_hits"], d["fused"]["singleton_total"],
                                        d["fused"]["recurring_hits"], d["fused"]["recurring_total"]))]

    def err(vals, cis):
        return [[v - lo for v, (lo, hi) in zip(vals, cis)], [hi - v for v, (lo, hi) in zip(vals, cis)]]

    x = range(len(conditions))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6.5, 4.7))
    bars1 = ax.bar([i - width / 2 for i in x], singleton, width, label="First occurrence (singleton)", color=COLOR_WARN, edgecolor="black", linewidth=0.6,
                    yerr=err(singleton, singleton_ci), capsize=4, error_kw={"elinewidth": 1.1, "ecolor": "#333333"})
    bars2 = ax.bar([i + width / 2 for i in x], recurring, width, label="Repeat occurrence (recurring)", color=COLOR_MAIN, edgecolor="black", linewidth=0.6,
                    yerr=err(recurring, recurring_ci), capsize=4, error_kw={"elinewidth": 1.1, "ecolor": "#333333"})
    ax.set_xticks(list(x))
    ax.set_xticklabels(conditions)
    ax.set_ylabel("TermAcc")
    ax.set_ylim(0, 1.0)
    ax.set_title("TermAcc by term-occurrence bucket: SUGD alone vs. Fused discovery\n(error bars: 95% Wilson intervals)")
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False)
    for i, s in enumerate(sig):
        top = max(singleton_ci[i][1], recurring_ci[i][1]) + 0.03
        ax.plot([i - width / 2, i + width / 2], [top, top], color="black", linewidth=0.9)
        ax.annotate(s, (i, top), ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    out = FIG_DIR / "coldstart_analysis.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    THESIS_IMG_DIR.mkdir(parents=True, exist_ok=True)

    outputs = [
        fig_exp02_discovery(),
        fig_exp03_ranking(),
        fig_exp04_injection(),
        fig_finetune_comparison(),
        fig_cross_domain(),
        fig_fusion_vs_sugd_dynamic(),
        fig_sugd_llm_dynamic(),
        fig_coldstart(),
    ]
    for out in outputs:
        if out is None:
            continue
        dest = THESIS_IMG_DIR / out.name
        shutil.copy(out, dest)
        print(f"{out} -> {dest}")


if __name__ == "__main__":
    main()
