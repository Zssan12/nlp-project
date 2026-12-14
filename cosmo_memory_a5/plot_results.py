"""Generate publication-quality charts from cosmo_memory_a5 RSI & M0-M5 JSON summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 来源：与 final_project/README.md 一致的清晰无衬线图表风格，DPI=200
FIGURE_DPI = 200

SHORT_NAMES = {
    "M0_no_memory": "M0\nNoMem",
    "M1_baseline_bm25": "M1\nBM25",
    "M2_long_chain_raw": "M2\nLongRaw",
    "M3_memory_forum": "M3\nForum",
    "M4_cosmo_split_merge": "M4\nCoSMo",
    "M5_forum_cosmo": "M5\nForum+CoSMo",
}

CAT_ORDER = ["single_hop", "temporal", "multi_hop", "open_domain", "adversarial"]
CAT_LABELS = {
    "single_hop": "Single-hop",
    "temporal": "Temporal",
    "multi_hop": "Multi-hop",
    "open_domain": "Open-domain",
    "adversarial": "Adversarial",
}


def plot_m0_m5(summary: dict, out_path: Path) -> None:
    matrix = summary["matrix_m0_m5"]
    details = summary.get("matrix_details", {})
    keys = list(matrix.keys())
    labels = [SHORT_NAMES.get(k, k) for k in keys]
    dev_scores = [matrix[k]["dev_f1"] for k in keys]
    sealed_scores = [matrix[k]["sealed_f1"] for k in keys]
    avg_segs = [matrix[k]["avg_segments"] for k in keys]

    has_cats = bool(details and all(k in details and "by_category" in details[k].get("sealed", {}) for k in keys))
    ncols = 2 if has_cats else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7.2 * ncols, 4.8), constrained_layout=True)
    ax1 = axes[0] if has_cats else axes

    x = np.arange(len(keys))
    w = 0.36
    b1 = ax1.bar(x - w / 2, dev_scores, width=w, label="Dev F1 (conv-42,44)", color="#3b82f6", edgecolor="#1e40af")
    b2 = ax1.bar(x + w / 2, sealed_scores, width=w, label="Sealed F1 (conv-47,50)", color="#10b981", edgecolor="#065f46")

    for i, (d, s, seg) in enumerate(zip(dev_scores, sealed_scores, avg_segs)):
        top = max(d, s)
        gap = d - s
        ax1.text(x[i], top + 0.015, f"Δ={gap:+.3f}\nN={seg:.1f}", ha="center", va="bottom", fontsize=7.5, color="#334155")
    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h / 2, f"{h:.3f}", ha="center", va="center", fontsize=7, color="white", fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h / 2, f"{h:.3f}", ha="center", va="center", fontsize=7, color="white", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, min(1.0, max(max(dev_scores), max(sealed_scores), 0.1) + 0.13))
    ax1.set_ylabel("Token-level F1", fontsize=10)
    ax1.set_title("M0–M5 Controlled Ablation (Dev vs Sealed & Avg Segments N)", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

    if has_cats:
        ax2 = axes[1]
        focus_keys = ["M1_baseline_bm25", "M2_long_chain_raw", "M3_memory_forum", "M4_cosmo_split_merge", "M5_forum_cosmo"]
        focus_keys = [k for k in focus_keys if k in details]
        palette = {
            "M1_baseline_bm25": "#64748b",
            "M2_long_chain_raw": "#ef4444",
            "M3_memory_forum": "#f59e0b",
            "M4_cosmo_split_merge": "#06b6d4",
            "M5_forum_cosmo": "#10b981",
        }
        cx = np.arange(len(CAT_ORDER))
        bw = 0.78 / max(1, len(focus_keys))
        max_cat_val = 0.1
        for idx, k in enumerate(focus_keys):
            by_cat = details[k]["sealed"]["by_category"]
            vals = [by_cat.get(c, {}).get("f1", 0.0) for c in CAT_ORDER]
            max_cat_val = max(max_cat_val, max(vals))
            offset = (idx - (len(focus_keys) - 1) / 2) * bw
            ax2.bar(cx + offset, vals, width=bw, label=SHORT_NAMES[k].replace("\n", " "), color=palette.get(k, "#3b82f6"))

        ax2.set_xticks(cx)
        ax2.set_xticklabels([CAT_LABELS[c] for c in CAT_ORDER], fontsize=8.5)
        ax2.set_ylim(0, min(1.0, max_cat_val + 0.12))
        ax2.set_ylabel("Sealed Token-level F1", fontsize=10)
        ax2.set_title("Sealed Performance by Question Category", fontsize=10.5, fontweight="bold")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.legend(loc="upper right", fontsize=7.8, ncol=2, frameon=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_rsi_generalization(summary: dict, out_path: Path) -> None:
    m1 = summary["matrix_m0_m5"]["M1_baseline_bm25"]
    rsi = summary["rsi_outer_loop"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), constrained_layout=True)

    groups = [
        ("M1 Starter", m1["dev_f1"], m1["sealed_f1"]),
        ("Independent", rsi["independent"]["dev_f1"], rsi["independent"]["sealed_f1"]),
        ("Iterative\n(No Forum)", rsi["iterative_no_forum"]["dev_f1"], rsi["iterative_no_forum"]["sealed_f1"]),
        ("Iterative\n(Forum ON)", rsi["iterative_forum"]["dev_f1"], rsi["iterative_forum"]["sealed_f1"]),
    ]
    gx = np.arange(len(groups))
    w = 0.35
    dvals = [g[1] for g in groups]
    svals = [g[2] for g in groups]
    b1 = ax1.bar(gx - w / 2, dvals, width=w, label="Dev F1", color="#6366f1", edgecolor="#3730a3")
    b2 = ax1.bar(gx + w / 2, svals, width=w, label="Sealed F1", color="#059669", edgecolor="#064e3b")

    for i, (d, s) in enumerate(zip(dvals, svals)):
        ax1.text(gx[i], max(d, s) + 0.015, f"Δ={d - s:+.3f}", ha="center", va="bottom", fontsize=8, color="#334155")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h / 2, f"{h:.3f}", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")

    ax1.set_xticks(gx)
    ax1.set_xticklabels([g[0] for g in groups], fontsize=9)
    ax1.set_ylim(0, min(1.0, max(max(dvals), max(svals), 0.1) + 0.12))
    ax1.set_ylabel("Token-level F1", fontsize=10)
    ax1.set_title("Matched-Budget RSI Policies: Dev vs Sealed & Gap Δ", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

    ind_h = summary.get("independent_history", [])
    it_nf_h = summary.get("iterative_no_forum_history", [])
    it_f_h = summary.get("iterative_forum_history", [])

    steps = np.arange(len(it_nf_h) + 1)
    starter_dev = m1["dev_f1"]

    def _best_curve(hist: list[dict], iterative: bool) -> list[float]:
        curve = [starter_dev]
        curr = starter_dev
        for h in hist:
            val = h["dev_f1"]
            if iterative:
                if h.get("kept"):
                    curr = val
            else:
                curr = max(curr, val)
            curve.append(curr)
        return curve

    ax2.plot(steps, _best_curve(ind_h, iterative=False), marker="o", linestyle="--", color="#64748b", label="Independent (best-so-far)")
    ax2.plot(steps, _best_curve(it_nf_h, iterative=True), marker="s", linewidth=2, color="#f59e0b", label="Iterative (No Forum)")
    ax2.plot(steps, _best_curve(it_f_h, iterative=True), marker="^", linewidth=2.2, color="#10b981", label="Iterative (Memory Forum)")

    for i, h in enumerate(it_f_h, 1):
        if h.get("kept"):
            offset_y = -15 if h["mutation"] == "top_k_10" else 8
            ax2.annotate(
                h["mutation"],
                (i, h["dev_f1"]),
                textcoords="offset points",
                xytext=(0, offset_y),
                ha="center",
                fontsize=7.2,
                color="#065f46",
            )

    mut_names = ["start"] + [h["mutation"].replace("_", "\n") for h in it_nf_h]
    ax2.set_xticks(steps)
    ax2.set_xticklabels(mut_names, fontsize=7)
    all_vals = [starter_dev] + [h["dev_f1"] for h in ind_h + it_nf_h + it_f_h]
    ax2.set_ylim(max(0.0, min(all_vals) - 0.03), min(1.0, max(all_vals) + 0.05))
    ax2.set_ylabel("Dev Token-level F1", fontsize=10)
    ax2.set_title("Outer-Loop Search Trajectory Across Matched Budget", fontsize=10.5, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8, frameon=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_m5_budget_pareto(summary: dict, out_path: Path) -> None:
    """Compare methods at equal caps using the published four-decimal scores."""
    rows = {(r["variant"], r["budget_n"]): r for r in summary["m5_budget_sweep"]}
    budgets = sorted({n for _, n in rows})
    fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
    x = np.arange(len(budgets))
    ax.axhline(0, color="#282236", linewidth=1.3)
    for field, label, offset, color in [
        ("dev_f1", "Dev", -0.19, "#633693"),
        ("sealed_f1", "Sealed", 0.19, "#00776E"),
    ]:
        delta = [rows["forum_opt", n][field] - rows["baseline", n][field] for n in budgets]
        bars = ax.bar(x + offset, delta, 0.36, color=color, label=label)
        ax.bar_label(bars, fmt="%+.4f", padding=5, fontsize=12, color=color, weight="bold")
    ax.set_xticks(x, [f"N = {n}" for n in budgets], fontsize=14)
    ax.tick_params(length=0, pad=6)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.margins(y=0.22, x=0.045)
    ax.legend(loc="upper right", frameon=False, fontsize=13, ncol=2)
    ax.set_title("Token F1 difference   /   protected minus unprotected", loc="left", fontsize=15, weight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def generate_all_charts(summary_path: Path, out_dir: Path) -> list[Path]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    p1 = out_dir / "m0_m5_ablation.png"
    p2 = out_dir / "rsi_generalization.png"
    plot_m0_m5(summary, p1)
    plot_rsi_generalization(summary, p2)
    paths = [p1, p2]
    if summary.get("m5_budget_sweep"):
        p3 = out_dir / "m5_budget_pareto.png"
        plot_m5_budget_pareto(summary, p3)
        paths.append(p3)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    paths = generate_all_charts(args.summary, args.out_dir)
    for p in paths:
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
