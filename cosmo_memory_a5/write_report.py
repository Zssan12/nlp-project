"""Generate reproducible Markdown experiment report from cosmo_memory_a5 JSON summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cosmo_memory_a5.plot_results import CAT_LABELS, CAT_ORDER


def render_report(summary: dict) -> str:
    meta = summary.get("meta", {})
    usage = meta.get("llm_usage", {})
    matrix = summary["matrix_m0_m5"]
    details = summary.get("matrix_details", {})
    rsi = summary["rsi_outer_loop"]
    rsi_details = summary.get("rsi_details", {})
    boot = summary.get("bootstrap_vs_m1_sealed", {})
    traces = summary.get("failure_traces", [])

    lines: list[str] = [
        "# CoSMo Split-Merge + Memory Forum + Matched-Budget RSI Results (`cosmo_memory_a5`)",
        "",
        "## 1. Experimental Setup & Isolation Protocol",
        "",
        f"- **Model / Backend**: `{meta.get('model', 'unknown')}` (`reasoning_effort={meta.get('reasoning_effort', 'default')}`)",
        f"- **Strict Split**: Dev = `conv-42, conv-44` ({meta.get('dev_qa_count', '?')} QA, {meta.get('dev_memories', '?')} extracted memories) | Local Sealed Holdout = `conv-47, conv-50` ({meta.get('sealed_qa_count', '?')} QA, {meta.get('sealed_memories', '?')} extracted memories)",
        f"- **Matched Outer-Loop Budget**: `{meta.get('budget', 8)}` mutations from `MUTATION_CATALOG` evaluated on Dev only; Sealed Holdout scored once after freezing every configuration.",
        f"- **Runtime & Token Usage**: wall time `{meta.get('wall_seconds', '?')}s` (workers=`{meta.get('max_workers', '?')}`), live API calls=`{usage.get('api_calls', '?')}`, cache hits=`{usage.get('cache_hits', '?')}`, total tokens=`{usage.get('total_tokens', '?')}` (prompt=`{usage.get('prompt_tokens', '?')}`, completion=`{usage.get('completion_tokens', '?')}`).",
        "",
        "## 2. M0–M5 Controlled Ablation (Dev vs. Sealed Holdout)",
        "",
        "| Condition | Dev F1 | Sealed F1 | Gap (Dev − Sealed) | Avg Segments $N$ | Paired Δ vs M1 (95% Bootstrap CI) |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]

    for name, row in matrix.items():
        ci_str = "reference (0.0000)" if name == "M1_baseline_bm25" else "—"
        if name in boot:
            b = boot[name]
            ci_str = f"{b['mean_diff']:+.4f} [{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]"
        lines.append(
            f"| `{name}` | {row['dev_f1']:.4f} | {row['sealed_f1']:.4f} | "
            f"{row['gap_dev_minus_sealed']:+.4f} | {row['avg_segments']:.2f} | {ci_str} |"
        )

    lines.extend(["", "![M0-M5 Ablation](results/m0_m5_ablation.png)", ""])

    if details:
        lines.extend(
            [
                "### Per-Category Sealed Token-F1 Breakdown",
                "",
                "| Condition | " + " | ".join(CAT_LABELS[c] for c in CAT_ORDER) + " |",
                "| --- | " + " | ".join("---:" for _ in CAT_ORDER) + " |",
            ]
        )
        for name in matrix:
            by_cat = details.get(name, {}).get("sealed", {}).get("by_category", {})
            cells = [f"{by_cat.get(c, {}).get('f1', 0.0):.4f}" for c in CAT_ORDER]
            lines.append(f"| `{name}` | " + " | ".join(cells) + " |")
        lines.append("")

    lines.extend(
        [
            "## 3. Matched-Budget RSI Outer-Loop Comparison",
            "",
            "| Policy | Final Selected Condition | Dev F1 | Sealed F1 | Gap (Dev − Sealed) |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for label, row in rsi.items():
        lines.append(
            f"| `{label}` | `{row['final_condition']}` | {row['dev_f1']:.4f} | "
            f"{row['sealed_f1']:.4f} | {row['gap_dev_minus_sealed']:+.4f} |"
        )

    if "iterative_forum" in rsi_details and "forum_stats" in rsi_details["iterative_forum"]:
        fs = rsi_details["iterative_forum"]["forum_stats"]
        lines.extend(
            [
                "",
                f"- **Iterative-Forum Ledger Stats**: `self_citations={fs['self_citations']}`, `outcome_events={fs['outcome_events']}`, `tracked_memories={fs['tracked_memories']}`, `collapsed_memories={fs['collapsed_memories']}`.",
            ]
        )

    lines.extend(["", "![RSI Generalization](results/rsi_generalization.png)", ""])

    lines.extend(
        [
            "### Outer-Loop Proposal History",
            "",
            "| Step | Mutation | Independent Dev F1 | Iterative (No Forum) Dev F1 (Kept) | Iterative (Forum ON) Dev F1 (Kept) |",
            "| ---: | --- | ---: | ---: | ---: |",
        ]
    )
    ind_h = summary.get("independent_history", [])
    nf_h = summary.get("iterative_no_forum_history", [])
    f_h = summary.get("iterative_forum_history", [])
    for idx in range(len(ind_h)):
        m = ind_h[idx]["mutation"]
        iv = f"{ind_h[idx]['dev_f1']:.4f}"
        nfv = f"{nf_h[idx]['dev_f1']:.4f} ({'Y' if nf_h[idx]['kept'] else 'N'})" if idx < len(nf_h) else "—"
        fv = f"{f_h[idx]['dev_f1']:.4f} ({'Y' if f_h[idx]['kept'] else 'N'})" if idx < len(f_h) else "—"
        lines.append(f"| {idx + 1} | `{m}` | {iv} | {nfv} | {fv} |")

    sweep = summary.get("m5_budget_sweep", [])
    if sweep:
        lines.extend(
            [
                "",
                "## 4. M5 Relaxed Segment Budget & Forum-Aware Protection Sweep",
                "",
                "| Variant | Budget $N$ | Dev F1 | Sealed F1 | Gap (Dev − Sealed) | Avg Seg (Sealed) | Multi-hop | Temporal | Adversarial |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in sweep:
            cats = row.get("sealed_by_category", {})
            lines.append(
                f"| `{row['condition']}` | {row['budget_n']} | {row['dev_f1']:.4f} | {row['sealed_f1']:.4f} | "
                f"{row['gap_dev_minus_sealed']:+.4f} | {row['avg_segments_sealed']:.2f} | "
                f"{cats.get('multi_hop', 0.0):.4f} | {cats.get('temporal', 0.0):.4f} | {cats.get('adversarial', 0.0):.4f} |"
            )
        lines.extend(["", "![M5 Budget Pareto](results/m5_budget_pareto.png)", ""])

    trace_sec = "5" if sweep else "4"
    repro_sec = "6" if sweep else "5"

    if traces:
        lines.extend(["", f"## {trace_sec}. Qualitative Failure & Contrast Traces (Sealed Split)", ""])
        for tr in traces:
            lines.append(f"### `{tr['type']}` (QA #{tr['qa_index']}, category `{tr['category']}`)")
            lines.append(f"- **Question**: {tr['question']}")
            lines.append(f"- **Gold Answer**: `{tr['gold']}`")
            for k, v in tr.items():
                if k in ("type", "qa_index", "question", "gold", "category"):
                    continue
                lines.append(f"- **`{k}`**: pred=`{v.get('pred')}` | F1=`{v.get('f1')}` | segments=`{v.get('segments')}`")
            lines.append("")

    lines.extend(
        [
            f"## {repro_sec}. Reproduction Commands",
            "",
            "```bash",
            "# Offline deterministic verification (zero API cost)",
            "python3 -m unittest discover -s cosmo_memory_a5/tests -p \"test_*.py\" -v",
            "python3 -m cosmo_memory_a5.rsi_runner --mock --max-qa 20 --sweep-m5",
            "",
            "# Live DeepSeek reproduction (reads DEEPSEEK_API_KEY / CODEGOAI_DEEPSEEK_API_KEY from env or local .env)",
            "python3 -m cosmo_memory_a5.rsi_runner --backend deepseek --workers 24 --details --sweep-m5 --out cosmo_memory_a5/results/deepseek_summary.json",
            "python3 -m cosmo_memory_a5.plot_results --summary cosmo_memory_a5/results/deepseek_summary.json --out-dir cosmo_memory_a5/results",
            "python3 -m cosmo_memory_a5.write_report --summary cosmo_memory_a5/results/deepseek_summary.json --out cosmo_memory_a5/RESULTS.md",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_report(summary), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
