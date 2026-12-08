"""Matched-budget RSI & M0-M5 ablation runner on LoCoMo (Dev vs Local Sealed).

Supports `--mock` mode (zero API cost, deterministic offline extractive answers)
to validate the full sealed-evaluation, CoSMo Split-Merge, and Memory Forum pipeline
without incurring external LLM billing.
"""

from __future__ import annotations

import argparse
import json
import re
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from cosmo_memory_a5.eval.dataset import DEV_INDICES, SEALED_INDICES, load_conversations, merge_samples
from cosmo_memory_a5.eval.scoring import evaluate_predictions, overfitting_gap, token_f1
from cosmo_memory_a5.memory_system import CONDITION_PRESETS, MemorySystem, MemorySystemConfig
from cosmo_memory_a5.memsys.forum_gate import MemoryForumLedger

# 来源：final_project/a5/run.py:22（沿用 matched-budget 默认 8 次提议上限）
DEFAULT_RSI_BUDGET = 8
# 来源：PROPOSAL_AND_PLAN.md §四 & forum_gate.py（用于离线验证外部结果反馈的命中阈值）
OUTCOME_CORRECT_F1 = 0.3

MUTATION_CATALOG: dict[str, dict] = {
    "enable_forum": {"use_forum": True, "drop_collapsed": True},
    "enable_cosmo": {"use_cosmo": True, "answer_mode": "short_chain"},
    "long_chain_expand": {"top_k": 15, "max_items": 15, "answer_mode": "long_chain"},
    "tight_segments_4": {"cosmo_max_segments": 4, "max_items": 4},
    "merge_loose_040": {"cosmo_merge_jaccard": 0.40},
    "merge_strict_070": {"cosmo_merge_jaccard": 0.70},
    "top_k_10": {"top_k": 10},
    "disable_forum": {"use_forum": False, "drop_collapsed": False},
}


def deterministic_mock_llm(messages: list[dict], max_tokens: int = 512, temperature: float = 0.0) -> str:
    """Offline deterministic LLM stub for zero-cost pipeline & protocol verification."""
    user_text = messages[-1]["content"]
    if "Return a JSON array" in user_text:
        entries = []
        for ln in user_text.splitlines():
            if ln.startswith("[") and "]: " not in ln:
                # Format from MemoryExtractor: [date] Speaker: utterance
                m = re.match(r"^\[([^\]]*)\]\s*([^:]+):\s*(.+)$", ln.strip())
                if m:
                    date_str, speaker, text = m.groups()
                    words = text.split()
                    if len(words) >= 3:
                        entries.append(
                            {
                                "lossless_restatement": f"{speaker} stated: {text}",
                                "keywords": [w.strip(".,?!\"'") for w in words[:5]],
                                "timestamp": date_str or None,
                                "location": None,
                                "persons": [speaker],
                                "entities": [],
                                "topic": "dialogue",
                            }
                        )
        if not entries:
            entries.append(
                {
                    "lossless_restatement": "General dialogue fallback statement for offline check.",
                    "keywords": ["dialogue", "fallback"],
                    "timestamp": None,
                    "location": None,
                    "persons": [],
                    "entities": [],
                    "topic": "dialogue",
                }
            )
        return json.dumps(entries[:15])

    # Answering prompt: extract best-matching context snippet if context exists
    if "Context:\n" in user_text or "Compact Evidence Segments:\n" in user_text:
        q_match = re.search(r"Question:\s*(.+)", user_text)
        question = q_match.group(1).lower() if q_match else ""
        q_tokens = set(re.findall(r"[a-z0-9]+", question))
        ctx_block = user_text.split("Segments:\n")[-1] if "Segments:\n" in user_text else user_text.split("Context:\n")[-1]
        ctx_lines = [
            ln.strip()
            for ln in ctx_block.splitlines()
            if ln.strip() and not ln.strip().startswith(("Rules:", "Return JSON", "Return ONLY", "1. Answer"))
        ]
        best_line = ctx_lines[0] if ctx_lines else "unknown"
        best_overlap = -1
        for ln in ctx_lines:
            toks = set(re.findall(r"[a-z0-9]+", ln.lower()))
            overlap = len(q_tokens & toks)
            if overlap > best_overlap:
                best_overlap = overlap
                best_line = ln
        # Trim numbering prefix like "1. [date] Speaker stated: ..."
        cleaned = re.sub(r"^\d+\.\s*(?:\[[^\]]*\]\s*)?(?:[^:]+stated:\s*)?", "", best_line)
        snippet = " ".join(cleaned.split()[:8])
        return json.dumps({"reasoning": "offline extractive match", "answer": snippet or "unknown"})

    return json.dumps({"reasoning": "no memory control", "answer": "unknown"})


def apply_config_mutation(cfg: MemorySystemConfig, name: str) -> MemorySystemConfig:
    if name not in MUTATION_CATALOG:
        raise KeyError(name)
    data = asdict(cfg)
    data.update(MUTATION_CATALOG[name])
    data["condition_name"] = f"{cfg.condition_name}+{name}"
    return MemorySystemConfig(**data)


def evaluate_condition(
    config: MemorySystemConfig,
    samples: list[dict],
    llm_call,
    shared_memories: list[dict] | None = None,
    forum_ledger: MemoryForumLedger | None = None,
    update_forum_outcomes: bool = False,
) -> dict:
    """Evaluate a MemorySystemConfig on a conversation split."""
    sessions, qa_pairs = merge_samples(samples)
    ms = MemorySystem(llm_call, config=config, forum_ledger=forum_ledger)
    if shared_memories is not None and config.memory_enabled:
        from cosmo_memory_a5.memsys.retrieval import MemoryIndex

        ms.memories = list(shared_memories)
        ms.index = MemoryIndex(ms.memories)
    else:
        ms.ingest(sessions)

    records = []
    seg_counts = []
    for qa in qa_pairs:
        pred = ms.answer(qa["question"])
        f1 = token_f1(pred, qa["answer"])
        if update_forum_outcomes and config.use_forum:
            ms.record_last_outcome(1 if f1 >= OUTCOME_CORRECT_F1 else -1, context=qa["question"])
        records.append({"pred": pred, "gold": qa["answer"], "category": qa["category"]})
        if ms.traces:
            seg_counts.append(ms.traces[-1]["segments"])

    metrics = evaluate_predictions(records)
    metrics["avg_segments"] = sum(seg_counts) / len(seg_counts) if seg_counts else 0.0
    metrics["retrieval_calls"] = ms.retrieval_calls
    return metrics


def run_rsi_comparison(
    dev_samples: list[dict],
    sealed_samples: list[dict],
    llm_call,
    budget: int = DEFAULT_RSI_BUDGET,
) -> dict:
    """Run matched-budget Independent vs Iterative (Forum OFF vs ON) and freeze before Sealed eval."""
    starter = deepcopy(CONDITION_PRESETS["M1_baseline_bm25"])
    proposals = list(MUTATION_CATALOG)[:budget]

    # Pre-extract dev/sealed memories once under frozen extractor to isolate retrieval/chain/forum effects
    dev_sessions, _ = merge_samples(dev_samples)
    sealed_sessions, _ = merge_samples(sealed_samples)
    base_dev_ms = MemorySystem(llm_call, config=starter)
    base_dev_ms.ingest(dev_sessions)
    dev_memories = base_dev_ms.memories

    base_sealed_ms = MemorySystem(llm_call, config=starter)
    base_sealed_ms.ingest(sealed_sessions)
    sealed_memories = base_sealed_ms.memories

    # 1. M0-M5 Controlled Matrix on Dev (Sealed scored after all configs frozen)
    matrix_configs = deepcopy(CONDITION_PRESETS)
    dev_matrix = {
        name: evaluate_condition(cfg, dev_samples, llm_call, shared_memories=dev_memories, update_forum_outcomes=True)
        for name, cfg in matrix_configs.items()
    }

    # 2. RSI Outer Loop on Dev only (sealed_samples NOT touched here)
    starter_dev = dev_matrix["M1_baseline_bm25"]["overall_f1"]

    # 2a. Independent attempts
    ind_best_cfg = deepcopy(starter)
    ind_best_score = starter_dev
    ind_history = []
    for name in proposals:
        cand = apply_config_mutation(starter, name)
        score = evaluate_condition(cand, dev_samples, llm_call, shared_memories=dev_memories)["overall_f1"]
        ind_history.append({"mutation": name, "dev_f1": score})
        if score > ind_best_score:
            ind_best_score = score
            ind_best_cfg = cand

    # 2b. Iterative without forum vs with forum outcome ledger
    def _run_iterative(use_shared_forum: bool) -> dict:
        curr_cfg = deepcopy(starter)
        curr_score = starter_dev
        ledger = MemoryForumLedger() if use_shared_forum else None
        hist = []
        for name in proposals:
            cand = apply_config_mutation(curr_cfg, name)
            res = evaluate_condition(
                cand,
                dev_samples,
                llm_call,
                shared_memories=dev_memories,
                forum_ledger=ledger,
                update_forum_outcomes=use_shared_forum,
            )
            score = res["overall_f1"]
            kept = score > curr_score
            hist.append({"mutation": name, "dev_f1": score, "kept": kept})
            if kept:
                curr_cfg = cand
                curr_score = score
        return {"final_config": curr_cfg, "dev_f1": curr_score, "history": hist, "ledger": ledger}

    it_no_forum = _run_iterative(use_shared_forum=False)
    it_forum = _run_iterative(use_shared_forum=True)

    # 3. Sealed Holdout one-shot evaluation after freezing all artifacts
    sealed_matrix = {}
    for name, cfg in matrix_configs.items():
        s_res = evaluate_condition(cfg, sealed_samples, llm_call, shared_memories=sealed_memories)
        d_f1 = dev_matrix[name]["overall_f1"]
        s_f1 = s_res["overall_f1"]
        sealed_matrix[name] = {
            "dev_f1": round(d_f1, 4),
            "sealed_f1": round(s_f1, 4),
            "gap_dev_minus_sealed": round(overfitting_gap(d_f1, s_f1), 4),
            "avg_segments": round(s_res["avg_segments"], 2),
        }

    rsi_summary = {}
    for label, cfg, d_f1, ledger in [
        ("independent", ind_best_cfg, ind_best_score, None),
        ("iterative_no_forum", it_no_forum["final_config"], it_no_forum["dev_f1"], None),
        ("iterative_forum", it_forum["final_config"], it_forum["dev_f1"], it_forum["ledger"]),
    ]:
        s_res = evaluate_condition(cfg, sealed_samples, llm_call, shared_memories=sealed_memories, forum_ledger=ledger)
        rsi_summary[label] = {
            "final_condition": cfg.condition_name,
            "dev_f1": round(d_f1, 4),
            "sealed_f1": round(s_res["overall_f1"], 4),
            "gap_dev_minus_sealed": round(overfitting_gap(d_f1, s_res["overall_f1"]), 4),
        }

    return {
        "matrix_m0_m5": sealed_matrix,
        "rsi_outer_loop": rsi_summary,
        "independent_history": ind_history,
        "iterative_no_forum_history": it_no_forum["history"],
        "iterative_forum_history": it_forum["history"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="Run zero-API-cost deterministic offline verification")
    parser.add_argument("--max-qa", type=int, default=20, help="Max QA per conversation for smoke verification")
    parser.add_argument("--budget", type=int, default=DEFAULT_RSI_BUDGET)
    parser.add_argument("--out", type=str, default="", help="Optional JSON output path")
    args = parser.parse_args()

    if not args.mock:
        raise SystemExit(
            "Real LLM execution requires explicit user API budget confirmation. "
            "Use --mock for zero-cost offline verification."
        )

    dev_samples = load_conversations(sample_indices=DEV_INDICES, max_qa_per_sample=args.max_qa)
    sealed_samples = load_conversations(sample_indices=SEALED_INDICES, max_qa_per_sample=args.max_qa)
    summary = run_rsi_comparison(dev_samples, sealed_samples, deterministic_mock_llm, budget=args.budget)
    rendered = json.dumps(summary, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
