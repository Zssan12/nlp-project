"""Matched-budget RSI & M0-M5 ablation runner on LoCoMo (Dev vs Local Sealed).

Supports:
- `--mock`: zero-API-cost deterministic offline verification
- `--backend deepseek`: cached, concurrent DeepSeek evaluation reading local credentials at runtime
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from cosmo_memory_a5.eval.dataset import DEV_INDICES, SEALED_INDICES, load_conversations, merge_samples
from cosmo_memory_a5.eval.scoring import evaluate_predictions, overfitting_gap, token_f1
from cosmo_memory_a5.memory_system import CONDITION_PRESETS, MemorySystem, MemorySystemConfig
from cosmo_memory_a5.memsys.answering import generate_answer
from cosmo_memory_a5.memsys.cosmo_chain import CosmoConfig, _ENTITY_RE, split_and_merge_chain
from cosmo_memory_a5.memsys.extractor import MemoryExtractor
from cosmo_memory_a5.memsys.forum_gate import MemoryForumLedger, memory_id
from cosmo_memory_a5.memsys.retrieval import MemoryIndex, format_context

# 来源：final_project/a5/run.py:22（沿用 matched-budget 默认 8 次提议上限）
DEFAULT_RSI_BUDGET = 8
# 来源：PROPOSAL_AND_PLAN.md §四 & forum_gate.py（用于离线验证外部结果反馈的命中阈值）
OUTCOME_CORRECT_F1 = 0.3
# 来源：本地并发实验默认线程数（兼顾 API 吞吐与稳定性，可通过 --workers 覆盖）
DEFAULT_WORKERS = 12
# 来源：PROPOSAL_AND_PLAN.md §四 显著性检验默认 Bootstrap 重采样次数
DEFAULT_BOOTSTRAP_SAMPLES = 1000
# 来源：cosmo_chain.py:20 & 123（用于精确构建跨 QA 依赖集的锚点检索上限）
ANCHOR_SEARCH_TOP_K = 2
# 来源：交接优化方案（扫描 M5 宽松段数预算 6/8/10/12，候选池 top_k=12，保护前 2 个高相关 BM25 锚点）
M5_SWEEP_BUDGETS = (6, 8, 10, 12)
M5_SWEEP_TOP_K = 12
M5_PROTECT_TOP_K = 2
M5_OPT_MERGE_JACCARD = 0.40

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


def _prepare_qa_context(ms: MemorySystem, question: str) -> tuple[str, list[str], dict | None, bool]:
    """Run retrieval, optional Memory Forum rerank, and optional CoSMo Split-Merge on CPU."""
    if not ms.config.memory_enabled:
        return "", [], None, False

    ms.retrieval_calls += 1
    hits = ms.index.search(question, top_k=ms.config.top_k) if ms.index else []
    if not hits:
        return "", [], None, True
    hits = [{**m, "_bm25_rank": idx} for idx, m in enumerate(hits)]

    if ms.config.use_forum:
        hits = ms.forum.rerank(
            hits,
            drop_collapsed=ms.config.drop_collapsed,
            protect_top_k=ms.config.forum_protect_top_k,
        )
        for mem in hits:
            ms.forum.record_self_citation(mem, question)

    cosmo_stats = None
    if ms.config.use_cosmo:
        cosmo_cfg = CosmoConfig(
            max_segments=ms.config.cosmo_max_segments,
            merge_jaccard=ms.config.cosmo_merge_jaccard,
            forum_aware=ms.config.forum_aware_cosmo,
            protect_top_relevance=ms.config.protect_top_relevance,
        )
        hits, cosmo_stats = split_and_merge_chain(question, hits, ms.index, cosmo_cfg)

    selected = hits[: ms.config.max_items]
    context = format_context(selected, max_items=ms.config.max_items)
    cited_ids = [memory_id(m) for m in selected]
    return context, cited_ids, cosmo_stats, False


def _candidate_memory_ids(index: MemoryIndex | None, config: MemorySystemConfig, question: str) -> set[str]:
    """Superset of memory IDs a QA could read or vote on (for exact DAG scheduling)."""
    if not config.memory_enabled or index is None:
        return set()
    cands = {memory_id(m) for m in index.search(question, top_k=config.top_k)}
    if config.use_cosmo:
        anchors = _ENTITY_RE.findall(question) + re.findall(r"\b(?:19|20)\d{2}\b", question)
        for anchor in dict.fromkeys(anchors):
            for m in index.search(anchor, top_k=ANCHOR_SEARCH_TOP_K):
                cands.add(memory_id(m))
    return cands


def _extract_single_sample(
    sample: dict,
    llm_call,
    cache_dir: str | Path | None = None,
) -> list[dict]:
    """Extract memories for a single conversation sample."""
    sid = sample["sample_id"]
    conv_sessions = [(f"{sid}::{s_id}", date, turns) for s_id, date, turns in sample["sessions"]]
    sub_cache = None
    if cache_dir:
        sub_cache = str(Path(cache_dir) / sid)
        os.makedirs(sub_cache, exist_ok=True)
    t_s = time.perf_counter()
    extractor = MemoryExtractor(llm_call)
    mems, _ = extractor.extract_sessions(conv_sessions, cache_dir=sub_cache)
    print(
        f"[extract] {sid}: {len(conv_sessions)} sessions -> {len(mems)} memories ({time.perf_counter() - t_s:.1f}s)",
        file=sys.stderr,
        flush=True,
    )
    return mems


def _extract_samples_memories(
    samples: list[dict],
    llm_call,
    cache_dir: str | Path | None = None,
    max_workers: int = 1,
) -> list[dict]:
    """Extract memories per conversation (sequential within conv, concurrent across convs)."""
    if max_workers <= 1 or len(samples) <= 1:
        merged = []
        for sample in samples:
            merged.extend(_extract_single_sample(sample, llm_call, cache_dir=cache_dir))
        return merged

    results: dict[int, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(samples))) as pool:
        futs = {pool.submit(_extract_single_sample, s, llm_call, cache_dir): idx for idx, s in enumerate(samples)}
        for fut in as_completed(futs):
            results[futs[fut]] = fut.result()
    merged = []
    for idx in range(len(samples)):
        merged.extend(results[idx])
    return merged


def _extract_dev_and_sealed(
    dev_samples: list[dict],
    sealed_samples: list[dict],
    llm_call,
    cache_dir: str | Path | None = None,
    max_workers: int = 1,
) -> tuple[list[dict], list[dict]]:
    """Extract dev and sealed conversations concurrently while keeping memory lists strictly disjoint."""
    if max_workers <= 1:
        return (
            _extract_samples_memories(dev_samples, llm_call, cache_dir=cache_dir, max_workers=1),
            _extract_samples_memories(sealed_samples, llm_call, cache_dir=cache_dir, max_workers=1),
        )
    combined = list(dev_samples) + list(sealed_samples)
    per_sample: dict[int, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(combined))) as pool:
        futs = {pool.submit(_extract_single_sample, s, llm_call, cache_dir): idx for idx, s in enumerate(combined)}
        for fut in as_completed(futs):
            per_sample[futs[fut]] = fut.result()

    dev_memories = []
    for idx in range(len(dev_samples)):
        dev_memories.extend(per_sample[idx])
    sealed_memories = []
    for idx in range(len(dev_samples), len(combined)):
        sealed_memories.extend(per_sample[idx])
    return dev_memories, sealed_memories


def _make_eval_record(qa: dict, pred: str, f1: float, trace: dict) -> dict:
    return {
        "question": qa["question"],
        "pred": pred,
        "gold": qa["answer"],
        "category": qa["category"],
        "f1": round(f1, 4),
        "segments": trace["segments"],
        "cited_ids": trace.get("cited_ids", []),
    }


def evaluate_condition(
    config: MemorySystemConfig,
    samples: list[dict],
    llm_call,
    shared_memories: list[dict] | None = None,
    forum_ledger: MemoryForumLedger | None = None,
    update_forum_outcomes: bool = False,
    max_workers: int = 1,
    return_records: bool = False,
) -> dict:
    """Evaluate a MemorySystemConfig on a conversation split (exact under concurrency)."""
    sessions, qa_pairs = merge_samples(samples)
    ms = MemorySystem(llm_call, config=config, forum_ledger=forum_ledger)
    if shared_memories is not None and config.memory_enabled:
        ms.memories = list(shared_memories)
        ms.index = MemoryIndex(ms.memories)
    else:
        ms.ingest(sessions)

    n = len(qa_pairs)
    records: list[dict | None] = [None] * n
    traces: list[dict | None] = [None] * n

    if max_workers <= 1 or n <= 1:
        for i, qa in enumerate(qa_pairs):
            pred = ms.answer(qa["question"])
            f1 = token_f1(pred, qa["answer"])
            if update_forum_outcomes and config.use_forum:
                ms.record_last_outcome(1 if f1 >= OUTCOME_CORRECT_F1 else -1, context=qa["question"])
            trace = ms.traces[-1] if ms.traces else {"question": qa["question"], "segments": 0, "cited_ids": []}
            traces[i] = trace
            records[i] = _make_eval_record(qa, pred, f1, trace)
    elif not (update_forum_outcomes and config.use_forum):
        prepared = [_prepare_qa_context(ms, qa["question"]) for qa in qa_pairs]

        def _call_one(idx: int) -> str:
            context, _cids, _cstats, empty_miss = prepared[idx]
            if empty_miss:
                return "unknown"
            return generate_answer(llm_call, qa_pairs[idx]["question"], context, mode=config.answer_mode)

        preds = [""] * n
        with ThreadPoolExecutor(max_workers=min(max_workers, n)) as pool:
            futs = {pool.submit(_call_one, i): i for i in range(n)}
            for fut in as_completed(futs):
                preds[futs[fut]] = fut.result()

        for i, qa in enumerate(qa_pairs):
            _context, cited_ids, cosmo_stats, empty_miss = prepared[i]
            pred = preds[i]
            f1 = token_f1(pred, qa["answer"])
            trace = {
                "question": qa["question"],
                "segments": 0 if empty_miss else len(cited_ids),
                "cited_ids": cited_ids,
                "cosmo": cosmo_stats,
            }
            ms.traces.append(trace)
            traces[i] = trace
            records[i] = _make_eval_record(qa, pred, f1, trace)
    else:
        # Exact dependency-DAG parallel scheduler preserving per-memory outcome order
        last_touch: dict[str, int] = {}
        deps: list[set[int]] = [set() for _ in range(n)]
        dependents: list[list[int]] = [[] for _ in range(n)]
        for i, qa in enumerate(qa_pairs):
            for cid in _candidate_memory_ids(ms.index, config, qa["question"]):
                prev = last_touch.get(cid)
                if prev is not None:
                    deps[i].add(prev)
                last_touch[cid] = i
        for i, dset in enumerate(deps):
            for p in dset:
                dependents[p].append(i)

        in_degree = [len(d) for d in deps]
        state_lock = threading.Lock()
        ready = [i for i in range(n) if in_degree[i] == 0]

        def _run_dag_node(idx: int) -> int:
            qa = qa_pairs[idx]
            with state_lock:
                context, cited_ids, cosmo_stats, empty_miss = _prepare_qa_context(ms, qa["question"])
            pred = (
                "unknown"
                if empty_miss
                else generate_answer(llm_call, qa["question"], context, mode=config.answer_mode)
            )
            f1 = token_f1(pred, qa["answer"])
            vote = 1 if f1 >= OUTCOME_CORRECT_F1 else -1
            trace = {
                "question": qa["question"],
                "segments": 0 if empty_miss else len(cited_ids),
                "cited_ids": cited_ids,
                "cosmo": cosmo_stats,
            }
            with state_lock:
                for cid in cited_ids:
                    ms.forum.record_outcome(cid, vote, context=qa["question"])
                traces[idx] = trace
                records[idx] = _make_eval_record(qa, pred, f1, trace)
            return idx

        with ThreadPoolExecutor(max_workers=min(max_workers, n)) as pool:
            inflight = {pool.submit(_run_dag_node, i): i for i in ready}
            while inflight:
                for fut in as_completed(list(inflight)):
                    inflight.pop(fut)
                    done_idx = fut.result()
                    for nxt in dependents[done_idx]:
                        in_degree[nxt] -= 1
                        if in_degree[nxt] == 0:
                            inflight[pool.submit(_run_dag_node, nxt)] = nxt
                    break
        ms.traces = [t for t in traces if t is not None]

    clean_records = [r for r in records if r is not None]
    metrics = evaluate_predictions(clean_records)
    seg_counts = [t["segments"] for t in traces if t is not None]
    cosmo_traces = [t["cosmo"] for t in traces if t is not None and t.get("cosmo")]
    metrics["avg_segments"] = sum(seg_counts) / len(seg_counts) if seg_counts else 0.0
    metrics["avg_cosmo_merged"] = (
        sum(c["merged_count"] for c in cosmo_traces) / len(cosmo_traces) if cosmo_traces else 0.0
    )
    metrics["avg_cosmo_split"] = (
        sum(c["split_added"] for c in cosmo_traces) / len(cosmo_traces) if cosmo_traces else 0.0
    )
    metrics["retrieval_calls"] = ms.retrieval_calls
    split_ids = {memory_id(m) for m in ms.memories} if config.memory_enabled else set()
    metrics["forum_outcome_votes"] = sum(
        u + d for cid, (u, d) in ms.forum.outcome_votes.items() if cid in split_ids
    )
    metrics["forum_outcome_events"] = len(ms.forum.outcome_events)
    if return_records:
        metrics["records"] = clean_records
    return metrics


def _paired_bootstrap_ci(
    scores_a: list[float],
    scores_b: list[float],
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = 20261208,
) -> dict:
    """Compute paired bootstrap 95% CI for mean(scores_a - scores_b)."""
    import random

    n = min(len(scores_a), len(scores_b))
    if n == 0:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    diffs = [scores_a[i] - scores_b[i] for i in range(n)]
    rng = random.Random(seed)
    boot = []
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boot.append(sum(sample) / n)
    boot.sort()
    return {
        "mean_diff": round(sum(diffs) / n, 4),
        "ci_low": round(boot[int(0.025 * n_boot)], 4),
        "ci_high": round(boot[int(0.975 * n_boot)], 4),
    }


def _extract_failure_traces(sealed_records: dict[str, list[dict]]) -> list[dict]:
    """Extract concrete qualitative failure traces for A5 audit."""
    traces = []
    m1_recs = sealed_records.get("M1_baseline_bm25", [])
    m2_recs = sealed_records.get("M2_long_chain_raw", [])
    m4_recs = sealed_records.get("M4_cosmo_split_merge", [])
    m5_recs = sealed_records.get("M5_forum_cosmo", [])

    best_distract = None
    for i in range(min(len(m2_recs), len(m5_recs))):
        gain = m5_recs[i]["f1"] - m2_recs[i]["f1"]
        if gain > 0.35:
            cand = (gain, i)
            if best_distract is None or cand > best_distract:
                best_distract = cand
    if best_distract is not None:
        _, idx = best_distract
        traces.append(
            {
                "type": "long_chain_distraction_repaired_by_cosmo",
                "qa_index": idx,
                "question": m5_recs[idx]["question"],
                "gold": m5_recs[idx]["gold"],
                "category": m5_recs[idx]["category"],
                "M2_long_chain_raw": {
                    "pred": m2_recs[idx]["pred"],
                    "f1": m2_recs[idx]["f1"],
                    "segments": m2_recs[idx]["segments"],
                },
                "M5_forum_cosmo": {
                    "pred": m5_recs[idx]["pred"],
                    "f1": m5_recs[idx]["f1"],
                    "segments": m5_recs[idx]["segments"],
                },
            }
        )

    best_loss = None
    for i in range(min(len(m1_recs), len(m4_recs))):
        loss = m1_recs[i]["f1"] - m4_recs[i]["f1"]
        if loss > 0.35:
            cand = (loss, i)
            if best_loss is None or cand > best_loss:
                best_loss = cand
    if best_loss is not None:
        _, idx = best_loss
        traces.append(
            {
                "type": "cosmo_segment_budget_info_loss",
                "qa_index": idx,
                "question": m1_recs[idx]["question"],
                "gold": m1_recs[idx]["gold"],
                "category": m1_recs[idx]["category"],
                "M1_baseline_bm25": {
                    "pred": m1_recs[idx]["pred"],
                    "f1": m1_recs[idx]["f1"],
                    "segments": m1_recs[idx]["segments"],
                },
                "M4_cosmo_split_merge": {
                    "pred": m4_recs[idx]["pred"],
                    "f1": m4_recs[idx]["f1"],
                    "segments": m4_recs[idx]["segments"],
                },
            }
        )

    for i, r in enumerate(m5_recs):
        if r["f1"] == 0.0 and r["category"] in (2, 3, 5):
            traces.append(
                {
                    "type": "m5_sealed_residual_error",
                    "qa_index": i,
                    "question": r["question"],
                    "gold": r["gold"],
                    "category": r["category"],
                    "M5_forum_cosmo": {
                        "pred": r["pred"],
                        "f1": r["f1"],
                        "segments": r["segments"],
                    },
                }
            )
            break

    return traces


def run_m5_budget_sweep(
    dev_samples: list[dict],
    sealed_samples: list[dict],
    llm_call,
    dev_memories: list[dict],
    sealed_memories: list[dict],
    budgets: tuple[int, ...] = M5_SWEEP_BUDGETS,
    max_workers: int = 1,
) -> list[dict]:
    """Evaluate baseline M5 vs Forum-Aware Protected M5 across segment budgets N."""
    jobs: list[tuple[str, int, MemorySystemConfig]] = []
    for n_seg in budgets:
        jobs.append(
            (
                "baseline",
                n_seg,
                MemorySystemConfig(
                    condition_name=f"M5_baseline_N{n_seg}",
                    memory_enabled=True,
                    top_k=M5_SWEEP_TOP_K,
                    max_items=n_seg,
                    use_forum=True,
                    drop_collapsed=True,
                    use_cosmo=True,
                    cosmo_max_segments=n_seg,
                    cosmo_merge_jaccard=0.55,
                    forum_aware_cosmo=False,
                    protect_top_relevance=0,
                    forum_protect_top_k=0,
                    answer_mode="short_chain",
                ),
            )
        )
        jobs.append(
            (
                "forum_opt",
                n_seg,
                MemorySystemConfig(
                    condition_name=f"M5_forum_opt_N{n_seg}",
                    memory_enabled=True,
                    top_k=M5_SWEEP_TOP_K,
                    max_items=n_seg,
                    use_forum=True,
                    drop_collapsed=True,
                    use_cosmo=True,
                    cosmo_max_segments=n_seg,
                    cosmo_merge_jaccard=M5_OPT_MERGE_JACCARD,
                    forum_aware_cosmo=True,
                    protect_top_relevance=M5_PROTECT_TOP_K,
                    forum_protect_top_k=M5_PROTECT_TOP_K,
                    answer_mode="short_chain",
                ),
            )
        )

    def _eval_pair(job: tuple[str, int, MemorySystemConfig]) -> tuple[str, int, dict]:
        job_slots = min(4, len(jobs)) if max_workers > 1 else 1
        per_job_workers = max(1, max_workers // job_slots)
        variant, n_seg, cfg = job
        t_j = time.perf_counter()
        d_res = evaluate_condition(
            cfg,
            dev_samples,
            llm_call,
            shared_memories=dev_memories,
            update_forum_outcomes=True,
            max_workers=per_job_workers,
        )
        s_res = evaluate_condition(
            cfg,
            sealed_samples,
            llm_call,
            shared_memories=sealed_memories,
            forum_ledger=None,
            update_forum_outcomes=False,
            max_workers=per_job_workers,
        )
        d_f1 = d_res["overall_f1"]
        s_f1 = s_res["overall_f1"]
        row = {
            "variant": variant,
            "condition": cfg.condition_name,
            "budget_n": n_seg,
            "dev_f1": round(d_f1, 4),
            "sealed_f1": round(s_f1, 4),
            "gap_dev_minus_sealed": round(overfitting_gap(d_f1, s_f1), 4),
            "avg_segments_dev": round(d_res["avg_segments"], 2),
            "avg_segments_sealed": round(s_res["avg_segments"], 2),
            "dev_forum_outcome_votes": d_res["forum_outcome_votes"],
            "sealed_forum_outcome_votes": s_res["forum_outcome_votes"],
            "sealed_by_category": {
                k: round(v.get("f1", 0.0), 4)
                for k, v in s_res.get("by_category", {}).items()
            },
        }
        print(
            f"[m5-sweep] {cfg.condition_name}: dev={row['dev_f1']:.4f}, "
            f"sealed={row['sealed_f1']:.4f}, avg_seg={row['avg_segments_sealed']:.2f} "
            f"({time.perf_counter() - t_j:.1f}s)",
            file=sys.stderr,
            flush=True,
        )
        return variant, n_seg, row

    if max_workers > 1 and len(jobs) > 1:
        rows_map: dict[tuple[str, int], dict] = {}
        with ThreadPoolExecutor(max_workers=min(4, len(jobs))) as pool:
            futs = [pool.submit(_eval_pair, job) for job in jobs]
            for fut in as_completed(futs):
                variant, n_seg, row = fut.result()
                rows_map[(variant, n_seg)] = row
        return [rows_map[(v, n)] for n in budgets for v in ("baseline", "forum_opt")]

    return [_eval_pair(job)[2] for job in jobs]


def run_rsi_comparison(
    dev_samples: list[dict],
    sealed_samples: list[dict],
    llm_call,
    budget: int = DEFAULT_RSI_BUDGET,
    cache_dir: str | Path | None = None,
    max_workers: int = 1,
    collect_details: bool = False,
    include_m5_sweep: bool = False,
) -> dict:
    """Run matched-budget Independent vs Iterative (Forum OFF vs ON) and freeze before Sealed eval."""
    starter = deepcopy(CONDITION_PRESETS["M1_baseline_bm25"])
    proposals = list(MUTATION_CATALOG)[:budget]
    t0 = time.perf_counter()

    dev_memories, sealed_memories = _extract_dev_and_sealed(
        dev_samples, sealed_samples, llm_call, cache_dir=cache_dir, max_workers=max_workers
    )

    matrix_configs = deepcopy(CONDITION_PRESETS)
    dev_matrix = {}
    for name, cfg in matrix_configs.items():
        t_c = time.perf_counter()
        res = evaluate_condition(
            cfg,
            dev_samples,
            llm_call,
            shared_memories=dev_memories,
            update_forum_outcomes=True,
            max_workers=max_workers,
            return_records=collect_details,
        )
        dev_matrix[name] = res
        print(
            f"[dev-matrix] {name}: f1={res['overall_f1']:.4f}, avg_seg={res['avg_segments']:.2f} ({time.perf_counter() - t_c:.1f}s)",
            file=sys.stderr,
            flush=True,
        )

    starter_dev = dev_matrix["M1_baseline_bm25"]["overall_f1"]

    ind_best_cfg = deepcopy(starter)
    ind_best_score = starter_dev
    ind_history = []
    for name in proposals:
        cand = apply_config_mutation(starter, name)
        res = evaluate_condition(
            cand,
            dev_samples,
            llm_call,
            shared_memories=dev_memories,
            max_workers=max_workers,
        )
        score = res["overall_f1"]
        ind_history.append({"mutation": name, "dev_f1": round(score, 4), "avg_segments": round(res["avg_segments"], 2)})
        print(f"[rsi-ind] {name}: dev_f1={score:.4f}", file=sys.stderr, flush=True)
        if score > ind_best_score:
            ind_best_score = score
            ind_best_cfg = cand

    def _run_iterative(use_shared_forum: bool) -> dict:
        curr_cfg = deepcopy(starter)
        curr_score = starter_dev
        ledger = MemoryForumLedger() if use_shared_forum else None
        hist = []
        tag = "rsi-it-forum" if use_shared_forum else "rsi-it-noforum"
        for name in proposals:
            cand = apply_config_mutation(curr_cfg, name)
            res = evaluate_condition(
                cand,
                dev_samples,
                llm_call,
                shared_memories=dev_memories,
                forum_ledger=ledger,
                update_forum_outcomes=use_shared_forum,
                max_workers=max_workers,
            )
            score = res["overall_f1"]
            kept = score > curr_score
            print(f"[{tag}] {name}: dev_f1={score:.4f} kept={kept}", file=sys.stderr, flush=True)
            hist.append(
                {
                    "mutation": name,
                    "dev_f1": round(score, 4),
                    "kept": kept,
                    "avg_segments": round(res["avg_segments"], 2),
                }
            )
            if kept:
                curr_cfg = cand
                curr_score = score
        return {"final_config": curr_cfg, "dev_f1": curr_score, "history": hist, "ledger": ledger}

    it_no_forum = _run_iterative(use_shared_forum=False)
    it_forum = _run_iterative(use_shared_forum=True)

    sealed_matrix = {}
    sealed_full = {}
    sealed_records_map: dict[str, list[dict]] = {}
    for name, cfg in matrix_configs.items():
        s_res = evaluate_condition(
            cfg,
            sealed_samples,
            llm_call,
            shared_memories=sealed_memories,
            forum_ledger=None,
            update_forum_outcomes=False,
            max_workers=max_workers,
            return_records=collect_details,
        )
        d_f1 = dev_matrix[name]["overall_f1"]
        s_f1 = s_res["overall_f1"]
        sealed_matrix[name] = {
            "dev_f1": round(d_f1, 4),
            "sealed_f1": round(s_f1, 4),
            "gap_dev_minus_sealed": round(overfitting_gap(d_f1, s_f1), 4),
            "avg_segments": round(s_res["avg_segments"], 2),
            "dev_forum_outcome_votes": dev_matrix[name]["forum_outcome_votes"],
            "sealed_forum_outcome_votes": s_res["forum_outcome_votes"],
        }
        if collect_details:
            sealed_records_map[name] = s_res.pop("records", [])
            dev_copy = dict(dev_matrix[name])
            dev_copy.pop("records", None)
            sealed_full[name] = {"dev": dev_copy, "sealed": s_res}

    rsi_summary = {}
    rsi_details = {}
    for label, cfg, d_f1, dev_ledger in [
        ("independent", ind_best_cfg, ind_best_score, None),
        ("iterative_no_forum", it_no_forum["final_config"], it_no_forum["dev_f1"], None),
        ("iterative_forum", it_forum["final_config"], it_forum["dev_f1"], it_forum["ledger"]),
    ]:
        # Sealed evaluation is strictly zero-label-leakage: never update outcomes or forward Dev ledger
        s_res = evaluate_condition(
            cfg,
            sealed_samples,
            llm_call,
            shared_memories=sealed_memories,
            forum_ledger=None,
            update_forum_outcomes=False,
            max_workers=max_workers,
            return_records=collect_details,
        )
        dev_votes = sum(u + d for u, d in dev_ledger.outcome_votes.values()) if dev_ledger is not None else 0
        rsi_summary[label] = {
            "final_condition": cfg.condition_name,
            "dev_f1": round(d_f1, 4),
            "sealed_f1": round(s_res["overall_f1"], 4),
            "gap_dev_minus_sealed": round(overfitting_gap(d_f1, s_res["overall_f1"]), 4),
            "dev_forum_outcome_votes": dev_votes,
            "sealed_forum_outcome_votes": s_res["forum_outcome_votes"],
        }
        if collect_details:
            s_res.pop("records", None)
            info = {
                "final_config": asdict(cfg),
                "dev_f1": round(d_f1, 4),
                "sealed": s_res,
                "sealed_forum_outcome_votes": s_res["forum_outcome_votes"],
            }
            if dev_ledger is not None:
                collapsed_n = sum(1 for cid in dev_ledger.outcome_votes if dev_ledger.is_collapsed(cid))
                info["forum_stats"] = {
                    "scope": "dev_outer_loop_only",
                    "self_citations": len(dev_ledger.self_citations),
                    "outcome_events": len(dev_ledger.outcome_events),
                    "outcome_votes": dev_votes,
                    "tracked_memories": len(dev_ledger.outcome_votes),
                    "collapsed_memories": collapsed_n,
                }
            rsi_details[label] = info

    protocol = {
        "dev_split": {"indices": list(DEV_INDICES), "update_forum_outcomes": True},
        "sealed_split": {
            "indices": list(SEALED_INDICES),
            "update_forum_outcomes": False,
            "dev_ledger_forwarded": False,
            "zero_label_leakage": True,
            "effective_forum_outcome_votes": {
                "matrix": {k: v["sealed_forum_outcome_votes"] for k, v in sealed_matrix.items()},
                "rsi_outer_loop": {k: v["sealed_forum_outcome_votes"] for k, v in rsi_summary.items()},
            },
        },
    }
    out: dict = {
        "evaluation_protocol": protocol,
        "matrix_m0_m5": sealed_matrix,
        "rsi_outer_loop": rsi_summary,
        "independent_history": ind_history,
        "iterative_no_forum_history": it_no_forum["history"],
        "iterative_forum_history": it_forum["history"],
    }
    if include_m5_sweep:
        sweep_rows = run_m5_budget_sweep(
            dev_samples,
            sealed_samples,
            llm_call,
            dev_memories=dev_memories,
            sealed_memories=sealed_memories,
            max_workers=max_workers,
        )
        out["m5_budget_sweep"] = sweep_rows
        protocol["sealed_split"]["effective_forum_outcome_votes"]["m5_budget_sweep"] = {
            r["condition"]: r["sealed_forum_outcome_votes"] for r in sweep_rows
        }
    if collect_details:
        m1_scores = [r["f1"] for r in sealed_records_map.get("M1_baseline_bm25", [])]
        bootstrap_vs_m1 = {
            name: _paired_bootstrap_ci([r["f1"] for r in recs], m1_scores)
            for name, recs in sealed_records_map.items()
            if name != "M1_baseline_bm25" and m1_scores
        }
        out["matrix_details"] = sealed_full
        out["rsi_details"] = rsi_details
        out["bootstrap_vs_m1_sealed"] = bootstrap_vs_m1
        out["failure_traces"] = _extract_failure_traces(sealed_records_map)
        out["meta"] = {
            "wall_seconds": round(time.perf_counter() - t0, 2),
            "dev_memories": len(dev_memories),
            "sealed_memories": len(sealed_memories),
            "dev_qa_count": sum(len(s["qa_pairs"]) for s in dev_samples),
            "sealed_qa_count": sum(len(s["qa_pairs"]) for s in sealed_samples),
            "budget": budget,
            "max_workers": max_workers,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="Run zero-API-cost deterministic offline verification")
    parser.add_argument(
        "--backend",
        choices=["mock", "deepseek"],
        default=None,
        help="LLM backend ('mock' or 'deepseek')",
    )
    parser.add_argument("--max-qa", type=int, default=None, help="Max QA per conversation (omit for full split)")
    parser.add_argument("--budget", type=int, default=DEFAULT_RSI_BUDGET)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Concurrency for independent/DAG calls")
    parser.add_argument("--cache-dir", type=str, default="", help="Incremental extraction cache directory")
    parser.add_argument("--out", type=str, default="", help="Optional JSON summary output path")
    parser.add_argument("--details", action="store_true", help="Include per-category breakdown, CIs, and failure traces")
    parser.add_argument("--sweep-m5", action="store_true", help="Run M5 relaxed budget (6/8/10/12) & forum-aware sweep")
    args = parser.parse_args()

    backend = args.backend or ("mock" if args.mock else "")
    if backend not in ("mock", "deepseek"):
        raise SystemExit(
            "Specify --mock for zero-cost offline verification or --backend deepseek after budget approval."
        )

    dev_samples = load_conversations(sample_indices=DEV_INDICES, max_qa_per_sample=args.max_qa)
    sealed_samples = load_conversations(sample_indices=SEALED_INDICES, max_qa_per_sample=args.max_qa)

    cache_dir = args.cache_dir or (
        str(Path(__file__).resolve().parent / "extract_cache") if backend == "deepseek" else ""
    )

    if backend == "mock":
        llm_call = deterministic_mock_llm
        workers = 1
        client_obj = None
    else:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpx2").setLevel(logging.WARNING)
        from cosmo_memory_a5.llm_client import build_deepseek_llm

        client_obj = build_deepseek_llm()
        llm_call = client_obj
        workers = max(1, args.workers)

    summary = run_rsi_comparison(
        dev_samples,
        sealed_samples,
        llm_call,
        budget=args.budget,
        cache_dir=cache_dir or None,
        max_workers=workers,
        collect_details=args.details or (backend == "deepseek"),
        include_m5_sweep=args.sweep_m5,
    )
    if client_obj is not None:
        summary.setdefault("meta", {})
        summary["meta"]["model"] = client_obj.model
        summary["meta"]["base_url"] = client_obj.base_url
        summary["meta"]["reasoning_effort"] = client_obj.reasoning_effort
        summary["meta"]["llm_usage"] = client_obj.snapshot_stats()
        client_obj.close()

    rendered = json.dumps(summary, indent=2, ensure_ascii=False)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
