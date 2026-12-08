"""CoSMo-inspired Split-Merge structural optimizer for memory/reasoning chains.

Reference: Gui, Wang et al. (USTC MIRA Lab, ICML 2026),
"Short Chains, Deep Thoughts: Balancing Reasoning Efficiency and Intra-Segment
Capability via Split-Merge Optimization" (arXiv:2602.03141).

Decouples chain segment count (N) from intra-segment depth:
1. MERGE: collapses semantically redundant/overlapping memory segments while
   preserving distinct timestamps, locations, and entities.
2. SPLIT: detects uncovered query entity/temporal anchors (multi-hop bridge gap)
   and pulls targeted bridge memories within the segment budget.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ENTITY_RE = re.compile(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*\b")

# 来源：PROPOSAL_AND_PLAN.md §四 M4/M5 段级预算（沿用紧凑短链 6 段上限）
DEFAULT_MAX_SEGMENTS = 6
# 来源：SPEC（CoSMo §4.1-4.2 相邻语义冗余合并阈值，用于离线可复现合并判定）
DEFAULT_MERGE_JACCARD = 0.55
# 来源：SPEC（CoSMo §4.1 桥接补全最大新增段数，避免退化为长链）
DEFAULT_MAX_SPLIT_ADDS = 2
# 来源：forum_gate.py:18（沿用新条初始赞数 SELF_UPS=1，用于识别已获外部正向验证的记忆）
DEFAULT_SELF_UPS = 1


@dataclass
class CosmoConfig:
    max_segments: int = DEFAULT_MAX_SEGMENTS
    merge_jaccard: float = DEFAULT_MERGE_JACCARD
    max_split_adds: int = DEFAULT_MAX_SPLIT_ADDS
    enable_merge: bool = True
    enable_split: bool = True
    forum_aware: bool = False
    protect_top_relevance: int = 0


def _segment_priority(seg: dict) -> tuple[int, float, int]:
    """Higher-priority key (smaller tuple = stronger) for forum-aware primary selection."""
    forum = seg.get("_forum") or {}
    ups = int(forum.get("ups", DEFAULT_SELF_UPS))
    downs = int(forum.get("downs", 0))
    wilson = float(forum.get("wilson", 0.0))
    is_verified_positive = 0 if (ups > DEFAULT_SELF_UPS and ups > downs) else 1
    bm25_rank = int(seg.get("_bm25_rank", 9999))
    return (is_verified_positive, -wilson, bm25_rank)


def _is_protected_segment(seg: dict, protect_top_relevance: int) -> bool:
    """Return True if segment has verified positive forum support or top BM25 anchor status."""
    forum = seg.get("_forum") or {}
    if forum.get("collapsed"):
        return False
    ups = int(forum.get("ups", DEFAULT_SELF_UPS))
    downs = int(forum.get("downs", 0))
    if ups > DEFAULT_SELF_UPS and ups > downs:
        return True
    if protect_top_relevance > 0 and "_bm25_rank" in seg:
        return int(seg["_bm25_rank"]) < protect_top_relevance
    return False


def _content_tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _merge_two(primary: dict, redundant: dict, forum_aware: bool = False) -> dict:
    """Merge redundant segment into primary while preserving distinct metadata."""
    if forum_aware and _segment_priority(redundant) < _segment_priority(primary):
        primary, redundant = redundant, primary
    merged = dict(primary)
    p_text = primary.get("content", "").strip()
    r_text = redundant.get("content", "").strip()
    if r_text and r_text not in p_text:
        p_toks = _content_tokens(p_text)
        extra_clauses = [
            sent.strip()
            for sent in re.split(r"(?<=[.!?])\s+", r_text)
            if sent.strip() and _jaccard(p_toks, _content_tokens(sent)) < DEFAULT_MERGE_JACCARD
        ]
        if extra_clauses:
            merged["content"] = f"{p_text} {' '.join(extra_clauses)}".strip()
    merged["persons"] = list(dict.fromkeys([*primary.get("persons", []), *redundant.get("persons", [])]))
    merged["entities"] = list(dict.fromkeys([*primary.get("entities", []), *redundant.get("entities", [])]))
    merged["keywords"] = list(dict.fromkeys([*primary.get("keywords", []), *redundant.get("keywords", [])]))
    if not merged.get("timestamp") and redundant.get("timestamp"):
        merged["timestamp"] = redundant["timestamp"]
    if "_bm25_rank" in primary or "_bm25_rank" in redundant:
        merged["_bm25_rank"] = min(
            int(primary.get("_bm25_rank", 9999)),
            int(redundant.get("_bm25_rank", 9999)),
        )
    merged["_merged_from"] = merged.get("_merged_from", 1) + 1
    return merged


def _uncovered_anchors(question: str, memories: list[dict]) -> list[str]:
    """Identify capitalized entities or 4-digit years in question missing from current chain."""
    anchors = _ENTITY_RE.findall(question) + re.findall(r"\b(?:19|20)\d{2}\b", question)
    seen = []
    for a in anchors:
        if a not in seen:
            seen.append(a)
    corpus = " ".join(m.get("content", "") for m in memories).lower()
    return [a for a in seen if a.lower() not in corpus]


def split_and_merge_chain(
    question: str,
    retrieved: list[dict],
    index,
    config: CosmoConfig | None = None,
) -> tuple[list[dict], dict]:
    """Apply CoSMo Split-Merge to retrieved evidence segments within max_segments."""
    cfg = config or CosmoConfig()
    raw_count = len(retrieved)
    chain = [dict(m) for m in retrieved]
    merged_count = 0

    # Phase 1: MERGE semantically redundant segments
    if cfg.enable_merge and len(chain) > 1:
        compact: list[dict] = []
        compact_tokens: list[set[str]] = []
        for seg in chain:
            toks = _content_tokens(seg.get("content", ""))
            matched_idx = None
            for idx, existing_toks in enumerate(compact_tokens):
                if _jaccard(toks, existing_toks) >= cfg.merge_jaccard:
                    matched_idx = idx
                    break
            if matched_idx is not None:
                compact[matched_idx] = _merge_two(compact[matched_idx], seg, forum_aware=cfg.forum_aware)
                compact_tokens[matched_idx] = _content_tokens(compact[matched_idx].get("content", ""))
                merged_count += 1
            else:
                compact.append(seg)
                compact_tokens.append(toks)
        chain = compact

    # Phase 2: SPLIT missing multi-hop bridge anchors
    split_added = 0
    if cfg.enable_split and index is not None and len(chain) < cfg.max_segments:
        existing_contents = {m.get("content", "") for m in chain}
        missing = _uncovered_anchors(question, chain)
        for anchor in missing:
            if split_added >= cfg.max_split_adds or len(chain) >= cfg.max_segments:
                break
            bridge_hits = index.search(anchor, top_k=2)
            for hit in bridge_hits:
                if hit.get("content", "") not in existing_contents:
                    chain.append(dict(hit))
                    existing_contents.add(hit.get("content", ""))
                    split_added += 1
                    break

    # Phase 3: Enforce segment budget N <= max_segments (protecting high-score & anchor memories when enabled)
    protected_kept = 0
    if (cfg.forum_aware or cfg.protect_top_relevance > 0) and len(chain) > cfg.max_segments:
        protected_idx = [
            i for i, seg in enumerate(chain) if _is_protected_segment(seg, cfg.protect_top_relevance)
        ]
        chosen_idx = set(protected_idx[: cfg.max_segments])
        for i in range(len(chain)):
            if len(chosen_idx) >= cfg.max_segments:
                break
            chosen_idx.add(i)
        protected_kept = len(protected_idx[: cfg.max_segments])
        chain = [chain[i] for i in sorted(chosen_idx)]
    else:
        chain = chain[: cfg.max_segments]
        if cfg.forum_aware or cfg.protect_top_relevance > 0:
            protected_kept = sum(
                1 for seg in chain if _is_protected_segment(seg, cfg.protect_top_relevance)
            )
    stats = {
        "raw_segments": raw_count,
        "merged_count": merged_count,
        "split_added": split_added,
        "protected_kept": protected_kept,
        "final_segments": len(chain),
    }
    return chain, stats
