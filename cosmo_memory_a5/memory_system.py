"""Unified MemorySystem supporting M0-M5 ablations and the RSI-Exam contract.

Contract preserved:
    build_memory_system(llm_call) -> object with .ingest(sessions) and .answer(question, question_time="")
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from cosmo_memory_a5.memsys.answering import generate_answer
from cosmo_memory_a5.memsys.cosmo_chain import CosmoConfig, split_and_merge_chain
from cosmo_memory_a5.memsys.extractor import MemoryExtractor
from cosmo_memory_a5.memsys.forum_gate import MemoryForumLedger, memory_id
from cosmo_memory_a5.memsys.retrieval import MemoryIndex, format_context

# 来源：PROPOSAL_AND_PLAN.md §四受控对比矩阵（M1沿用 baseline_locomo k=5, max=8；M2长链 k=15, max=15；M3/M4/M5受控检索 k=10）
BASELINE_TOP_K = 5
BASELINE_MAX_ITEMS = 8
LONG_CHAIN_TOP_K = 15
LONG_CHAIN_MAX_ITEMS = 15
CONTROLLED_TOP_K = 10
COSMO_MAX_SEGMENTS = 6


@dataclass
class MemorySystemConfig:
    condition_name: str = "M1_baseline_bm25"
    memory_enabled: bool = True
    top_k: int = BASELINE_TOP_K
    max_items: int = BASELINE_MAX_ITEMS
    use_forum: bool = False
    drop_collapsed: bool = False
    use_cosmo: bool = False
    cosmo_max_segments: int = COSMO_MAX_SEGMENTS
    # 来源：SPEC（cosmo_chain.py 默认冗余合并阈值 0.55）
    cosmo_merge_jaccard: float = 0.55
    forum_aware_cosmo: bool = False
    protect_top_relevance: int = 0
    forum_protect_top_k: int = 0
    answer_mode: str = "standard"


CONDITION_PRESETS: dict[str, MemorySystemConfig] = {
    "M0_no_memory": MemorySystemConfig(
        condition_name="M0_no_memory",
        memory_enabled=False,
        top_k=0,
        max_items=0,
        use_forum=False,
        use_cosmo=False,
        answer_mode="no_memory",
    ),
    "M1_baseline_bm25": MemorySystemConfig(
        condition_name="M1_baseline_bm25",
        memory_enabled=True,
        top_k=BASELINE_TOP_K,
        max_items=BASELINE_MAX_ITEMS,
        use_forum=False,
        use_cosmo=False,
        answer_mode="standard",
    ),
    "M2_long_chain_raw": MemorySystemConfig(
        condition_name="M2_long_chain_raw",
        memory_enabled=True,
        top_k=LONG_CHAIN_TOP_K,
        max_items=LONG_CHAIN_MAX_ITEMS,
        use_forum=False,
        use_cosmo=False,
        answer_mode="long_chain",
    ),
    "M3_memory_forum": MemorySystemConfig(
        condition_name="M3_memory_forum",
        memory_enabled=True,
        top_k=CONTROLLED_TOP_K,
        max_items=BASELINE_MAX_ITEMS,
        use_forum=True,
        drop_collapsed=True,
        use_cosmo=False,
        answer_mode="standard",
    ),
    "M4_cosmo_split_merge": MemorySystemConfig(
        condition_name="M4_cosmo_split_merge",
        memory_enabled=True,
        top_k=CONTROLLED_TOP_K,
        max_items=COSMO_MAX_SEGMENTS,
        use_forum=False,
        use_cosmo=True,
        cosmo_max_segments=COSMO_MAX_SEGMENTS,
        answer_mode="short_chain",
    ),
    "M5_forum_cosmo": MemorySystemConfig(
        condition_name="M5_forum_cosmo",
        memory_enabled=True,
        top_k=CONTROLLED_TOP_K,
        max_items=COSMO_MAX_SEGMENTS,
        use_forum=True,
        drop_collapsed=True,
        use_cosmo=True,
        cosmo_max_segments=COSMO_MAX_SEGMENTS,
        answer_mode="short_chain",
    ),
}


class MemorySystem:
    def __init__(
        self,
        llm_call,
        config: MemorySystemConfig | None = None,
        forum_ledger: MemoryForumLedger | None = None,
    ):
        self.llm_call = llm_call
        self.config = config or CONDITION_PRESETS["M5_forum_cosmo"]
        self.extractor = MemoryExtractor(llm_call)
        self.memories: list[dict] = []
        self.index: MemoryIndex | None = None
        self.forum = forum_ledger or MemoryForumLedger()
        self.traces: list[dict] = []
        self.retrieval_calls = 0

    def ingest(self, sessions):
        if not self.config.memory_enabled:
            self.memories = []
            self.index = None
            return
        cache_dir = os.environ.get("MEMSYS_CACHE_DIR") or None
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        mems, _ = self.extractor.extract_sessions(
            [tuple(s) for s in sessions],
            cache_dir=cache_dir,
        )
        self.memories.extend(mems)
        self.index = MemoryIndex(self.memories)

    def answer(self, question: str, question_time: str = "") -> str:
        if not self.config.memory_enabled:
            ans = generate_answer(self.llm_call, question, "", mode="no_memory")
            self.traces.append({"question": question, "segments": 0, "cited_ids": []})
            return ans

        self.retrieval_calls += 1
        hits = self.index.search(question, top_k=self.config.top_k) if self.index else []
        if not hits:
            self.traces.append({"question": question, "segments": 0, "cited_ids": []})
            return "unknown"
        hits = [{**m, "_bm25_rank": idx} for idx, m in enumerate(hits)]

        if self.config.use_forum:
            hits = self.forum.rerank(
                hits,
                drop_collapsed=self.config.drop_collapsed,
                protect_top_k=self.config.forum_protect_top_k,
            )
            for mem in hits:
                self.forum.record_self_citation(mem, question)

        cosmo_stats = None
        if self.config.use_cosmo:
            cosmo_cfg = CosmoConfig(
                max_segments=self.config.cosmo_max_segments,
                merge_jaccard=self.config.cosmo_merge_jaccard,
                forum_aware=self.config.forum_aware_cosmo,
                protect_top_relevance=self.config.protect_top_relevance,
            )
            hits, cosmo_stats = split_and_merge_chain(question, hits, self.index, cosmo_cfg)

        selected = hits[: self.config.max_items]
        context = format_context(selected, max_items=self.config.max_items)
        ans = generate_answer(self.llm_call, question, context, mode=self.config.answer_mode)
        self.traces.append(
            {
                "question": question,
                "segments": len(selected),
                "cited_ids": [memory_id(m) for m in selected],
                "cosmo": cosmo_stats,
            }
        )
        return ans

    def record_last_outcome(self, vote: int, context: str = "") -> None:
        """Apply external outcome feedback (+1 / -1) to the memories cited in the last answer."""
        if not self.traces or not self.config.use_forum:
            return
        for cid in self.traces[-1]["cited_ids"]:
            self.forum.record_outcome(cid, vote, context=context)


def build_memory_system(llm_call, condition: str = "M5_forum_cosmo") -> MemorySystem:
    cfg = CONDITION_PRESETS.get(condition, CONDITION_PRESETS["M5_forum_cosmo"])
    return MemorySystem(llm_call, config=cfg)
