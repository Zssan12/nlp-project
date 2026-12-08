"""Keyword (BM25 / lexical fallback) retrieval over extracted memories."""

from __future__ import annotations

import logging
import math
import re
from collections import Counter

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[^a-z0-9\s]")
# 来源：baseline_locomo/memsys/retrieval.py:35（沿用默认检索条数 top_k=5）
DEFAULT_TOP_K = 5
# 来源：baseline_locomo/memsys/retrieval.py:47（沿用默认上下文条目上限 max_items=8）
DEFAULT_MAX_ITEMS = 8


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.sub(" ", str(text).lower()).split()


class _SimpleLexicalBM25:
    """Zero-dependency BM25-like scorer used only if rank_bm25 is absent."""

    def __init__(self, corpus: list[list[str]]):
        self.corpus = corpus
        self.n_docs = len(corpus)
        self.doc_freqs: Counter[str] = Counter()
        for doc in corpus:
            for term in set(doc):
                self.doc_freqs[term] += 1
        self.avgdl = (sum(len(d) for d in corpus) / self.n_docs) if self.n_docs else 1.0

    def get_scores(self, query_toks: list[str]) -> list[float]:
        # 来源：标准 Robertson-Sparck Jones BM25 常量 k1=1.5, b=0.75
        k1 = 1.5
        b = 0.75
        scores = []
        for doc in self.corpus:
            if not doc:
                scores.append(0.0)
                continue
            tf = Counter(doc)
            dl = len(doc)
            score = 0.0
            for q in query_toks:
                if q not in tf:
                    continue
                df = self.doc_freqs[q]
                idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
                freq = tf[q]
                denom = freq + k1 * (1.0 - b + b * (dl / self.avgdl))
                score += idf * (freq * (k1 + 1.0)) / denom
            scores.append(score)
        return scores


class MemoryIndex:
    """BM25 index over a list of memory dicts."""

    def __init__(self, memories: list[dict]):
        self.memories = list(memories)
        self._bm25 = None
        corpus = [tokenize(m.get("content", "")) for m in self.memories]
        if corpus:
            try:
                from rank_bm25 import BM25Okapi

                self._bm25 = BM25Okapi(corpus)
            except ImportError:
                logger.info("rank_bm25 not installed; using built-in lexical BM25 fallback")
                self._bm25 = _SimpleLexicalBM25(corpus)

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[dict]:
        """Return top_k memories ranked by BM25 score (descending)."""
        if self._bm25 is None or not self.memories:
            return []
        toks = tokenize(query)
        if not toks:
            return []
        scores = self._bm25.get_scores(toks)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [self.memories[i] for i in order[:top_k] if scores[i] > 0]


def format_context(memories: list[dict], max_items: int = DEFAULT_MAX_ITEMS) -> str:
    """Render retrieved memories as a numbered context block."""
    lines = []
    for i, m in enumerate(memories[:max_items], 1):
        ts = m.get("timestamp") or ""
        loc = m.get("location") or ""
        tag = " ".join(x for x in (str(ts), str(loc)) if x and x != "None")
        prefix = f"[{tag}] " if tag else ""
        lines.append(f"{i}. {prefix}{m.get('content', '')}")
    return "\n".join(lines)
