"""Memory Forum outcome-gated scoring and folding.

Ported directly from local Memory Forum (`~/.cc-connect-maomao/data/gate/forum_scores.py`):
- Separates self-reported citations (`by="self"`, logged only, no score impact)
  from external outcome feedback (`by="outcome"`, +1 / -1).
- Uses Reddit Wilson lower-bound confidence ranking (Z=1.281551565545, 80% confidence)
  with initial author upvote SELF_UPS=1 and collapse threshold MIN_SCORE=-4.
- Supports `gate_enabled=False` (Memory-Off / Unfiltered control).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

# 来源：forum_scores.py:27（沿用 Reddit link.py:1374 新条自带 1 赞）
SELF_UPS = 1
# 来源：forum_scores.py:28（沿用 Reddit account.py:87 pref_min_comment_score 折叠阈值）
MIN_SCORE = -4
# 来源：forum_scores.py:29（沿用 Reddit _sorts.pyx:78 80% Wilson 置信度）
WILSON_Z = 1.281551565545


def memory_id(memory: dict) -> str:
    """Stable 10-char content identifier mirroring ctxsvc.exp_id."""
    raw = f"{memory.get('session_id', '')}|{memory.get('content', '')}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]


def wilson_confidence(ups: int, downs: int) -> float:
    """Reddit Wilson lower-bound confidence (forum_scores.py:70-80)."""
    n = ups + downs
    if n == 0:
        return 0.0
    p = float(ups) / n
    z2 = WILSON_Z * WILSON_Z
    left = p + z2 / (2 * n)
    right = WILSON_Z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    under = 1 + z2 / n
    return (left - right) / under


@dataclass
class MemoryForumLedger:
    """In-memory / serializable forum vote ledger separating self-citations vs outcome votes."""

    outcome_votes: dict[str, list[int]] = field(default_factory=dict)
    self_citations: list[dict] = field(default_factory=list)
    outcome_events: list[dict] = field(default_factory=list)

    def record_self_citation(self, mem: dict, query: str) -> str:
        """Record `by="self"` citation; never alters ups/downs."""
        cid = memory_id(mem)
        self.self_citations.append({"id": cid, "by": "self", "query": query})
        return cid

    def record_outcome(self, cid: str, vote: int, context: str = "") -> None:
        """Record external outcome signal (`by="outcome"`, +1 success / -1 error)."""
        if vote not in (1, -1):
            raise ValueError(f"vote must be +1 or -1, got {vote}")
        bucket = self.outcome_votes.setdefault(cid, [0, 0])
        if vote == 1:
            bucket[0] += 1
        else:
            bucket[1] += 1
        self.outcome_events.append({"id": cid, "by": "outcome", "vote": vote, "context": context})

    def counts(self, cid: str) -> tuple[int, int]:
        u, d = self.outcome_votes.get(cid, (0, 0))
        return u + SELF_UPS, d

    def is_collapsed(self, cid: str) -> bool:
        u, d = self.counts(cid)
        return (u - d) < MIN_SCORE

    def rank_key(
        self,
        mem: dict,
        relevance_rank: int,
        protect_top_k: int = 0,
    ) -> tuple[bool, int, float, int]:
        """Sort non-collapsed items first, protecting top BM25 anchors from single-miss demotion."""
        cid = memory_id(mem)
        u, d = self.counts(cid)
        collapsed = self.is_collapsed(cid)
        bm25_rank = mem.get("_bm25_rank", relevance_rank)
        # 来源：经验保护策略——若开启 protect_top_k，未折叠的高相关首条(bm25_rank < protect_top_k)
        # 在仅受少量误伤(净分 >= -1 且 downs <= 2)时保底不被未验证低相关条挤出预算，而明显正向高分条(u > SELF_UPS 且 u > d)仍优先
        if protect_top_k > 0 and not collapsed:
            if u > SELF_UPS and u > d:
                tier = 0
            elif bm25_rank < protect_top_k and (u - d) >= 0:
                tier = 1
            else:
                tier = 2
        else:
            tier = 0
        return (collapsed, tier, -wilson_confidence(u, d), relevance_rank)

    def rerank(
        self,
        memories: list[dict],
        drop_collapsed: bool = False,
        protect_top_k: int = 0,
    ) -> list[dict]:
        """Rerank retrieved memories by Memory Forum Wilson confidence."""
        indexed = [(self.rank_key(m, idx, protect_top_k=protect_top_k), m) for idx, m in enumerate(memories)]
        indexed.sort(key=lambda pair: pair[0])
        out = []
        for (collapsed_flag, _tier, _neg_conf, _idx), mem in indexed:
            if drop_collapsed and collapsed_flag:
                continue
            item = dict(mem)
            cid = memory_id(mem)
            u, d = self.counts(cid)
            item["_forum"] = {
                "id": cid,
                "ups": u,
                "downs": d,
                "net_score": u - d,
                "wilson": round(wilson_confidence(u, d), 4),
                "collapsed": collapsed_flag,
            }
            out.append(item)
        return out
