"""Token-level F1 and generalization-gap metrics."""

from __future__ import annotations

import re
from collections import defaultdict

_PUNCT_RE = re.compile(r"[^a-z0-9\s]")

CATEGORY_NAMES = {
    1: "single_hop",
    2: "temporal",
    3: "multi_hop",
    4: "open_domain",
    5: "adversarial",
}

_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20",
    "once": "1", "twice": "2", "thrice": "3", "single": "1", "double": "2",
    "first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5",
}


def tokenize(s: str) -> list[str]:
    toks = _PUNCT_RE.sub(" ", str(s).lower()).split()
    return [_NUMBER_WORDS.get(t, t) for t in toks]


def token_f1(prediction: str, reference: str) -> float:
    p, r = tokenize(prediction), tokenize(reference)
    if not p or not r:
        return 0.0
    rc = list(r)
    c = 0
    for t in p:
        if t in rc:
            c += 1
            rc.remove(t)
    if c == 0:
        return 0.0
    pr, rec = c / len(p), c / len(r)
    return 2 * pr * rec / (pr + rec)


def evaluate_predictions(records: list[dict]) -> dict:
    """Compute overall token-F1 and per-category breakdown from {pred, gold, category}."""
    scores = []
    by_cat: dict[int, list[float]] = defaultdict(list)
    for rec in records:
        s = token_f1(rec["pred"], rec["gold"])
        scores.append(s)
        by_cat[int(rec.get("category", 0))].append(s)
    overall = sum(scores) / len(scores) if scores else 0.0
    cat_summary = {}
    for cat_id in sorted(by_cat):
        vals = by_cat[cat_id]
        name = CATEGORY_NAMES.get(cat_id, f"cat_{cat_id}")
        cat_summary[name] = {
            "f1": sum(vals) / len(vals),
            "count": len(vals),
        }
    return {
        "overall_f1": overall,
        "count": len(scores),
        "by_category": cat_summary,
    }


def overfitting_gap(dev_score: float, sealed_score: float) -> float:
    """Delta_gen = Score_dev - Score_sealed (per PROPOSAL_AND_PLAN.md)."""
    return float(dev_score) - float(sealed_score)
