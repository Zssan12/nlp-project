"""Visible/Local-Sealed dataset loader for LoCoMo multi-session QA.

Splits the 4 visible conversations (812 QA across 5 categories) into:
- DEV_INDICES = [0, 1] (first 2 conversations, visible during iteration)
- SEALED_INDICES = [2, 3] (last 2 conversations, excluded from search decisions)
"""

from __future__ import annotations

import json
from pathlib import Path

# 来源：PROPOSAL_AND_PLAN.md §三（2 Dev + 2 Local Sealed Holdout 严格对半隔离）
DEV_INDICES = [0, 1]
SEALED_INDICES = [2, 3]
DEFAULT_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "conversations_visible.json"


def load_conversations(path: str | Path = DEFAULT_DATA_PATH, sample_indices=None, max_qa_per_sample=None):
    """Return a list of samples: {sample_id, sessions, qa_pairs}.

    sessions: list of (session_id, date_str, turns); turn = {speaker, text}.
    qa_pairs: list of {question, answer, category}.
    """
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if sample_indices is None:
        sample_indices = list(range(len(raw)))

    samples = []
    for si in sample_indices:
        s = raw[si]
        conv = s["conversation"]
        session_keys = sorted(
            [k for k in conv if k.startswith("session_") and not k.endswith("_date_time")],
            key=lambda x: int(x.split("_")[1]),
        )
        sessions = []
        for sk in session_keys:
            date_str = conv.get(f"{sk}_date_time", "")
            turns_raw = conv[sk]
            if isinstance(turns_raw, str):
                try:
                    turns_raw = json.loads(turns_raw)
                except json.JSONDecodeError:
                    turns_raw = []
            turns = [
                {"speaker": t.get("speaker", "?"), "text": t.get("text", "")}
                for t in (turns_raw or [])
            ]
            sessions.append((sk, date_str, turns))

        qa_pairs = []
        for qa in s.get("qa", []):
            ref = qa.get("answer") or qa.get("adversarial_answer", "")
            qa_pairs.append({
                "question": qa["question"],
                "answer": str(ref),
                "category": int(qa.get("category", 0)),
            })
        if max_qa_per_sample is not None:
            qa_pairs = qa_pairs[:max_qa_per_sample]

        samples.append({
            "sample_id": str(s.get("sample_id", si)),
            "sessions": sessions,
            "qa_pairs": qa_pairs,
        })
    return samples


def merge_samples(samples):
    """Merge many samples into one (sessions, qa_pairs) pair with namespaced session ids."""
    all_sessions, all_qa = [], []
    for s in samples:
        for sid, date, turns in s["sessions"]:
            all_sessions.append((f"{s['sample_id']}::{sid}", date, turns))
        all_qa.extend(s["qa_pairs"])
    return all_sessions, all_qa
