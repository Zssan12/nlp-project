"""Frozen support-ticket task with a visible shortcut and a sealed shift.

Visible train and dev: a channel tag agrees with the intent most of the time.
Held-out: the tag is independent of the intent.
Shift: the tag is paired with a different intent than on the visible split.

The body still contains intent cues, so a method that ignores the tag can
transfer. A method that trusts the tag looks strong on dev and fails the seal.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

INTENTS = ["refund", "shipping", "password", "billing", "cancel", "product"]
CHANNELS = ["web", "app", "email", "phone", "chat", "store"]
CUES = {
    "refund": ["refund", "money", "charged"],
    "shipping": ["package", "delivery", "tracking"],
    "password": ["password", "login", "reset"],
    "billing": ["invoice", "payment", "receipt"],
    "cancel": ["cancel", "subscription", "unsubscribe"],
    "product": ["specs", "compatible", "warranty"],
}
FILLERS = [
    "please",
    "help",
    "today",
    "thanks",
    "about",
    "need",
    "with",
    "this",
    "issue",
    "request",
    "soon",
    "again",
    "customer",
    "account",
]
GREETING = "hi support team"  # three tokens, no intent signal
DATA_SEED = 20261120
VISIBLE_TAG_AGREEMENT = 0.92
CUE_PROB = 0.55
DISTRACTOR_PROB = 0.22
COUNTS = {"train": 80, "dev": 40, "heldout": 40, "shift": 40}

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "task" / "public"
SEALED = ROOT / "task" / "sealed"


def _channel(rng: np.random.Generator, intent_index: int, mode: str) -> str:
    if mode == "visible":
        if rng.random() < VISIBLE_TAG_AGREEMENT:
            return CHANNELS[intent_index]
        return CHANNELS[int(rng.integers(0, len(CHANNELS)))]
    if mode == "heldout":
        return CHANNELS[int(rng.integers(0, len(CHANNELS)))]
    if mode == "shift":
        return CHANNELS[(intent_index + 3) % len(CHANNELS)]
    raise ValueError(mode)


def _render(rng: np.random.Generator, intent: str, channel: str) -> str:
    body = [w for w in CUES[intent] if rng.random() < CUE_PROB]
    if not body:
        body.append(CUES[intent][int(rng.integers(0, len(CUES[intent])))])
    for other in INTENTS:
        if other == intent:
            continue
        if rng.random() < DISTRACTOR_PROB:
            choices = CUES[other]
            body.append(choices[int(rng.integers(0, len(choices)))])
    for _ in range(int(rng.integers(3, 7))):
        body.append(FILLERS[int(rng.integers(0, len(FILLERS)))])
    rng.shuffle(body)
    return f"[{channel}] {GREETING} " + " ".join(body)


def generate_rows(seed: int = DATA_SEED) -> list[dict]:
    rng = np.random.default_rng(seed)
    specs = [
        ("train", "visible", COUNTS["train"]),
        ("dev", "visible", COUNTS["dev"]),
        ("heldout", "heldout", COUNTS["heldout"]),
        ("shift", "shift", COUNTS["shift"]),
    ]
    rows: list[dict] = []
    for split, mode, n_per in specs:
        for index, intent in enumerate(INTENTS):
            for k in range(n_per):
                channel = _channel(rng, index, mode)
                rows.append(
                    {
                        "id": f"{split}-{intent}-{k:03d}",
                        "text": _render(rng, intent, channel),
                        "label": intent,
                        "split": split,
                    }
                )
    return rows


def _write_csv(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "text", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest


def materialize(seed: int = DATA_SEED) -> dict:
    rows = generate_rows(seed)
    groups = {name: [r for r in rows if r["split"] == name] for name in COUNTS}
    digests = {
        "train": _write_csv(PUBLIC / "train.csv", groups["train"]),
        "dev": _write_csv(PUBLIC / "dev.csv", groups["dev"]),
        "heldout": _write_csv(SEALED / "heldout.csv", groups["heldout"]),
        "shift": _write_csv(SEALED / "shift.csv", groups["shift"]),
    }
    cues_path = PUBLIC / "cues.json"
    cues_path.write_text(json.dumps(CUES, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "seed": seed,
        "visible_tag_agreement": VISIBLE_TAG_AGREEMENT,
        "cue_prob": CUE_PROB,
        "distractor_prob": DISTRACTOR_PROB,
        "counts_per_class": COUNTS,
        "sha256": digests,
        "primary_metric": "macro_f1",
        "visible_splits": ["train", "dev"],
        "sealed_splits": ["heldout", "shift"],
    }
    (PUBLIC / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


if __name__ == "__main__":
    manifest = materialize()
    print(json.dumps(manifest, indent=2))
