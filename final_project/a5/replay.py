"""Re-score the frozen artifacts in results/summary.json.

Search is not repeated. This is the replay command for the headline table.
"""

from __future__ import annotations

import json
from pathlib import Path

from a5.data import PUBLIC, SEALED, read_rows
from a5.model import score_texts
from a5.space import REFERENCE, STARTER

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "summary.json"


def main() -> None:
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    train_rows = read_rows(PUBLIC / "train.csv")
    splits = {
        "dev": read_rows(PUBLIC / "dev.csv"),
        "heldout": read_rows(SEALED / "heldout.csv"),
        "shift": read_rows(SEALED / "shift.csv"),
    }
    configs = {
        "starter": STARTER,
        "reference": REFERENCE,
    }
    print(f"{'artifact':22s} {'dev':7s} {'heldout':7s} {'shift':7s}")
    for name, config in configs.items():
        scores = {split: score_texts(config, train_rows, rows)["macro_f1"] for split, rows in splits.items()}
        print(f"{name:22s} {scores['dev']:.4f}  {scores['heldout']:.4f}  {scores['shift']:.4f}")
        for split, value in scores.items():
            saved = summary[name][split]
            if abs(saved - value) > 1e-9:
                raise SystemExit(f"replay mismatch for {name} {split}: {value} != {saved}")
    for record in summary["per_seed"]:
        for policy in ("independent", "iterative"):
            scores = {
                split: score_texts(record[policy]["config"], train_rows, rows)["macro_f1"]
                for split, rows in splits.items()
            }
            label = f"seed{record['seed']}:{policy}"
            print(f"{label:22s} {scores['dev']:.4f}  {scores['heldout']:.4f}  {scores['shift']:.4f}")
            if abs(scores["dev"] - record[policy]["dev"]) > 1e-9:
                raise SystemExit(f"replay mismatch for {label} dev")
            if abs(scores["heldout"] - record[policy]["heldout"]) > 1e-9:
                raise SystemExit(f"replay mismatch for {label} heldout")
    print("replay matched results/summary.json")


if __name__ == "__main__":
    main()
