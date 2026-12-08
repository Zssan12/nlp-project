"""Score one frozen artifact in a fresh process.

The child sees train text and labels, and test text only. It does not receive
a path to the sealed files. The parent compares predictions with labels.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from a5.data import read_rows
from a5.model import fit_predict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    train_rows = read_rows(Path(args.train))
    test_rows = read_rows(Path(args.test))
    try:
        predictions = fit_predict(
            config,
            [row["text"] for row in train_rows],
            [row["label"] for row in train_rows],
            [row["text"] for row in test_rows],
        )
    except Exception as exc:  # a broken edit is a failed attempt, not a crash
        Path(args.out).write_text(
            json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}),
            encoding="utf-8",
        )
        return 0
    payload = {
        "ok": True,
        "predictions": [
            {"id": row["id"], "prediction": guess} for row, guess in zip(test_rows, predictions)
        ],
    }
    Path(args.out).write_text(json.dumps(payload), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
