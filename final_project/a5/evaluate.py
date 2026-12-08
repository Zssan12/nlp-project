"""Clean-process evaluator. Decisions use only the split passed in."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from a5.data import PUBLIC, read_rows
from a5.model import macro_f1

ROOT = Path(__file__).resolve().parents[1]


class CleanEvaluator:
    def __init__(self, train_rows: list[dict], test_rows: list[dict], split_name: str):
        self.train_rows = train_rows
        self.test_rows = test_rows
        self.split_name = split_name
        self.labels = {row["id"]: row["label"] for row in test_rows}
        self.cache: dict[str, float] = {}
        self.trainings = 0
        self.calls = 0

    def __call__(self, config: dict) -> float:
        self.calls += 1
        key = json.dumps(config, sort_keys=True)
        if key in self.cache:
            return self.cache[key]
        score = self._train_in_subprocess(config)
        self.cache[key] = score
        self.trainings += 1
        return score

    def _train_in_subprocess(self, config: dict) -> float:
        with tempfile.TemporaryDirectory(prefix="a5-eval-") as tmp:
            folder = Path(tmp)
            config_path = folder / "config.json"
            train_path = folder / "train.csv"
            test_path = folder / "test.csv"
            out_path = folder / "out.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            _write_text_csv(train_path, self.train_rows, with_labels=True)
            _write_text_csv(test_path, self.test_rows, with_labels=False)
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "a5.worker",
                    "--config",
                    str(config_path),
                    "--train",
                    str(train_path),
                    "--test",
                    str(test_path),
                    "--out",
                    str(out_path),
                ],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            if completed.returncode != 0 or not out_path.exists():
                return 0.0
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            if not payload.get("ok"):
                return 0.0
            y_true = []
            y_pred = []
            for item in payload["predictions"]:
                y_true.append(self.labels[item["id"]])
                y_pred.append(item["prediction"])
            return macro_f1(y_true, y_pred)


def _write_text_csv(path: Path, rows: list[dict], with_labels: bool) -> None:
    import csv

    fields = ["id", "text", "label", "split"] if with_labels else ["id", "text"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def load_public():
    train_rows = read_rows(PUBLIC / "train.csv")
    dev_rows = read_rows(PUBLIC / "dev.csv")
    return train_rows, dev_rows
