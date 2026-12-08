"""Protocol invariants. These tests do not read the sealed split."""

from __future__ import annotations

import unittest

from a5.protocols import run_pair


def _apply(config: dict, name: str) -> dict:
    return {"bits": config["bits"] + name + ","}


class ProtocolTests(unittest.TestCase):
    def test_independent_does_not_stack_and_iterative_keeps_gains(self):
        scores = {
            "": 0.30,
            "A,": 0.50,
            "B,": 0.20,
            "A,B,": 0.90,
        }

        def evaluate(config: dict) -> float:
            return scores[config["bits"]]

        result = run_pair(["A", "B"], {"bits": ""}, _apply, evaluate)
        self.assertEqual(result["independent"]["final"]["config"]["bits"], "A,")
        self.assertEqual(result["iterative"]["final"]["config"]["bits"], "A,B,")
        self.assertEqual(result["independent"]["evaluations"], 2)
        self.assertEqual(result["iterative"]["evaluations"], 2)
        for step in result["independent"]["history"]:
            self.assertNotIn("A,B", step["config"]["bits"])

    def test_iterative_rejects_a_dev_drop(self):
        scores = {"": 0.40, "A,": 0.80, "A,B,": 0.10, "B,": 0.15}

        def evaluate(config: dict) -> float:
            return scores[config["bits"]]

        result = run_pair(["A", "B"], {"bits": ""}, _apply, evaluate)
        self.assertEqual(result["iterative"]["final"]["config"]["bits"], "A,")
        self.assertEqual(result["iterative"]["n_kept"], 1)
        self.assertFalse(result["iterative"]["history"][1]["kept"])

    def test_search_code_does_not_open_hidden_splits(self):
        from pathlib import Path

        path = Path(__import__("a5.protocols", fromlist=["x"]).__file__)
        source = path.read_text(encoding="utf-8")
        self.assertNotIn("heldout", source.lower())
        self.assertNotIn("task/sealed", source.lower())
        self.assertNotIn("shift.csv", source.lower())


if __name__ == "__main__":
    unittest.main()
