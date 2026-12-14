"""The sweep ranks on Dev even when Sealed would reverse the decision."""

import unittest

from cosmo_memory_a5.write_report import dev_best


class ReportingTests(unittest.TestCase):
    def test_dev_rank_ignores_sealed_and_breaks_ties_by_budget(self):
        rows = [
            {"budget_n": 12, "dev_f1": 0.4, "sealed_f1": 0.9},
            {"budget_n": 10, "dev_f1": 0.4, "sealed_f1": 0.1},
            {"budget_n": 8, "dev_f1": 0.3, "sealed_f1": 1.0},
        ]
        self.assertEqual(dev_best(rows)["budget_n"], 10)
        rows[0]["dev_f1"] = 0.41
        self.assertEqual(dev_best(rows)["budget_n"], 12)
