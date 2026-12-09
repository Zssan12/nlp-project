"""Unit and offline end-to-end verification for cosmo_memory_a5."""

from __future__ import annotations

import unittest

from cosmo_memory_a5.eval.dataset import DEV_INDICES, SEALED_INDICES, load_conversations
from cosmo_memory_a5.memory_system import CONDITION_PRESETS, MemorySystem
from cosmo_memory_a5.memsys.cosmo_chain import CosmoConfig, split_and_merge_chain
from cosmo_memory_a5.memsys.forum_gate import MIN_SCORE, MemoryForumLedger, memory_id
from cosmo_memory_a5.memsys.retrieval import MemoryIndex
from cosmo_memory_a5.rsi_runner import deterministic_mock_llm, run_rsi_comparison


class CosmoForumTests(unittest.TestCase):
    def test_dev_and_sealed_splits_are_disjoint(self):
        self.assertEqual(set(DEV_INDICES) & set(SEALED_INDICES), set())
        dev = load_conversations(sample_indices=DEV_INDICES, max_qa_per_sample=3)
        sealed = load_conversations(sample_indices=SEALED_INDICES, max_qa_per_sample=3)
        self.assertEqual(len(dev), 2)
        self.assertEqual(len(sealed), 2)
        self.assertEqual({s["sample_id"] for s in dev} & {s["sample_id"] for s in sealed}, set())

    def test_memory_forum_separates_self_from_outcome_and_collapses_low_scores(self):
        ledger = MemoryForumLedger()
        m_good = {"session_id": "s1", "content": "Alice moved to Paris in May 2023."}
        m_bad = {"session_id": "s2", "content": "Alice likes green tea on Mondays."}
        id_good = memory_id(m_good)
        id_bad = memory_id(m_bad)

        # Self-citations must not change ups/downs
        for _ in range(10):
            ledger.record_self_citation(m_bad, "Where did Alice move?")
        self.assertEqual(ledger.counts(id_bad), (1, 0))

        # Outcome feedback drives Wilson rank and collapsing below MIN_SCORE (-4)
        for _ in range(4):
            ledger.record_outcome(id_good, 1)
        for _ in range(6):
            ledger.record_outcome(id_bad, -1)

        self.assertFalse(ledger.is_collapsed(id_good))
        self.assertTrue(ledger.is_collapsed(id_bad))
        self.assertLess(ledger.counts(id_bad)[0] - ledger.counts(id_bad)[1], MIN_SCORE)

        reranked = ledger.rerank([m_bad, m_good], drop_collapsed=True)
        self.assertEqual(len(reranked), 1)
        self.assertEqual(reranked[0]["content"], m_good["content"])

    def test_cosmo_split_merge_deduplicates_and_bridges_missing_entity(self):
        memories = [
            {"session_id": "s1", "content": "Caroline went to the LGBTQ support group on 7 May 2023."},
            {"session_id": "s2", "content": "Caroline attended the LGBTQ support group on 7 May 2023."},
            {"session_id": "s3", "content": "Melanie painted a sunset lake picture in June 2023."},
        ]
        index = MemoryIndex(memories)
        # Retrieve only first two redundant items, ask multi-entity question mentioning Melanie
        retrieved = memories[:2]
        chain, stats = split_and_merge_chain(
            "What did Caroline and Melanie do in 2023?",
            retrieved,
            index,
            CosmoConfig(max_segments=4, merge_jaccard=0.55),
        )
        self.assertEqual(stats["merged_count"], 1)
        self.assertEqual(stats["split_added"], 1)
        self.assertEqual(len(chain), 2)
        self.assertTrue(any("Melanie" in m["content"] for m in chain))

    def test_m0_no_memory_control_skips_retrieval(self):
        ms = MemorySystem(deterministic_mock_llm, config=CONDITION_PRESETS["M0_no_memory"])
        ms.ingest([("s1", "2023-05-07", [{"speaker": "Caroline", "text": "I joined the club."}])])
        ans = ms.answer("What did Caroline join?")
        self.assertEqual(ms.memories, [])
        self.assertEqual(ms.retrieval_calls, 0)
        self.assertIsInstance(ans, str)

    def test_offline_rsi_mock_pipeline_end_to_end(self):
        dev = load_conversations(sample_indices=DEV_INDICES, max_qa_per_sample=5)
        sealed = load_conversations(sample_indices=SEALED_INDICES, max_qa_per_sample=5)
        summary = run_rsi_comparison(dev, sealed, deterministic_mock_llm, budget=4)
        self.assertEqual(set(summary["matrix_m0_m5"].keys()), set(CONDITION_PRESETS.keys()))
        self.assertEqual(set(summary["rsi_outer_loop"].keys()), {"independent", "iterative_no_forum", "iterative_forum"})
        # Verify M2 long chain >= M4/M5 segment counts when memories exist
        self.assertGreaterEqual(
            summary["matrix_m0_m5"]["M2_long_chain_raw"]["avg_segments"],
            summary["matrix_m0_m5"]["M5_forum_cosmo"]["avg_segments"],
        )

    def test_concurrent_dag_matches_sequential_exactly(self):
        from cosmo_memory_a5.rsi_runner import evaluate_condition

        dev = load_conversations(sample_indices=DEV_INDICES, max_qa_per_sample=12)
        seq = evaluate_condition(
            CONDITION_PRESETS["M5_forum_cosmo"],
            dev,
            deterministic_mock_llm,
            update_forum_outcomes=True,
            max_workers=1,
            return_records=True,
        )
        par = evaluate_condition(
            CONDITION_PRESETS["M5_forum_cosmo"],
            dev,
            deterministic_mock_llm,
            update_forum_outcomes=True,
            max_workers=8,
            return_records=True,
        )
        self.assertEqual(seq["overall_f1"], par["overall_f1"])
        self.assertEqual(seq["avg_segments"], par["avg_segments"])
        self.assertEqual(seq["records"], par["records"])

    def test_forum_aware_cosmo_protects_high_score_and_top_bm25_anchors(self):
        ledger = MemoryForumLedger()
        m_top = {"session_id": "s1", "content": "Dave loves Aerosmith at the Boston music festival.", "_bm25_rank": 0}
        m_verified = {"session_id": "s2", "content": "Dave visited Boston in March 2023.", "_bm25_rank": 3}
        m_noise1 = {"session_id": "s3", "content": "Calvin went to a festival in Tokyo.", "_bm25_rank": 1}
        m_noise2 = {"session_id": "s4", "content": "Calvin played guitar on Friday.", "_bm25_rank": 2}
        # One noisy -1 on m_top (ups=1, downs=1) and +2 on m_verified
        ledger.record_outcome(memory_id(m_top), -1)
        ledger.record_outcome(memory_id(m_verified), 1)
        ledger.record_outcome(memory_id(m_verified), 1)

        # With protect_top_k=1, m_top stays ahead of unverified noise despite one -1 vote
        reranked = ledger.rerank([m_top, m_noise1, m_noise2, m_verified], drop_collapsed=True, protect_top_k=1)
        self.assertEqual(reranked[0]["content"], m_verified["content"])
        self.assertEqual(reranked[1]["content"], m_top["content"])

        # Under tight max_segments=2, forum-aware CoSMo protects both verified and top BM25 anchor
        chain, stats = split_and_merge_chain(
            "What band did Dave like?",
            [m_noise1, m_noise2, m_verified, m_top]
            if False
            else [
                {**m_noise1, "_forum": {"ups": 1, "downs": 0, "wilson": 0.38, "collapsed": False}},
                {**m_noise2, "_forum": {"ups": 1, "downs": 0, "wilson": 0.38, "collapsed": False}},
                {**m_verified, "_forum": {"ups": 3, "downs": 0, "wilson": 0.65, "collapsed": False}},
                {**m_top, "_forum": {"ups": 1, "downs": 1, "wilson": 0.25, "collapsed": False}},
            ],
            index=None,
            config=CosmoConfig(max_segments=2, forum_aware=True, protect_top_relevance=1),
        )
        kept_contents = {m["content"] for m in chain}
        self.assertEqual(stats["protected_kept"], 2)
        self.assertEqual(kept_contents, {m_verified["content"], m_top["content"]})

    def test_sealed_zero_forum_outcome_votes_and_protocol_boundary(self):
        from cosmo_memory_a5.rsi_runner import _extract_dev_and_sealed, evaluate_condition

        dev = load_conversations(sample_indices=DEV_INDICES, max_qa_per_sample=4)
        sealed = load_conversations(sample_indices=SEALED_INDICES, max_qa_per_sample=4)
        dev_mems, sealed_mems = _extract_dev_and_sealed(dev, sealed, deterministic_mock_llm)
        self.assertEqual({memory_id(m) for m in dev_mems} & {memory_id(m) for m in sealed_mems}, set())

        sealed_eval = evaluate_condition(
            CONDITION_PRESETS["M5_forum_cosmo"],
            sealed,
            deterministic_mock_llm,
            shared_memories=sealed_mems,
            update_forum_outcomes=False,
        )
        self.assertEqual(sealed_eval["forum_outcome_votes"], 0)
        self.assertEqual(sealed_eval["forum_outcome_events"], 0)

        summary = run_rsi_comparison(
            dev,
            sealed,
            deterministic_mock_llm,
            budget=2,
            collect_details=True,
            include_m5_sweep=True,
        )
        proto = summary["evaluation_protocol"]
        self.assertTrue(proto["dev_split"]["update_forum_outcomes"])
        self.assertFalse(proto["sealed_split"]["update_forum_outcomes"])
        self.assertFalse(proto["sealed_split"]["dev_ledger_forwarded"])
        self.assertTrue(proto["sealed_split"]["zero_label_leakage"])

        for row in summary["matrix_m0_m5"].values():
            self.assertEqual(row["sealed_forum_outcome_votes"], 0)
        for name in ("M3_memory_forum", "M5_forum_cosmo"):
            self.assertGreater(summary["matrix_m0_m5"][name]["dev_forum_outcome_votes"], 0)

        for label, row in summary["rsi_outer_loop"].items():
            self.assertEqual(row["sealed_forum_outcome_votes"], 0)
            self.assertEqual(summary["rsi_details"][label]["sealed_forum_outcome_votes"], 0)
        self.assertEqual(summary["rsi_details"]["iterative_forum"]["forum_stats"]["scope"], "dev_outer_loop_only")
        self.assertGreater(summary["rsi_outer_loop"]["iterative_forum"]["dev_forum_outcome_votes"], 0)

        for row in summary["m5_budget_sweep"]:
            self.assertGreater(row["dev_forum_outcome_votes"], 0)
            self.assertEqual(row["sealed_forum_outcome_votes"], 0)


if __name__ == "__main__":
    unittest.main()
