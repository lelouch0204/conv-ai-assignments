import unittest
import io
from contextlib import redirect_stdout
from unittest.mock import Mock

import test_retrieval_context
from test_retrieval_context import chunk
from eval_context_selection import frozen_cases, run_cases, summarize


class ContextSelectionTests(unittest.TestCase):
    make_bot = test_retrieval_context.RetrievalContextTests.make_bot

    def test_additions_preserve_entire_question_and_deduplicate(self):
        bot = self.make_bot(retrieval_context="rewrite", rewrite_prompt="context_terms")
        bot.retrieval_sessions[("u", "s")] = [{"message": "Discuss Adam and SGD", "chunks": []}]
        bot._generate = Mock(return_value='["Adam", "SGD", "Adam"]')
        bot._search = Mock(return_value=[])
        question = "Compare their memory use and convergence."
        bot._retrieve(("u", "s"), question)
        bot._search.assert_called_once_with(question + "\nContext: Adam; SGD")

    def test_invalid_selections_fall_back_atomically(self):
        for output in ['["Adam", "invented"]', '{"terms": ["Adam"]}',
                       'Here is an answer.', '[1]', '["dam"]', '[""]']:
            with self.subTest(output=output):
                bot = self.make_bot(retrieval_context="rewrite", rewrite_prompt="context_terms")
                bot.retrieval_sessions[("u", "s")] = [{"message": "Adam", "chunks": []}]
                bot._generate = Mock(return_value=output)
                bot._search = Mock(return_value=[])
                bot._retrieve(("u", "s"), "Explain it")
                bot._search.assert_called_once_with("Explain it")
                self.assertTrue(bot.last_retrieval_audit["rewrite_fallback"])
                self.assertEqual(bot.last_retrieval_audit["selected_context_terms"], [])

    def test_current_question_terms_are_ignored_before_history_validation(self):
        bot = self.make_bot(retrieval_context="rewrite", rewrite_prompt="context_terms")
        payload = {"recent_conversation": [{"content": "Discuss RLHF and Constitutional AI"}],
                   "stored_user_facts": []}
        self.assertEqual(bot._context_terms('["LIMA", "RLHF", "Constitutional AI"]',
                                           payload, "How does LIMA compare to those approaches?"),
                         ["RLHF", "Constitutional AI"])
        self.assertEqual(bot._context_terms('["LaMDA"]',
                                           {"recent_conversation": [], "stored_user_facts": []},
                                           "Explain LaMDA"), [])

    def test_empty_array_keeps_topic_switch_and_memory_is_user_scoped(self):
        bot = self.make_bot(retrieval_context="rewrite", rewrite_prompt="context_terms")
        bot.memory = {"u": {"f1": "speech recognition"}, "other": {"f2": "robotics"}}
        bot._generate = Mock(side_effect=['[]', '["speech recognition"]', '["robotics"]'])
        bot._search = Mock(return_value=[])
        bot._retrieve(("u", "s"), "Explain convolutions")
        self.assertEqual(bot.last_retrieval_audit["search_query"], "Explain convolutions")
        self.assertFalse(bot.last_retrieval_audit["rewrite_fallback"])
        bot._retrieve(("u", "s"), "Find papers for my project")
        self.assertEqual(bot.last_retrieval_audit["selected_context_terms"], ["speech recognition"])
        bot._retrieve(("u", "s"), "Find papers for my project")
        self.assertTrue(bot.last_retrieval_audit["rewrite_fallback"])

    def test_cap_scans_deeper_and_is_strict(self):
        bot = self.make_bot(max_chunks_per_paper=1, top_k=3, candidate_k=10)
        ranked = [chunk("a1", "a"), chunk("a2", "a"), chunk("b1", "b"), chunk("c1", "c")]
        bot._bm25_search = Mock(return_value=ranked)
        self.assertEqual([r["chunk_id"] for r in bot._search("question")], ["a1", "b1", "c1"])
        bot._bm25_search.assert_called_once_with("question", 10)
        self.assertEqual(len(bot._select_chunks(ranked[:2])), 1)
        bot.max_chunks_per_paper = 0
        self.assertEqual(bot._select_chunks(ranked), ranked[:3])

    def test_frozen_replay_does_not_generate_answers_or_leak_between_cases(self):
        payload = {"recent_conversation": [{"role": "user", "content": "Adam"}],
                   "stored_user_facts": [], "current_message": "Explain it"}
        cases = frozen_cases({"multi_turn_results": [{"id": "d", "turns": [
            {"retrieval_audit": {"resolver_context": payload}},
            {"retrieval_audit": {"resolver_context": dict(payload, recent_conversation=[])}}]}]})
        bot = self.make_bot(retrieval_context="rewrite", rewrite_prompt="context_terms")
        bot._generate = Mock(side_effect=['["Adam"]', '["Adam"]'])
        bot._search = Mock(return_value=[])
        log, console = io.StringIO(), io.StringIO()
        with redirect_stdout(console):
            results = run_cases(bot, cases, log)
        self.assertEqual(console.getvalue(), "")
        self.assertIn('"raw_selection"', log.getvalue())
        self.assertEqual(len(log.getvalue().splitlines()), 2)
        self.assertEqual(bot._generate.call_count, 2)
        self.assertEqual(results[0]["retrieval_audit"]["selected_context_terms"], ["Adam"])
        self.assertTrue(results[1]["retrieval_audit"]["rewrite_fallback"])

    def test_summary_uses_final_turn_only_and_reports_fallbacks(self):
        results = [{"id": "dev-st-01", "citations": ["L01-03"]},
                   {"id": "dev-mt-02-1", "citations": []},
                   {"id": "dev-mt-02-4", "citations": ["L10-05"],
                    "retrieval_audit": {"rewrite_fallback": True}}]
        metrics = summarize(results)
        self.assertEqual(metrics["single_turn_hit_rate"], 1)
        self.assertAlmostEqual(metrics["multi_turn_hit_rate"], 1 / 3)
        self.assertEqual(metrics["multi_turn_count"], 1)
        self.assertEqual(metrics["fallbacks"], 1)

    def test_front_matter_chunk_folds_abstract_when_missing(self):
        bot = self.make_bot()
        front_row = {"chunk_id": "L01-04#000", "paper_id": "L01-04", "title": "Word2Vec", "text": "[Front matter]\nTitle and authors only"}
        formatted = bot._format_chunk_text(front_row)
        self.assertIn("Abstract:", formatted)
        self.assertIn(bot.abstracts["L01-04"][:60], formatted)
        # Non-#000 chunks are returned unchanged
        body_row = {"chunk_id": "L01-04#001", "paper_id": "L01-04", "title": "Word2Vec", "text": "Body prose"}
        self.assertEqual(bot._format_chunk_text(body_row), "Body prose")

    def test_relevance_threshold_gates_out_non_corpus_queries_and_preserves_acronym_hits(self):
        bot = self.make_bot(retriever="hybrid", embedding_model="embed", top_k=3, candidate_k=5,
                            min_cosine_score=0.38, min_bm25_score=8.5)
        # Non-corpus personal query: low cosine and low BM25 -> empty selection
        noise = [
            {"chunk_id": "L22-03#025", "paper_id": "L22-03", "title": "P", "text": "John Smith",
             "cosine_score": 0.249, "bm25_score": 2.91, "bm25_per_term": 2.91},
            {"chunk_id": "L17-05#002", "paper_id": "L17-05", "title": "P2", "text": "Other",
             "cosine_score": 0.210, "bm25_score": 1.50, "bm25_per_term": 1.50},
        ]
        self.assertEqual(bot._select_chunks(noise), [])
        # Acronym query (e.g., MultiWOZ / SSA): low cosine but strong BM25 -> preserved
        acronym_hit = [
            {"chunk_id": "L18-04#000", "paper_id": "L18-04", "title": "MultiWOZ", "text": "MultiWOZ",
             "cosine_score": 0.255, "bm25_score": 8.65, "bm25_per_term": 8.65},
            noise[0],
        ]
        selected = bot._select_chunks(acronym_hit)
        self.assertEqual([r["chunk_id"] for r in selected], ["L18-04#000"])

    def test_prose_quality_guard_prefers_prose_over_corrupted_chunks(self):
        bot = self.make_bot(max_chunks_per_paper=1, top_k=2, candidate_k=5)
        # L16-07#028 has quality 0.0 (garbled font) and L06-02#013 has quality > 1.5 (base64 latexit)
        ranked = [
            {"chunk_id": "L16-07#028", "paper_id": "L16-07", "title": "T1", "text": "garbled"},
            {"chunk_id": "L06-02#013", "paper_id": "L06-02", "title": "T2", "text": "latexit"},
            {"chunk_id": "L16-07#001", "paper_id": "L16-07", "title": "T1", "text": "clean prose"},
            {"chunk_id": "L06-02#001", "paper_id": "L06-02", "title": "T2", "text": "clean prose 2"},
        ]
        selected = bot._select_chunks(ranked)
        self.assertEqual([r["chunk_id"] for r in selected], ["L16-07#001", "L06-02#001"])


if __name__ == "__main__":
    unittest.main()
