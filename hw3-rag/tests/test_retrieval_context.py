import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from ta_bot import TABot, BM25_REWRITE_PROMPT


def chunk(cid, pid):
    return {"chunk_id": cid, "paper_id": pid, "title": pid, "text": "Evidence"}


class RetrievalContextTests(unittest.TestCase):
    def make_bot(self, **config):
        bot = TABot({"corpus_path": str(Path(__file__).resolve().parents[1] / "corpus"),
                     "model": "answer-model", "endpoint": "http://answer/v1",
                     "temperature": 0, "seed": 42, **config})
        self.addCleanup(bot.index.close)
        return bot

    def test_rewrite_uses_only_recent_user_messages_and_original_answer_question(self):
        bot = self.make_bot(retrieval_context="rewrite", rewrite_model="small-model", retrieval_history_limit=1)
        bot._generate = Mock(side_effect=["topic one", "assistant answer", "topic two", "assistant answer",
                                          "Compare topic two with the current method", "final answer"])
        bot._search = Mock(return_value=[chunk("c1", "p1")])
        bot.chat("s", "u", "first user message")
        bot.chat("s", "u", "second user message")
        bot.chat("s", "u", "compare those")
        call = bot._generate.call_args_list[-2]
        payload = json.loads(call.args[0][1]["content"])
        self.assertEqual(payload["previous_user_messages"], ["second user message"])
        self.assertEqual(call.kwargs["model_name"], "small-model")
        self.assertNotIn("assistant answer", str(payload))
        self.assertIn("Question: compare those", bot._generate.call_args.args[0][-1]["content"])
        self.assertEqual(bot.last_retrieval_audit["search_query"], "Compare topic two with the current method")

    def test_empty_rewrite_fallback_and_timeout(self):
        bot = self.make_bot(retrieval_context="rewrite")
        bot._generate = Mock(return_value="   ")
        bot._search = Mock(return_value=[])
        bot.chat("s", "u", "original question")
        bot._search.assert_called_once_with("original question")
        self.assertTrue(bot.last_retrieval_audit["rewrite_fallback"])
        bot._generate = Mock(side_effect=TimeoutError("unavailable"))
        with self.assertRaises(TimeoutError):
            bot.chat("s", "u", "next question")

    def test_bm25_prompt_selection_and_audit(self):
        bot = self.make_bot(retrieval_context="rewrite", rewrite_prompt="bm25")
        bot._generate = Mock(return_value="academic terms")
        bot._search = Mock(return_value=[])
        bot.chat("s", "u", "original question")
        self.assertEqual(bot._generate.call_args.args[0][0]["content"], BM25_REWRITE_PROMPT)
        self.assertEqual(bot.last_retrieval_audit["rewrite_prompt"], "bm25")
        self.assertEqual(bot.last_retrieval_audit["rewrite_instruction"], BM25_REWRITE_PROMPT)
        bot._search.assert_called_once_with("academic terms")

    def test_carry_forward_budget_dedup_and_session_isolation(self):
        bot = self.make_bot(retrieval_context="carry_forward", top_k=3, retrieval_history_limit=1)
        bot._generate = Mock(return_value="answer")
        bot._search = Mock(side_effect=[
            [chunk("a1", "paper-a"), chunk("a2", "paper-a"), chunk("b1", "paper-b")],
            [chunk("c1", "paper-c"), chunk("c2", "paper-c"), chunk("c3", "paper-c")],
            [], [], []])
        bot.chat("s", "u", "topic A")
        result = bot.chat("s", "u", "compare methods")
        self.assertEqual(set(result["citations"]), {"paper-a", "paper-b", "paper-c"})
        self.assertEqual(len(bot.last_retrieval_audit["selected_chunks"]), 3)
        self.assertEqual(bot.chat("other-session", "u", "reference")["citations"], [])
        self.assertEqual(bot.chat("s", "other-user", "reference")["citations"], [])
        # Only the prior raw search survives, not recursively fused old evidence.
        self.assertEqual(bot.chat("s", "u", "next reference")["citations"], ["paper-c"])

    def test_rewrite_can_follow_topic_switch_without_carried_sources(self):
        bot = self.make_bot(retrieval_context="rewrite")
        bot._generate = Mock(side_effect=["tokenization", "answer", "PagedAttention KV cache", "answer"])
        bot._search = Mock(side_effect=[[chunk("a", "old")], [chunk("b", "new")]])
        bot.chat("s", "u", "tokenization")
        result = bot.chat("s", "u", "Switch topics: PagedAttention KV cache")
        self.assertEqual(result["citations"], ["new"])

    def test_endpoint_routing_preserves_answer_and_extraction_model(self):
        bot = self.make_bot(retrieval_context="rewrite", rewrite_model="small-model",
                            rewrite_endpoint="http://rewriter")
        with patch("ta_bot.requests.post") as post:
            post.return_value.json.return_value = {"choices": [{"message": {"content": "text"}}]}
            bot._generate([], max_tokens=64, model_name="small-model", for_rewrite=True)
            self.assertEqual(post.call_args.args[0], "http://rewriter/v1/chat/completions")
            self.assertEqual(post.call_args.kwargs["json"]["model"], "small-model")
            bot._generate([])
            self.assertEqual(post.call_args.args[0], "http://answer/v1/chat/completions")
            self.assertEqual(post.call_args.kwargs["json"]["model"], "answer-model")


if __name__ == "__main__":
    unittest.main()
