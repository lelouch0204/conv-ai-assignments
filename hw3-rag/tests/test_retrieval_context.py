import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from ta_bot import TABot, BM25_REWRITE_PROMPT, CONSERVATIVE_BM25_REWRITE_PROMPT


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

    def test_conservative_prompt_selection_and_audit(self):
        bot = self.make_bot(retrieval_context="rewrite", rewrite_prompt="bm25_conservative")
        bot._generate = Mock(return_value="search terms")
        bot._search = Mock(return_value=[])
        bot.chat("s", "u", "current question")
        self.assertEqual(bot._generate.call_args.args[0][0]["content"], CONSERVATIVE_BM25_REWRITE_PROMPT)
        self.assertEqual(bot.last_retrieval_audit["rewrite_prompt"], "bm25_conservative")
        self.assertEqual(bot.last_retrieval_audit["rewrite_instruction"], CONSERVATIVE_BM25_REWRITE_PROMPT)

    def test_contextual_resolver_gets_conversation_and_only_current_users_memory(self):
        bot = self.make_bot(retrieval_context="rewrite", rewrite_prompt="contextual")
        bot.memory["u"] = {"f1": "Project: scientific summarization"}
        bot.memory["other"] = {"f2": "Private other-user fact"}
        bot._generate = Mock(side_effect=["Explain FlashAttention", "FlashAttention answer",
                                          "How does FlashAttention reduce memory?", "Follow-up answer",
                                          "Find papers about scientific summarization", "Papers answer"])
        bot._search = Mock(return_value=[chunk("c1", "p1")])
        bot.chat("s", "u", "Explain FlashAttention")
        bot.chat("s", "u", "How does it reduce memory?")
        payload = json.loads(bot._generate.call_args_list[-2].args[0][1]["content"])
        self.assertEqual(payload["recent_conversation"], [
            {"role": "user", "content": "Explain FlashAttention"},
            {"role": "assistant", "content": "FlashAttention answer"}])
        self.assertEqual(payload["stored_user_facts"], ["Project: scientific summarization"])
        self.assertNotIn("Private other-user fact", str(payload))
        self.assertEqual(bot.last_retrieval_audit["search_query"], "How does FlashAttention reduce memory?")
        bot.chat("new-session", "u", "Find papers about my project")
        payload = bot.last_retrieval_audit["resolver_context"]
        self.assertEqual(payload["recent_conversation"], [])
        self.assertEqual(payload["stored_user_facts"], ["Project: scientific summarization"])
        self.assertEqual(bot.last_retrieval_audit["search_query"], "Find papers about scientific summarization")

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

    def test_focused_input_bounds_background_and_puts_current_message_last(self):
        bot = self.make_bot(retrieval_context="rewrite", rewrite_prompt="contextual_focused",
                            rewrite_assistant_chars=20)
        old_answer = "Adam first" + " distracting explanation " * 100 + "SGD at end"
        bot.retrieval_sessions[("u", "s")] = [
            {"message": "Explain optimizers", "answer": old_answer, "chunks": []}]
        bot._generate = Mock(return_value="Explain convolution padding.")
        bot._search = Mock(return_value=[])
        bot.chat("s", "u", "Explain convolution padding.")
        audit = bot.last_retrieval_audit
        excerpt = audit["resolver_context"]["recent_conversation"][1]["content"]
        self.assertEqual(excerpt, "Adam first\n[excerpt omitted]\nSGD at end")
        supplied = bot._generate.call_args.args[0][1]["content"]
        self.assertTrue(supplied.endswith(json.dumps("Explain convolution padding.")))
        self.assertNotIn(old_answer, supplied)
        self.assertEqual(audit["rewrite_input"], supplied)
        # Truncation must not destroy the stored conversation used by later turns.
        self.assertEqual(bot.retrieval_sessions[("u", "s")][0]["answer"], old_answer)

    def test_contextual_history_controls_preserve_users_and_isolate_sessions(self):
        for history in ("users", "full", "bounded"):
            with self.subTest(history=history):
                bot = self.make_bot(retrieval_context="rewrite", rewrite_prompt="contextual_focused",
                                    rewrite_history=history)
                bot.retrieval_sessions[("u", "s")] = [
                    {"message": "Explain optimizers", "answer": "Adam and SGD", "chunks": []}]
                bot._generate = Mock(return_value="Compare Adam and SGD")
                bot._search = Mock(return_value=[])
                bot.chat("s", "u", "Compare those optimizers")
                conversation = bot.last_retrieval_audit["resolver_context"]["recent_conversation"]
                self.assertEqual(len(conversation), 1 if history == "users" else 2)
                self.assertEqual(conversation[0]["content"], "Explain optimizers")
                bot.chat("another-session", "u", "Explain convolutions")
                self.assertEqual(bot.last_retrieval_audit["resolver_context"]["recent_conversation"], [])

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
