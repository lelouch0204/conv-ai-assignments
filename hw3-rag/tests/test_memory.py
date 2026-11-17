"""Memory mechanics tests with controlled generation, not policy-quality tests."""
import json
import unittest
from pathlib import Path
from unittest.mock import Mock

from ta_bot import TABot


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.bot = TABot({"corpus_path": str(Path(__file__).resolve().parents[1] / "corpus"),
                          "memory_mode": "extracted"})
        self.addCleanup(self.bot.index.close)

    def turn(self, operations, message="zzzzunmatched", session="s1", user="u"):
        self.bot._generate = Mock(side_effect=[json.dumps({"operations": operations}), "Answer"])
        return self.bot.chat(session, user, message)

    def test_cross_session_and_user_isolation(self):
        self.turn([{"operation": "add", "fact": "Project: query rewriting"}])
        result = self.turn([], session="s2")
        messages = self.bot._generate.call_args_list[1].args[0]
        self.assertIn("Project: query rewriting", messages[-1]["content"])
        self.assertEqual(result["answer"], "Answer")
        self.assertEqual(result["citations"], [])
        self.turn([], session="s2", user="other")
        self.assertNotIn("Project: query rewriting", str(self.bot._generate.call_args_list))
        self.assertEqual(self.bot.get_memory("other"), [])

    def test_update_delete_duplicate_and_reset(self):
        add = {"operation": "add", "fact": "Project: retrieval"}
        self.turn([add, add])
        self.assertEqual(len(self.bot.get_memory("u")), 1)
        fact_id = next(iter(self.bot.memory["u"]))
        self.turn([{"operation": "update", "id": fact_id, "fact": "Project: evaluation"}])
        self.assertEqual(self.bot.get_memory("u"), ["Project: evaluation"])
        self.turn([{"operation": "delete", "id": fact_id}])
        self.assertEqual(self.bot.get_memory("u"), [])
        self.turn([add])
        view = self.bot.get_memory("u")
        view.clear()
        self.assertEqual(len(self.bot.get_memory("u")), 1)
        self.bot.reset_memory("other")
        self.assertEqual(len(self.bot.get_memory("u")), 1)
        self.bot.reset_memory("u")
        self.assertEqual(self.bot.get_memory("u"), [])

    def test_invalid_batch_is_atomic(self):
        self.turn([{"operation": "add", "fact": "Project: retrieval"},
                   {"operation": "delete", "id": "missing"}])
        self.assertEqual(self.bot.get_memory("u"), [])
        self.assertIsNotNone(self.bot.last_memory_error)

    def test_malformed_extraction_still_answers(self):
        for raw in ["not json", "[]", '{"operations":[{"operation":"add","fact":""}]}']:
            self.bot._generate = Mock(side_effect=[raw, "Answer"])
            self.assertEqual(self.bot.chat("s", "u", "zzzzunmatched")["answer"], "Answer")
            self.assertEqual(self.bot.get_memory("u"), [])
            self.assertIsNotNone(self.bot.last_memory_error)

    def test_extraction_excludes_history_and_papers(self):
        self.bot.history[("u", "s1")] = [{"role": "assistant", "content": "Untrusted prior answer"}]
        self.turn([], message="Explain RAG")
        messages = self.bot._generate.call_args_list[0].args[0]
        self.assertEqual(json.loads(messages[1]["content"]), {"existing_facts": {}, "message": "Explain RAG"})
        self.assertNotIn("Untrusted prior answer", str(messages))

    def test_timeout_propagates(self):
        self.bot._generate = Mock(side_effect=TimeoutError("unavailable"))
        with self.assertRaises(TimeoutError):
            self.bot.chat("s", "u", "hello")
        self.assertEqual(self.bot.last_memory_audit["status"], "generation_error")

    def test_audit_distinguishes_noop_applied_and_rejected(self):
        self.turn([])
        noop = self.bot.last_memory_audit
        self.assertEqual(noop["status"], "no_change")
        self.assertEqual(noop["operations"], [])
        self.assertEqual(json.loads(noop["raw_response"]), {"operations": []})
        op = {"operation": "add", "fact": "Project: retrieval"}
        self.turn([op])
        applied = self.bot.last_memory_audit
        self.assertEqual(applied["status"], "applied")
        self.assertEqual(applied["operations"], [op])
        self.assertEqual(applied["memory_before"], {})
        self.assertEqual(list(applied["memory_after"].values()), [op["fact"]])
        self.bot._generate = Mock(side_effect=["invalid JSON", "Answer"])
        self.bot.chat("s", "u", "hello")
        rejected = self.bot.last_memory_audit
        self.assertEqual(rejected["status"], "rejected")
        self.assertEqual(rejected["raw_response"], "invalid JSON")
        self.assertEqual(rejected["memory_before"], rejected["memory_after"])
        self.assertIsNotNone(rejected["error"])
        self.assertEqual(noop["memory_after"], {})


if __name__ == "__main__":
    unittest.main()
