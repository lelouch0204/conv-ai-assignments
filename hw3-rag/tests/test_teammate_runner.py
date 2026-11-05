import unittest
from eval_teammate import instrument


class TeammateRunnerTests(unittest.TestCase):
    def test_capture_preserves_return_and_snapshots_each_turn(self):
        class Bot:
            def __init__(self):
                self.memory, self.history = {}, {}
                self.last_memory_error = None
                self.last_retrieval_audit = {}
            def _call_model(self, messages, max_tokens=512):
                return "real transport"
            def chat(self, session_id, user_id, message):
                self.memory[user_id] = {"name": message}
                self.last_retrieval_audit = {"selected_chunks": []}
                return {"answer": self._call_model([{"role": "user", "content": message}], 700), "citations": []}
        bot = Bot()
        instrument(bot, lambda messages, budget: f"{messages[0]['content']}:{budget}")
        self.assertEqual(bot.chat("s", "u", "first")["answer"], "first:700")
        audit = bot.last_retrieval_audit
        memory = bot.last_memory_audit
        bot.chat("s", "u", "second")
        self.assertEqual(audit["model_calls"][0]["response"], "first:700")
        self.assertEqual(memory["memory_after"], {"name": "first"})
        self.assertEqual(len(bot.last_retrieval_audit["model_calls"]), 1)
        self.assertEqual(bot.last_memory_audit["memory_before"], {"name": "first"})


if __name__ == "__main__":
    unittest.main()
