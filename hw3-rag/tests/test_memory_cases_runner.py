import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest.mock import Mock

from eval_memory_cases import run_cases, summarize
from ta_bot import TABot


class CaseRunnerTests(unittest.TestCase):
    def test_case_isolation_auditing_and_no_semantic_exact_match(self):
        bot = TABot({"corpus_path": str(Path(__file__).resolve().parents[1] / "corpus"),
                     "memory_mode": "extracted"})
        self.addCleanup(bot.index.close)
        bot._generate = Mock(side_effect=[
            json.dumps({"operations": [{"operation": "add", "fact": "Interested in robotics."}]}),
            '{"operations": []}', 'not json'])
        cases = [
            {"id": "a", "category": "add", "existing_facts": {"f2": "Name: Lee"},
             "message": "I am interested in robotics.", "expected_operations": [
                 {"operation": "add", "fact": "The user's interest is robotics."}]},
            {"id": "b", "category": "no_write", "existing_facts": {},
             "message": "What is robotics?", "expected_operations": []},
            {"id": "c", "category": "no_write", "existing_facts": {},
             "message": "What is robotics?", "expected_operations": []}]
        with contextlib.redirect_stdout(io.StringIO()):
            records = run_cases(bot, cases)
        self.assertEqual(records[0]["audit"]["memory_after"]["f3"], "Interested in robotics.")
        self.assertEqual(records[1]["audit"]["memory_before"], {})
        self.assertTrue(records[1]["checks"]["expected_no_write_satisfied"])
        self.assertFalse(records[2]["checks"]["expected_no_write_satisfied"])
        self.assertEqual(records[2]["audit"]["raw_response"], "not json")
        self.assertIsNone(records[0]["semantic_review"]["eligible_fact_recall"])
        payload = json.loads(bot._generate.call_args_list[0].args[0][1]["content"])
        self.assertNotIn("expected_operations", payload)
        self.assertEqual(summarize(records)["valid_operations"], 2)
        self.assertEqual(summarize(records)["no_write_passed"], 1)


if __name__ == "__main__":
    unittest.main()
