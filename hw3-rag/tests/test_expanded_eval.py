import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from eval_expanded import evaluate_case, run_groups, load_groups, ROOT
import test_retrieval_context


class ExpandedEvaluationTests(unittest.TestCase):
    make_bot = test_retrieval_context.RetrievalContextTests.make_bot

    def test_archive_counts_and_corpus_ids(self):
        groups = load_groups(ROOT / "ta_bot_evaluation_set_expanded.zip", ROOT / "corpus")
        self.assertEqual([len(items) for _, _, items in groups], [8, 35, 15, 15, 35, 108])

    def test_case_isolation_and_review_labels_not_sent_to_bot(self):
        bot = self.make_bot()
        bot.chat = Mock(return_value={"answer": "answer", "citations": ["p"]})
        bot.memory["eval_user"] = {"f": "old fact"}
        bot.history["old"] = ["old history"]
        bot.retrieval_sessions["old"] = ["old retrieval"]
        item = {"id": "custom-st-test", "question": "Question", "gold_paper_ids": ["p"],
                "answer_criteria": "HIDDEN CRITERION", "source": {"evidence": "HIDDEN EVIDENCE"}}
        record = evaluate_case(bot, "single_turn", item)
        self.assertEqual(bot.memory, {})
        self.assertEqual(bot.history, {})
        self.assertEqual(bot.retrieval_sessions, {})
        self.assertEqual(bot.chat.call_args.args[-1], "Question")
        self.assertEqual(record["dataset_item"], item)
        self.assertEqual(record["score"], 1)
        self.assertIsNone(record["answer_quality_passed"])

    def test_errors_are_logged_saved_and_stop_before_next_group(self):
        bot = self.make_bot()
        bot.chat = Mock(side_effect=TimeoutError("unavailable"))
        item = {"id": "custom-st-test", "question": "Question", "gold_paper_ids": ["p"]}
        groups = [("custom_single_turn", "single_turn", [item]), ("coverage_single_turn", "single_turn", [item])]
        report = {"groups": {}}
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            path = Path(directory) / "out.json"
            log = io.StringIO()
            self.assertFalse(run_groups(bot, groups, report, path, log))
            saved = json.loads(path.read_text())
            self.assertEqual(list(saved["groups"]), ["custom_single_turn"])
            self.assertIn("TimeoutError", log.getvalue())
        self.assertEqual(bot.chat.call_count, 1)


if __name__ == "__main__":
    unittest.main()
