import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import eval_dev
from ta_bot import TABot


class EvaluationFailureTests(unittest.TestCase):
    def test_runtime_errors_are_saved_before_nonzero_exit(self):
        bot = TABot({"corpus_path": str(Path(__file__).resolve().parents[1] / "corpus")})
        self.addCleanup(bot.index.close)
        bot._generate = Mock(side_effect=TimeoutError("test endpoint unavailable"))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.json"
            argv = ["eval_dev.py", "--endpoint", "http://unused", "--output", str(output), "--fail-on-errors"]
            with patch("sys.argv", argv), patch("ta_bot.TABot", return_value=bot), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    eval_dev.main()
            self.assertEqual(raised.exception.code, 1)
            saved = json.loads(output.read_text())
            self.assertTrue(any("error" in r for r in saved["single_turn_results"]))
            self.assertEqual(saved["metrics"]["single_turn_hit_rate"], 0)


if __name__ == "__main__":
    unittest.main()
