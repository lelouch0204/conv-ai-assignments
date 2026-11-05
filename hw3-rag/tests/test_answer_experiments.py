import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from ta_bot import TABot, extract_harmony_final
from run_answer_experiments import prepare, VARIANTS, completed_run


class AnswerExperimentTests(unittest.TestCase):
    def test_final_channel_only_and_missing_completion_rejected(self):
        self.assertEqual(extract_harmony_final(
            '<|channel|>analysis<|message|>private draft<|end|>'
            '<|start|>assistant<|channel|>final<|message|>Answer<|return|>'), 'Answer')
        self.assertEqual(extract_harmony_final(
            '<|meta_sep|>final<|im_sep|>{"operations": []}<|fim_suffix|>'), '{"operations": []}')
        for raw in ['plain text', '<|channel|>analysis<|message|>unfinished',
                    '<|channel|>final<|message|>truncated',
                    '<|channel|>final<|message|> <|return|>']:
            with self.assertRaises(RuntimeError):
                extract_harmony_final(raw)

    def test_concise_only_changes_answer_instruction(self):
        bot = TABot({"corpus_path": str(Path(__file__).resolve().parents[1] / "corpus"),
                     "answer_style": "concise", "memory_mode": "extracted"})
        self.addCleanup(bot.index.close)
        bot._generate = Mock(side_effect=['{"operations": []}', 'Brief answer'])
        bot._retrieve = Mock(return_value=([], []))
        bot.chat('s', 'u', 'A question')
        calls = bot._generate.call_args_list
        self.assertNotIn('150 words', str(calls[0]))
        self.assertIn('150 words', calls[1].args[0][0]['content'])
        self.assertEqual(bot.answer_tokens, 512)

    def test_final_json_format_metadata(self):
        body = '{"operations":[{"operation":"add","fact":"Name: Alex"}]}'
        for header, end in [('<|channel|>final <|constrain|>JSON<|message|>', '<|return|>'),
                            ('<|meta_sep|>final <|meta_start|>json<|im_sep|>', '<|fim_suffix|>')]:
            raw = '<|channel|>analysis<|message|>analysis text<|end|><|start|>assistant' + header + body + end
            self.assertEqual(extract_harmony_final(raw), body)
            self.assertEqual(json.loads(extract_harmony_final(raw))['operations'][0]['operation'], 'add')

    def test_manifest_is_fixed_and_variants_are_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            prepare(Path(directory))
            manifest = json.loads((Path(directory) / 'manifest.json').read_text())
            self.assertEqual(manifest['config']['top_k'], 10)
            self.assertEqual(manifest['config']['answer_prompt'], 'baseline')
            self.assertEqual(sum(len(g[2]) for g in manifest['groups'][:3]), 15)
            self.assertTrue(all(len(g[2]) <= 2 for g in manifest['groups'][3:]))
            before = (Path(directory) / 'manifest.json').read_bytes()
            prepare(Path(directory))
            self.assertEqual((Path(directory) / 'manifest.json').read_bytes(), before)
        self.assertEqual(VARIANTS['cap2'], {'max_chunks_per_paper': 2})
        self.assertEqual(VARIANTS['concise'], {'answer_style': 'concise'})
        self.assertNotIn('rewrite_model', VARIANTS['20b'])

    def test_resume_requires_complete_matching_error_free_results(self):
        manifest = {'groups': [('dev', 'single_turn', [{'id': 'a'}])]}
        config = {'model': 'model'}
        report = {'manifest_sha256': 'hash', 'variant': 'control', 'config': config,
                  'mock': False, 'groups': {'dev': {'kind': 'single_turn',
                  'summary': {'hit_rate': 0}, 'results': [{'id': 'a', 'answer': 'answer'}]}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'control.json'
            def check():
                path.write_text(json.dumps(report))
                return completed_run(path, manifest, 'hash', 'control', config, False)
            self.assertTrue(check())
            report['manifest_sha256'] = 'different'
            self.assertFalse(check())
            report['manifest_sha256'] = 'hash'
            report['groups']['dev']['results'] = []
            self.assertFalse(check())
            report['groups']['dev']['results'] = [{'id': 'a', 'error': 'failed'}]
            self.assertFalse(check())
            path.write_text('{broken')
            self.assertFalse(completed_run(path, manifest, 'hash', 'control', config, False))
