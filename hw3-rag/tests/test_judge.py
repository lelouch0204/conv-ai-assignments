import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from eval_judge import cases, main, parse_judgment, payload, summarize


class JudgeTests(unittest.TestCase):
    def record(self):
        return {'id': 'case', 'turns': [
            {'phase': 'plant', 'question': 'My name is Mateo.', 'answer': 'Hello Mateo.'},
            {'phase': 'test', 'question': 'What is my name?', 'answer': 'John Smith.',
             'memory': ['Preferred name: Mateo.'], 'retrieval_audit': {'retrieved_chunks': [
                 {'paper_id': 'p', 'text': 'Example: John Smith.', 'rrf_score': 1}]}}],
            'score': 1, 'passed': True,
            'dataset_item': {'type': 'positive', 'expected_fact': 'Mateo'}}

    def judgment(self):
        return dict(accuracy=1, relevance=2, completeness=1, grounding=1, overall=1,
                    reason='Wrong person', limitations=[], findings=[dict(
                        answer_quote='John Smith.', evidence_quote='Preferred name: Mateo.',
                        explanation='Confuses document persona with user')])

    def test_context_memory_evidence_and_score_blinding(self):
        data = payload(self.record(), 1)
        self.assertEqual(data['conversation_before_answer'][0]['phase'], 'plant')
        self.assertEqual(data['stored_user_facts'], ['Preferred name: Mateo.'])
        self.assertEqual(data['memory_probe']['expected_fact'], 'Mateo')
        self.assertNotIn('score', data)
        self.assertNotIn('rrf_score', data['retrieved_evidence'][0])

    def test_strict_scores_and_verbatim_quotes(self):
        supplied = payload(self.record(), 1)
        self.assertEqual(parse_judgment(json.dumps(self.judgment()), supplied)['overall'], 1)
        for value in (0, 6, True, '5'):
            result = self.judgment()
            result['overall'] = value
            with self.assertRaises(ValueError):
                parse_judgment(json.dumps(result), supplied)
        for field in ('answer_quote', 'evidence_quote'):
            result = self.judgment()
            result['findings'][0][field] = 'Invented quotation'
            with self.assertRaises(ValueError):
                parse_judgment(json.dumps(result), supplied)

    def test_quote_whitespace_normalization_preserves_wording(self):
        supplied = payload(self.record(), 1)
        supplied['current_answer'] = 'John\n  Smith.'
        supplied['stored_user_facts'] = ['Preferred\tname:\nMateo.']
        result = self.judgment()
        self.assertEqual(parse_judgment(json.dumps(result), supplied), result)
        for field in ('answer_quote', 'evidence_quote'):
            for invalid in ('   ', 'Preferred name: John.', 'John Smith!'):
                changed = self.judgment()
                changed['findings'][0][field] = invalid
                with self.assertRaises(ValueError):
                    parse_judgment(json.dumps(changed), supplied)

    def test_conversation_macro_not_turn_weighted(self):
        records = [{'case_id': 'a', 'judgment': dict.fromkeys(
            ('accuracy', 'relevance', 'completeness', 'grounding', 'overall'), 1)}] * 3
        records += [{'case_id': 'b', 'judgment': dict.fromkeys(
            ('accuracy', 'relevance', 'completeness', 'grounding', 'overall'), 5)}]
        self.assertEqual(summarize(records)['conversation_macro_mean_1_to_5'], 3)

    def test_expanded_and_dev_formats(self):
        r = self.record()
        self.assertEqual(list(cases({'groups': {'memory': {'results': [r]}}})), [('memory', r)])
        self.assertEqual(list(cases({'memory_probe_results': [r]})), [('memory_probe_results', r)])

    def test_failure_checkpoint_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / 'in.json', Path(directory) / 'out.json'
            source.write_text(json.dumps({'single_turn_results': [
                {'id': 'one', 'question': 'Who?', 'answer': 'John Smith.'},
                {'id': 'two', 'question': 'Who?', 'answer': 'John Smith.'}]}))
            result = self.judgment()
            result['findings'][0]['evidence_quote'] = ''
            argv = ['eval_judge.py', '--input', str(source), '--output', str(output),
                    '--model', 'test', '--endpoint', 'http://unused']
            with patch('sys.argv', argv), patch('eval_judge.Judge') as backend:
                backend.return_value.generate.side_effect = [json.dumps(result), 'invalid JSON']
                with self.assertRaises(SystemExit):
                    main()
            saved = json.loads(output.read_text())
            self.assertEqual(saved['status'], 'failed')
            self.assertEqual(saved['summary']['judged_answers'], 1)
            self.assertEqual(saved['records'][1]['raw_response'], 'invalid JSON')
            with patch('sys.argv', argv + ['--resume']), patch('eval_judge.Judge') as backend:
                backend.return_value.generate.return_value = json.dumps(result)
                main()
                self.assertEqual(backend.return_value.generate.call_count, 1)
            self.assertEqual(json.loads(output.read_text())['summary']['judged_answers'], 2)


if __name__ == '__main__':
    unittest.main()
