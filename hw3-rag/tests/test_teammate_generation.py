import unittest
from pathlib import Path
from unittest.mock import Mock

from ta_bot import TABot, ANSWER_PROMPTS


class TeammateGenerationTests(unittest.TestCase):
    def test_prompt_and_state(self):
        bot = TABot({'corpus_path': str(Path(__file__).resolve().parents[1] / 'corpus'),
                     'answer_prompt': 'teammate', 'memory_mode': 'extracted'})
        self.addCleanup(bot.index.close)
        rows = [{'paper_id': 'L01-01', 'chunk_id': 'c1', 'title': 'Paper', 'text': 'x' * 2600 + 'OMITTED'}]
        bot._retrieve = Mock(return_value=(rows, rows))
        bot._extract_memory = Mock()
        bot.last_retrieval_audit = {}
        bot.memory['u'] = {'f1': 'Project: retrieval'}
        history = [{'role': role, 'content': str(i)} for i in range(4)
                   for role in ('user', 'assistant')]
        bot.history[('u', 's')] = history
        bot._generate = Mock(return_value='{"answer":"Supported [L01-01]", "citations":["L01-01"]}')
        result = bot.chat('s', 'u', 'Explain it')
        messages = bot._generate.call_args.args[0]
        self.assertTrue(messages[0]['content'].startswith(ANSWER_PROMPTS['teammate']))
        self.assertIn('Project: retrieval', messages[0]['content'])
        self.assertNotIn('OMITTED', messages[0]['content'])
        self.assertEqual(messages[1:-1], history[-6:])
        self.assertEqual(messages[-1], {'role': 'user', 'content': 'Explain it'})
        self.assertEqual(result, {'answer': 'Supported [L01-01]', 'citations': ['L01-01']})
        self.assertEqual(bot.memory['u'], {'f1': 'Project: retrieval'})
        self.assertEqual(bot.history[('u', 's')][-1]['content'], result['answer'])

    def test_parsing_and_citation_validation(self):
        rows = [{'paper_id': 'L01-01'}, {'paper_id': 'L01-02'}]
        cases = [
            ('```json\n{"answer":"A [L01-02] [L99-99]", "citations":["L01-01", "L01-01", {}, "L99-99"]}\n```',
             'A [L01-02] ', ['L01-01', 'L01-02']),
            ('Plain answer [L01-02]', 'Plain answer [L01-02]', ['L01-02']),
            ('{"answer":"A [L01-02]", "citations":"bad"}', 'A [L01-02]', ['L01-02']),
            ('{"answer":42}', '{"answer":42}', []),
            ('null', 'null', []),
        ]
        for raw, answer, citations in cases:
            with self.subTest(raw=raw):
                self.assertEqual(TABot._parse_teammate_answer(raw, rows), (answer, citations))


if __name__ == '__main__':
    unittest.main()
