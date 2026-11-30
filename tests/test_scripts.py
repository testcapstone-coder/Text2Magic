import io
import unittest
import wave
from unittest.mock import Mock, patch
import numpy as np
from scripts import generate_script, parse_podcast
from tts import AudioResult, encode_wav, generate_dialogue, join_wavs, SAMPLE_RATE


class ScriptsTests(unittest.TestCase):
    def test_parser_and_adjacent_turns(self):
        self.assertEqual(parse_podcast('HOST: Hello.\nHOST: Welcome.\nGUEST: Thanks.'),
                         [('HOST', 'Hello. Welcome.'), ('GUEST', 'Thanks.')])

    def test_invalid_script(self):
        for script in ['Intro\nHOST: Hi\nGUEST: Hi', 'HOST: Only me', 'HOST: Hi\nGUEST:', 'HOST: Hi\nOTHER: Hi']:
            with self.subTest(script=script), self.assertRaises(ValueError):
                parse_podcast(script)

    @patch('scripts.requests.post')
    def test_groq_request_and_output(self, post):
        post.return_value = Mock(status_code=200)
        post.return_value.json.return_value = {'choices': [{'finish_reason': 'stop', 'message': {'content': 'HOST: What changed?\nGUEST: Sales rose 15%.'}}]}
        result = generate_script('Sales rose 15%.', 'AI podcast', 'American English', 5, 'Groq', 'openai/gpt-oss-20b', 'test-key')
        self.assertIn('15%', result)
        kwargs = post.call_args.kwargs
        self.assertEqual(kwargs['headers']['Authorization'], 'Bearer test-key')
        self.assertEqual(kwargs['json']['reasoning_effort'], 'low')
        self.assertIn('Sales rose 15%', kwargs['json']['messages'][1]['content'])
        self.assertFalse(kwargs['allow_redirects'])

    @patch('scripts.requests.post')
    def test_openai_briefing(self, post):
        post.return_value = Mock(status_code=200)
        post.return_value.json.return_value = {'choices': [{'finish_reason': 'stop', 'message': {'content': 'Sales rose 15%.'}}]}
        self.assertEqual(generate_script('Sales rose 15%.', 'Executive briefing', 'French', 3, 'OpenAI', 'gpt-4.1-mini', 'test'), 'Sales rose 15%.')
        self.assertFalse(post.call_args.kwargs['json']['store'])
        self.assertIn('French', post.call_args.kwargs['json']['messages'][0]['content'])

    @patch('scripts.requests.post')
    def test_rate_limit_and_truncation(self, post):
        post.return_value = Mock(status_code=429)
        args = ('Source', 'Executive briefing', 'French', 3, 'OpenAI', 'gpt-4.1-mini', 'test')
        with self.assertRaisesRegex(ValueError, 'quota'):
            generate_script(*args)
        post.return_value.status_code = 200
        post.return_value.json.return_value = {'choices': [{'finish_reason': 'length', 'message': {'content': 'unfinished'}}]}
        with self.assertRaisesRegex(ValueError, 'did not finish'):
            generate_script(*args)

    def test_join_audio_and_pause(self):
        data, duration = encode_wav([np.ones(2400, dtype=np.float32) * .1])
        result = join_wavs([AudioResult(data, duration)] * 2, 320)
        self.assertAlmostEqual(result.duration, .52)
        with wave.open(io.BytesIO(result.data)) as f:
            samples = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2')
            self.assertEqual(f.getframerate(), SAMPLE_RATE)
            self.assertTrue(np.all(samples[2400:10080] == 0))

    def test_two_voices_and_progress(self):
        engine = Mock()
        data, duration = encode_wav([np.zeros(2400, dtype=np.float32)])
        def fake(text, code, voice, speed, pause, on_progress):
            on_progress(1.0)
            return AudioResult(data, duration)
        engine.generate.side_effect = fake
        progress = []
        result = generate_dialogue(engine, [('HOST', 'Hello'), ('GUEST', 'Hi')], 'a', 'af_heart', 'am_adam', on_progress=progress.append)
        self.assertEqual([call.args[:3] for call in engine.generate.call_args_list], [('Hello', 'a', 'af_heart'), ('Hi', 'a', 'am_adam')])
        self.assertEqual(progress, [.5, 1.0])
        self.assertAlmostEqual(result.duration, .52)

    def test_reject_same_voice(self):
        with self.assertRaisesRegex(ValueError, 'different voices'):
            generate_dialogue(Mock(), [('HOST', 'Hello'), ('GUEST', 'Hi')], 'a', 'af_heart', 'af_heart')
