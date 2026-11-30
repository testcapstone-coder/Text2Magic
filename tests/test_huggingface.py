import json
import unittest
from unittest.mock import Mock, MagicMock, patch
import scripts


class HuggingFaceTests(unittest.TestCase):
    def setUp(self):
        self.space = scripts.HF_SPACE_ID
        self.endpoint = 'https://2610gnam05-text2audio-llm.hf.space/gradio_api/call/generate_script'

    def fake_stream(self, get, output='READY', status=200, lines=None):
        stream = MagicMock(status_code=status)
        stream.__enter__.return_value = stream
        stream.iter_lines.return_value = lines if lines is not None else [b'event: heartbeat', b'', b'event: complete', ('data: ' + json.dumps([output], ensure_ascii=False)).encode(), b'']
        get.return_value = stream
        return stream

    @patch('scripts.requests.get')
    @patch('scripts.requests.post')
    def test_connection_auth_and_endpoint(self, post, get):
        post.return_value = Mock(status_code=200)
        post.return_value.json.return_value = {'event_id': 'abc123'}
        self.fake_stream(get)
        self.assertTrue(scripts.test_hf_connection(self.space, 'fake-token'))
        self.assertEqual(post.call_args.args[0], self.endpoint)
        self.assertEqual(post.call_args.kwargs['headers']['Authorization'], 'Bearer fake-token')
        self.assertEqual(post.call_args.kwargs['json']['data'][2], 128)
        self.assertEqual(get.call_args.args[0], self.endpoint + '/abc123')
        self.assertEqual(get.call_args.kwargs['headers']['Authorization'], 'Bearer fake-token')
        self.assertFalse(get.call_args.kwargs['allow_redirects'])

    @patch('scripts.requests.get')
    @patch('scripts.requests.post')
    def test_french_briefing_and_token_budget(self, post, get):
        post.return_value = Mock(status_code=200)
        post.return_value.json.return_value = {'event_id': 'event1'}
        self.fake_stream(get, 'Les ventes ont augmenté de 15 %.')
        result = scripts.generate_script('Sales increased by 15%.', 'Executive briefing', 'French', 10, scripts.HF_PROVIDER, self.space, 'key')
        self.assertEqual(result, 'Les ventes ont augmenté de 15 %.')
        system, user, tokens = post.call_args.kwargs['json']['data']
        self.assertIn('French', system)
        self.assertIn('Sales increased by 15%', user)
        self.assertEqual(tokens, 3000)

    @patch('scripts.generate_with_huggingface')
    def test_podcast_validation(self, generate):
        args = ('Source', 'AI podcast', 'American English', 5, scripts.HF_PROVIDER, self.space, 'key')
        generate.return_value = 'HOST: Welcome.\nGUEST: Thank you.'
        self.assertEqual(scripts.generate_script(*args), generate.return_value)
        self.assertEqual(generate.call_args.args[2], 1800)
        generate.return_value = 'An unlabelled monologue.'
        with self.assertRaises(ValueError):
            scripts.generate_script(*args)

    @patch('scripts.requests.post')
    def test_quota_and_invalid_event(self, post):
        post.return_value = Mock(status_code=429)
        with self.assertRaisesRegex(ValueError, 'quota'):
            scripts.test_hf_connection(self.space, 'key')
        post.return_value.status_code = 200
        post.return_value.json.return_value = {'event_id': '../unexpected'}
        with self.assertRaisesRegex(ValueError, 'event ID'):
            scripts.test_hf_connection(self.space, 'key')

    @patch('scripts.requests.get')
    @patch('scripts.requests.post')
    def test_sse_failure(self, post, get):
        post.return_value = Mock(status_code=200)
        post.return_value.json.return_value = {'event_id': 'abc'}
        for lines, error in [([b'event: error', b'data: null', b''], 'inference error'),
                             ([b'event: heartbeat', b''], 'closed the stream'),
                             ([b'event: complete', b'data: {}', b''], 'unexpected output')]:
            self.fake_stream(get, lines=lines)
            with self.assertRaisesRegex(ValueError, error):
                scripts.test_hf_connection(self.space, 'key')

    def test_reject_arbitrary_url_and_missing_token(self):
        for value in ['https://evil.example/abc', 'owner/name?secret=foo', 'owner/../name']:
            with self.assertRaises(ValueError):
                scripts.hf_endpoint(value)
        with self.assertRaisesRegex(ValueError, 'token'):
            scripts.test_hf_connection(self.space, '')

    @patch('scripts.generate_with_huggingface', return_value='unexpected answer')
    def test_connection_requires_ready(self, generate):
        with self.assertRaisesRegex(ValueError, 'READY'):
            scripts.test_hf_connection(self.space, 'key')
