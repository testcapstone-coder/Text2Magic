import unittest
import io
import wave
import numpy as np
from tts import LANGUAGES, split_text, synthesize, encode_wav, MAX_CHARS

class SpeechTests(unittest.TestCase):
    def test_catalogue(self):
        voices = [v for code, items in LANGUAGES.values() for v in items.split() if v.startswith(code)]
        self.assertEqual(len(set(voices)), 54)
    def test_split_english(self):
        text = 'This is a sentence. ' * 80
        chunks = split_text(text, 'a')
        self.assertEqual(' '.join(chunks), text.strip())
        self.assertTrue(all(len(c) <= 180 for c in chunks))
    def test_split_chinese(self):
        text = '你好世界。' * 100
        chunks = split_text(text, 'z')
        self.assertEqual(''.join(chunks), text)
        self.assertTrue(all(len(c) <= 65 for c in chunks))
    def test_invalid(self):
        for text in ('  ', 'a' * (MAX_CHARS + 1)):
            with self.assertRaises(ValueError):
                split_text(text, 'a')
    def test_wav(self):
        data, duration = encode_wav([np.ones(24000, dtype=np.float32) * .1])
        self.assertEqual(duration, 1)
        with wave.open(io.BytesIO(data)) as w:
            self.assertEqual((w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()), (24000, 1, 2, 24000))
    def test_mock_pipeline(self):
        def pipeline(chunk, voice, speed):
            yield chunk, 'phonemes', np.zeros(24000, dtype=np.float32)
        progress = []
        result = synthesize(pipeline, 'First sentence.\nSecond sentence.', 'a', 'af_heart', 1, 100, progress.append)
        self.assertAlmostEqual(result.duration, 2.1)
        self.assertEqual(progress, [.5, 1.0])
    def test_empty_output(self):
        with self.assertRaises(ValueError):
            synthesize(lambda *args, **kwargs: iter([]), 'Hello world.', 'a', 'af_heart', 1)

if __name__ == '__main__':
    unittest.main()
