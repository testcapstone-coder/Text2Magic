"""Voice catalogue, safe text segmentation, and WAV encoding for Text2Magic."""
from dataclasses import dataclass
import io
import re
import threading
import wave

import numpy as np

MODEL_ID = "hexgrad/Kokoro-82M"
SAMPLE_RATE = 24_000
MAX_CHARS = 25_000

# Official Kokoro v1.0 voice identifiers, grouped by pipeline language.
LANGUAGES = {
    "American English": ("a", "af_heart af_bella af_alloy af_aoede af_jessica af_kore af_nicole af_nova af_river af_sarah af_sky am_fenrir am_michael am_puck am_adam am_echo am_eric am_liam am_onyx am_santa"),
    "British English": ("b", "bf_emma bf_isabella bf_alice bf_lily bm_fable bm_george bm_daniel bm_lewis"),
    "French": ("f", "ff_siwis"),
    "Spanish": ("e", "ef_dora em_alex em_santa"),
    "Italian": ("i", "if_sara im_nicola"),
    "Brazilian Portuguese": ("p", "pf_dora pm_alex pm_santa"),
    "Hindi": ("h", "hf_alpha hf_beta hm_omega hm_psi"),
    "Japanese": ("j", "jf_alpha jf_gongitsune jf_nezumi jf_tebukuro jm_kumo"),
    "Mandarin Chinese": ("z", "zf_xiaobei zf_xiaoni zf_xiaoxiao zf_xiaoyi zm_yunjian zm_yunxi zm_yunxia zm_yunyang"),
}
SAMPLES = {
    "a": "Welcome to Text2Magic. Every great idea starts with a story. Let's bring your words to life, one sentence at a time.",
    "b": "Welcome to Text2Magic. Every great idea starts with a story. Let's bring your words to life, one sentence at a time.",
    "f": "Bienvenue dans Text2Magic. Chaque grande idée commence par une histoire. Donnons vie à vos mots, une phrase à la fois.",
    "e": "Bienvenido a Text2Magic. Cada gran idea comienza con una historia. Demos vida a tus palabras, una frase a la vez.",
    "i": "Benvenuti in Text2Magic. Ogni grande idea inizia con una storia. Diamo vita alle vostre parole, una frase alla volta.",
    "p": "Bem-vindo ao Text2Magic. Toda grande ideia começa com uma história. Vamos dar vida às suas palavras, uma frase de cada vez.",
    "h": "टेक्स्ट टू मैजिक में आपका स्वागत है। हर महान विचार की शुरुआत एक कहानी से होती है। आइए आपके शब्दों को जीवन दें।",
    "j": "テキストツーマジックへようこそ。素晴らしいアイデアは物語から始まります。あなたの言葉に命を吹き込みましょう。",
    "z": "欢迎使用文本魔法。每一个伟大的想法都始于一个故事。让我们一起让文字变成动听的声音。",
}


def voice_label(voice: str) -> str:
    name = voice.split("_", 1)[1].title()
    return f"{name} · {'Female' if voice[1] == 'f' else 'Male'} ({voice})"


def split_text(text: str, lang_code: str) -> list[str]:
    """Keep punctuation and words; bound chunks for Kokoro's phoneme limit."""
    text = text.strip()
    if not text:
        raise ValueError("Enter some text before generating audio.")
    if len(text) > MAX_CHARS:
        raise ValueError(f"Text must be at most {MAX_CHARS:,} characters.")
    limit = 65 if lang_code in ('j', 'z') else 180
    chunks = []
    for paragraph in re.split(r"\n+", text):
        remainder = paragraph.strip()
        while len(remainder) > limit:
            window = remainder[:limit]
            # Prefer a complete sentence, then a clause, then a word boundary.
            cut = 0
            for pattern in (r"[.!?。！？।](?:\s+|$)|[。！？।]", r"[,;:，、；：]", r"\s+"):
                matches = list(re.finditer(pattern, window))
                if matches and matches[-1].end() >= limit // 3:
                    cut = matches[-1].end()
                    break
            cut = cut or limit
            chunks.append(remainder[:cut].strip())
            remainder = remainder[cut:].strip()
        if remainder:
            chunks.append(remainder)
    return [chunk for chunk in chunks if chunk]


def encode_wav(parts: list[np.ndarray]) -> tuple[bytes, float]:
    """Encode mono 24 kHz, 16-bit PCM using Python's standard library."""
    if not parts:
        raise ValueError("The model returned no audio. Try different text.")
    audio = np.concatenate(parts).astype(np.float32)
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError("The model returned invalid audio.")
    pcm = (np.clip(audio, -1, 1) * 32767).astype('<i2')
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm.tobytes())
    return buffer.getvalue(), len(pcm) / SAMPLE_RATE


@dataclass(frozen=True)
class AudioResult:
    data: bytes
    duration: float


def synthesize(pipeline, text, lang_code, voice, speed, pause_ms=120, on_progress=None):
    """Generate all chunks without dropping output; return in-memory WAV."""
    chunks = split_text(text, lang_code)
    parts = []
    pause = np.zeros(round(SAMPLE_RATE * pause_ms / 1000), dtype=np.float32)
    for index, chunk in enumerate(chunks):
        chunk_parts = []
        for _, phonemes, audio in pipeline(chunk, voice=voice, speed=speed):
            if audio is None:
                continue
            if hasattr(audio, 'detach'):
                audio = audio.detach().cpu().numpy()
            array = np.asarray(audio, dtype=np.float32).reshape(-1)
            if array.size:
                chunk_parts.append(array)
        if not chunk_parts:
            raise ValueError(f"No audio was generated for section {index + 1}. Check the chosen language and text.")
        if parts and pause.size:
            parts.append(pause)
        parts.extend(chunk_parts)
        if on_progress:
            on_progress((index + 1) / len(chunks))
    data, duration = encode_wav(parts)
    return AudioResult(data, duration)


class SpeechEngine:
    """One shared CPU model; language pipelines initialized only when needed."""
    def __init__(self):
        import torch
        from kokoro import KModel
        torch.set_num_threads(2)
        self.model = KModel(repo_id=MODEL_ID).to('cpu').eval()
        self.pipelines = {}
        self.lock = threading.Lock()

    def generate(self, text, lang_code, voice, speed=1.0, pause_ms=120, on_progress=None):
        from kokoro import KPipeline
        allowed = {v for code, voices in LANGUAGES.values() if code == lang_code for v in voices.split()}
        if voice not in allowed:
            raise ValueError("Select a voice matching the language.")
        if not 0.7 <= speed <= 1.4 or not 0 <= pause_ms <= 500:
            raise ValueError("Speed or pause is outside the supported range.")
        split_text(text, lang_code)  # Validate before loading another pipeline.
        with self.lock:
            if lang_code not in self.pipelines:
                self.pipelines[lang_code] = KPipeline(lang_code=lang_code, repo_id=MODEL_ID, model=self.model)
            return synthesize(self.pipelines[lang_code], text, lang_code, voice, speed, pause_ms, on_progress)


def join_wavs(results, pause_ms=320):
    """Join already encoded turns without re-normalization or audible labels."""
    if not results or not 0 <= pause_ms <= 1500:
        raise ValueError('Provide audio turns and a valid speaker pause.')
    output = io.BytesIO()
    silence = b'\x00\x00' * round(SAMPLE_RATE * pause_ms / 1000)
    frames = 0
    with wave.open(output, 'wb') as writer:
        writer.setparams((1, 2, SAMPLE_RATE, 0, 'NONE', 'not compressed'))
        for index, result in enumerate(results):
            with wave.open(io.BytesIO(result.data), 'rb') as reader:
                if (reader.getnchannels(), reader.getsampwidth(), reader.getframerate(), reader.getcomptype()) != (1, 2, SAMPLE_RATE, 'NONE'):
                    raise ValueError('Unexpected audio format for speaker turn.')
                if index:
                    writer.writeframes(silence)
                    frames += len(silence) // 2
                frames += reader.getnframes()
                writer.writeframes(reader.readframes(reader.getnframes()))
    return AudioResult(output.getvalue(), frames / SAMPLE_RATE)


def generate_dialogue(engine, turns, lang_code, host_voice, guest_voice, speed=1.0,
                      pause_ms=120, speaker_pause_ms=320, on_progress=None):
    if host_voice == guest_voice:
        raise ValueError('Choose two different voices for the podcast.')
    if not turns or {speaker for speaker, _ in turns} != {'HOST', 'GUEST'}:
        raise ValueError('Podcast needs both speakers.')
    if sum(len(text) for _, text in turns) > MAX_CHARS:
        raise ValueError('Podcast exceeds the audio character limit.')
    results = []
    total = len(turns)
    for i, (speaker, text) in enumerate(turns):
        result = engine.generate(text, lang_code, host_voice if speaker == 'HOST' else guest_voice,
                                 speed, pause_ms,
                                 on_progress=(lambda value, i=i: on_progress((i + value) / total)) if on_progress else None)
        results.append(result)
    return join_wavs(results, speaker_pause_ms)
