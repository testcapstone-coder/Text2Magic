"""Text2Magic — Streamlit interface for Kokoro text-to-speech."""
import logging
import time
import streamlit as st
from tts import LANGUAGES, SAMPLES, MAX_CHARS, MODEL_ID, SpeechEngine, voice_label

st.set_page_config(page_title='Text2Magic | AI Voice Studio', page_icon='🎙️', layout='wide')
logger = logging.getLogger(__name__)

@st.cache_resource(show_spinner=False)
def get_engine():
    return SpeechEngine()

st.markdown('''<style>
.block-container {max-width: 1100px; padding-top: 2rem; padding-bottom: 2rem;}
.hero {padding: 2rem 2.3rem; border-radius: 20px; background: linear-gradient(115deg,#102545,#174d70 62%,#157a80); color: #fff; margin-bottom: 1.4rem;}
.hero h1 {font-size: clamp(2rem, 5vw, 3.2rem); margin: .15rem 0; color:#fff; letter-spacing:-1.5px; padding:0;}
.hero p {color:#d9eff5; font-size:1.07rem; margin:.5rem 0 0;}
.eyebrow {font-size:.75rem; font-weight:700; letter-spacing:2px; color:#a5e7e4;}
</style><div class="hero"><div class="eyebrow">AI VOICE STUDIO</div><h1>🎙️ Text2Magic</h1><p>Give your words a voice. Turn any text into natural-sounding audio, in seconds or minutes depending on length.</p></div>''', unsafe_allow_html=True)

with st.sidebar:
    st.header('Voice settings')
    language = st.selectbox('Language / accent', list(LANGUAGES))
    code, voices = LANGUAGES[language]
    voice = st.selectbox('Narrator', voices.split(), format_func=voice_label, key=f'voice_{code}')
    speed = st.slider('Speaking speed', 0.70, 1.40, 1.00, 0.05, format='%.2fx')
    with st.expander('Advanced settings'):
        pause_ms = st.slider('Pause between sections (ms)', 0, 500, 120, 20)
    st.divider()
    preview = st.button('▶ Preview this voice', use_container_width=True)
    if preview:
        st.session_state.pop('preview_audio', None)
        try:
            with st.spinner('Preparing voice preview…'):
                result = get_engine().generate(SAMPLES[code], code, voice, speed, pause_ms)
            st.session_state.preview_audio = (code, voice, speed, pause_ms, result.data)
        except Exception:
            logger.exception('Voice preview failed')
            st.error('Could not prepare this voice. Check the model download, dependencies, and server logs, then retry.')
    previous_preview = st.session_state.get('preview_audio')
    if previous_preview and previous_preview[:4] == (code, voice, speed, pause_ms):
        st.audio(previous_preview[4], format='audio/wav')
    st.divider()
    st.caption('Powered by Kokoro-82M · 54 voices · 8 languages · 24 kHz WAV')
    st.markdown('[Model & voice catalogue](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md)')
    st.caption('Choose the language of your text. This app narrates, not translates.')

if 'script' not in st.session_state:
    st.session_state.script = ''

def load_example():
    st.session_state.script = SAMPLES[code]

def clear_text():
    st.session_state.script = ''
    st.session_state.pop('audio_result', None)

left, right = st.columns([1.3, 1], gap='large')
with left:
    st.subheader('01 · Your text')
    b1, b2 = st.columns(2)
    b1.button('Load example', on_click=load_example, use_container_width=True)
    b2.button('Clear text', on_click=clear_text, use_container_width=True)
    script = st.text_area('Text to narrate', key='script', height=290, max_chars=MAX_CHARS,
                          placeholder='Paste an article, a story, a speech or your study notes here…')
    st.caption(f'{len(script):,} / {MAX_CHARS:,} characters · {len(script.split()):,} whitespace-separated words')
    generate = st.button('🎙️ Generate audio', type='primary', use_container_width=True, disabled=not script.strip())
    st.caption('First use downloads model weights. Long text can take several minutes on shared CPUs.')

if generate:
    st.session_state.pop('audio_result', None)
    with right:
        with st.status('Generating your audio…', expanded=True) as status:
            try:
                start = time.monotonic()
                st.write('Loading the speech model and selected voice…')
                engine = get_engine()
                progress = st.progress(0.0, text='Synthesizing speech…')
                result = engine.generate(script, code, voice, speed, pause_ms,
                    on_progress=lambda value: progress.progress(value, text=f'Synthesizing speech… {value:.0%}'))
                progress.empty()
                st.session_state.audio_result = dict(data=result.data, duration=result.duration,
                    elapsed=time.monotonic()-start, voice=voice, language=language,
                    speed=speed, pause_ms=pause_ms, script=script)
                status.update(label='Audio is ready', state='complete', expanded=False)
            except Exception:
                logger.exception('Speech synthesis failed')
                status.update(label='Audio generation failed', state='error', expanded=False)
                st.error('Unable to generate audio. Check your text language and retry. If this persists, review the server logs and installation instructions.')

with right:
    st.subheader('02 · Your audio')
    saved = st.session_state.get('audio_result')
    if saved:
        with st.container(border=True):
            st.markdown('**Your narration**')
            st.caption(f"{saved['language']} · {voice_label(saved['voice'])} · {saved['speed']:.2f}x")
            if (saved['script'], saved['voice'], saved['speed'], saved['pause_ms']) != (script, voice, speed, pause_ms):
                st.info('This is your last generated audio. Generate again to apply the changed text or settings.')
            st.audio(saved['data'], format='audio/wav')
            mins, secs = divmod(round(saved['duration']), 60)
            m1, m2 = st.columns(2)
            m1.metric('Audio duration', f'{mins}:{secs:02d}')
            m2.metric('Generated in', f"{saved['elapsed']:.1f} s")
            st.download_button('⬇ Download WAV', data=saved['data'], mime='audio/wav',
                file_name=f"text2magic_{saved['voice']}.wav", use_container_width=True)
            st.caption('Mono · 24,000 Hz · 16-bit PCM')
    else:
        with st.container(border=True):
            st.markdown('### Your words, brought to life')
            st.write('Enter text, choose a narrator and generate your audio. Listen here or save it for later.')
            st.caption('Try a voice preview in the sidebar before generating.')
    with st.expander('About the model and privacy'):
        st.write(f'Open-weight Hugging Face model: {MODEL_ID}. Inference runs on the server hosting this application; no paid speech API is called. Text and audio are kept in the current session rather than deliberately written to disk by the app. Avoid sensitive text when using a public hosted app.')
        st.write('Voice quality varies by language and narrator. English is generally the strongest; French has only one built-in voice.')

st.divider()
st.caption('Text2Magic · Built with Streamlit & Kokoro · [Model card and attributions](https://huggingface.co/hexgrad/Kokoro-82M)')
