"""Text2Magic — Streamlit interface for Kokoro text-to-speech."""
import logging
import os
import hashlib
import time
import streamlit as st
from documents import extract_document, MAX_PAGES
from tts import LANGUAGES, SAMPLES, MAX_CHARS, MODEL_ID, SpeechEngine, voice_label, generate_dialogue
from scripts import (MODES, PROVIDERS, HF_PROVIDER, HF_SPACE_ID, HF_MODEL,
                     generate_script, parse_podcast, test_hf_connection)

st.set_page_config(page_title='Text2Magic | AI Voice Studio', page_icon='🎙️', layout='wide')
logger = logging.getLogger(__name__)

def setting(name, default=''):
    value = os.environ.get(name, default)
    try:
        value = st.secrets.get(name, value)
    except (FileNotFoundError, KeyError):
        pass
    return str(value or '').strip()


@st.cache_resource(show_spinner=False)
def get_engine():
    return SpeechEngine()

st.markdown('''<style>
.block-container {max-width: 1100px; padding-top: 2rem; padding-bottom: 2rem;}
.hero {padding: 2rem 2.3rem; border-radius: 20px; background: linear-gradient(115deg,#102545,#174d70 62%,#157a80); color: #fff; margin-bottom: 1.4rem;}
.hero h1 {font-size: clamp(2rem, 5vw, 3.2rem); margin: .15rem 0; color:#fff; letter-spacing:-1.5px; padding:0;}
.hero p {color:#d9eff5; font-size:1.07rem; margin:.5rem 0 0;}
.eyebrow {font-size:.75rem; font-weight:700; letter-spacing:2px; color:#a5e7e4;}
</style><div class="hero"><div class="eyebrow">AI DOCUMENT & PODCAST STUDIO · V4.1</div><h1>🎙️ Text2Magic</h1><p>Listen to the original, get an executive briefing, or explore a two-voice AI podcast.</p></div>''', unsafe_allow_html=True)

mode = st.radio('Listening mode', MODES, horizontal=True, help='Full narration preserves your text. AI modes generate a new script from it.')
mode_descriptions = {
    MODES[0]: 'Read the cleaned original text without AI rewriting or an API key.',
    MODES[1]: 'Turn the source into a concise, single-narrator executive briefing.',
    MODES[2]: 'Turn the source into a conversation between a host and a guest.'}
st.caption(mode_descriptions[mode])

with st.sidebar:
    st.header('Voice settings')
    language = st.selectbox('Language / accent', list(LANGUAGES))
    code, voices = LANGUAGES[language]
    voice = st.selectbox('Host narrator' if mode == MODES[2] else 'Narrator', voices.split(), format_func=voice_label, key=f'voice_{code}')
    guest_voice = None
    speaker_pause = 320
    if mode == MODES[2]:
        other_voices = [v for v in voices.split() if v != voice]
        if other_voices:
            guest_voice = st.selectbox('Guest narrator', other_voices, format_func=voice_label, key=f'guest_{code}_{voice}')
            speaker_pause = st.slider('Pause between speakers (ms)', 100, 1000, 320, 20)
        else:
            st.warning('This language has only one built-in voice. Select another language for a two-voice podcast.')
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
    st.caption('Full narration requires a matching source language. AI modes write the script in the selected narration language.')
    provider = model = api_key = None
    minutes = 5
    consent = False
    if mode != MODES[0]:
        st.header('AI script settings')
        provider = st.selectbox('Script provider', list(PROVIDERS))
        _, default_model, secret_name = PROVIDERS[provider]
        if provider == HF_PROVIDER:
            model = setting('HF_SPACE_ID', HF_SPACE_ID) or HF_SPACE_ID
            st.caption(f'Model: {HF_MODEL}')
            st.caption(f'Space: {model} · /generate_script')
            configured_key = (setting('HF_TOKEN') or setting('HUGGINGFACEHUB_API_TOKEN')
                              or setting('HUGGINGFACE_API_TOKEN') or setting('HF_API_TOKEN')
                              or setting('HUGGINGFACE_TOKEN'))
        else:
            model = st.text_input('Model ID', value=default_model, key=f'model_{provider}')
            configured_key = setting(secret_name)
        user_key = st.text_input(f'{provider} token / API key', type='password', key=f'key_{provider}',
                                 help='Optional override if the owner has already configured a key. Not deliberately written to files.')
        api_key = user_key.strip() or configured_key
        st.caption('Using your key.' if user_key.strip() else ('Using the app owner’s configured key.' if api_key else 'Enter a token or API key to create AI scripts.'))
        if configured_key and not user_key.strip():
            st.warning('Requests use the app owner’s quota. Keep this deployment private or use your own token on a public app.')
        if provider == HF_PROVIDER:
            st.markdown('[Hugging Face access tokens](https://huggingface.co/settings/tokens)')
            if st.button('Test Hugging Face connection', disabled=not api_key, use_container_width=True,
                         help='Runs a tiny synthetic inference test; no document is sent. May use GPU quota.'):
                try:
                    with st.spinner('Testing the Space with a short synthetic prompt…'):
                        test_hf_connection(model, api_key)
                    st.success('Connection and Qwen inference successful.')
                except ValueError as exc:
                    st.error(str(exc))
        else:
            st.markdown('[Get a Groq API key](https://console.groq.com/keys)' if provider == 'Groq' else '[Get an OpenAI API key](https://platform.openai.com/api-keys)')
        minutes = st.select_slider('Target listening time (minutes)', options=[3, 5, 10], value=5)
        st.caption('Confirm consent in section 02, directly above Create AI script.')
        st.caption('Hugging Face ZeroGPU has queues and usage quotas. Other providers may charge. Audio synthesis stays on the Streamlit host.')

if 'script' not in st.session_state:
    st.session_state.script = ''

def load_example():
    st.session_state.script = SAMPLES[code]
    st.session_state.pop('extraction_info', None)

def clear_text():
    st.session_state.script = ''
    st.session_state.pop('extraction_info', None)
    st.session_state.pop('audio_result', None)
    st.session_state.pop('ai_draft_meta', None)
    st.session_state.pop('ai_draft_saved', None)
    st.session_state.pop('ai_draft', None)

left, right = st.columns([1.3, 1], gap='large')
with left:
    st.subheader('01 · Your source')
    source = st.radio('Input format', ['Paste text', 'PDF / Word'], horizontal=True)
    if source == 'PDF / Word':
        uploaded = st.file_uploader('Upload your document', type=['pdf', 'docx'], help='PDF or Word .docx, up to 20 MB.')
        options = {}
        if uploaded and uploaded.name.lower().endswith('.pdf'):
            with st.expander('Document reading options', expanded=True):
                options['remove_furniture'] = st.checkbox('Remove page numbers and recurring headers / footers', value=True)
                options['start'] = int(st.number_input('First page', min_value=1, value=1, step=1))
                options['end'] = int(st.number_input('Last page (0 = end of document)', min_value=0, value=0, step=1)) or None
                options['ocr'] = st.checkbox('Use OCR on scanned pages', value=False)
                if options['ocr']:
                    options['ocr_language'] = st.selectbox('OCR language', ['eng', 'fra', 'eng+fra'], format_func=lambda x: {'eng':'English','fra':'French','eng+fra':'English + French'}[x])
                st.caption(f'Up to {MAX_PAGES} pages per extraction. Complex layouts may need manual editing.')
        if uploaded and st.button('Extract & clean document', type='secondary', use_container_width=True):
            try:
                with st.spinner('Extracting readable text…'):
                    extracted = extract_document(uploaded.getvalue(), uploaded.name, **options)
                st.session_state.script = extracted.text
                st.session_state.pop('audio_result', None)
                st.session_state['extraction_info'] = (uploaded.name, extracted.removed, extracted.warnings)
            except Exception as exc:
                logger.exception('Document extraction failed')
                st.error(str(exc) if isinstance(exc, ValueError) else 'Could not read this document. Check that it is valid and not password-protected.')
        if st.session_state.get('extraction_info'):
            name, removed, warnings = st.session_state.extraction_info
            st.success(f'Last extracted: {name} · {removed} PDF margin lines removed.')
            for warning in warnings:
                st.warning(warning)
        st.caption('Review the extracted text below before generating audio. Word headers and footers are excluded by default.')
    st.markdown('**Narration text · editable preview**')
    b1, b2 = st.columns(2)
    b1.button('Load example', on_click=load_example, use_container_width=True)
    b2.button('Clear text', on_click=clear_text, use_container_width=True)
    script = st.text_area('Text to narrate', key='script', height=340,
                          placeholder='Paste an article, a story, a speech or your study notes here…')
    st.caption(f'{len(script):,} / {MAX_CHARS:,} characters · {len(script.split()):,} whitespace-separated words')
    if len(script) > MAX_CHARS:
        st.warning(f'This text exceeds the {MAX_CHARS:,}-character source limit. Edit it or extract a smaller page range. No text has been truncated.')
    if script.strip():
        st.download_button('Download cleaned text', script.encode('utf-8'), file_name='text2magic_narration.txt', mime='text/plain', use_container_width=True)
    valid_source = bool(script.strip()) and len(script) <= MAX_CHARS
    current_meta = (hashlib.sha256(script.encode('utf-8')).hexdigest(), mode, language, provider, model, minutes)
    narration = script
    turns = None
    draft_ready = mode == MODES[0]
    if mode != MODES[0]:
        st.subheader('02 · Prepare your AI script')
        st.caption(f'Script engine: {provider} · ' + ('Token configured' if api_key else 'Token missing'))
        consent = st.checkbox(f'I agree to send the source text to {provider} to generate the script.', key=f'consent_{provider}')
        blockers = []
        if not script.strip():
            blockers.append('Enter or extract your source text.')
        elif len(script) > MAX_CHARS:
            blockers.append(f'Reduce the source to {MAX_CHARS:,} characters or fewer.')
        if not api_key:
            blockers.append('Add a token in the sidebar or configure the provider key in Streamlit Secrets.')
        if not model or not model.strip():
            blockers.append('Configure the model or Hugging Face Space in the sidebar.')
        if not consent:
            blockers.append('Tick the consent checkbox above.')
        for blocker in blockers:
            st.warning(blocker)
        if st.button('Create AI script', type='primary', use_container_width=True,
                     disabled=bool(blockers)):
            try:
                with st.spinner('Writing a source-grounded listening script…'):
                    draft = generate_script(script, mode, language, minutes, provider, model, api_key)
                st.session_state.ai_draft_saved = draft
                st.session_state.ai_draft = draft
                st.session_state.ai_draft_meta = current_meta
            except ValueError as exc:
                st.error(str(exc))
            except Exception:
                logger.error('Script generation failed; inspect provider status')
                st.error('AI script generation failed. Check provider settings and retry.')
        draft_ready = st.session_state.get('ai_draft_meta') == current_meta
        if draft_ready:
            if 'ai_draft' not in st.session_state:
                st.session_state.ai_draft = st.session_state.get('ai_draft_saved', '')
            narration = st.text_area('Review and edit the generated script', key='ai_draft', height=300,
                        help='Verify facts against the source before creating audio. Podcast lines must begin HOST: or GUEST:.')
            st.session_state.ai_draft_saved = narration
            st.download_button('Download AI script', narration.encode('utf-8'), file_name='text2magic_script.txt', mime='text/plain')
            st.caption(f'{len(narration):,} characters · AI-generated text may contain errors. Target duration is approximate.')
            if mode == MODES[2]:
                try:
                    turns = parse_podcast(narration)
                    st.caption(f'{len(turns)} speaker turns · Speaker labels will not be spoken.')
                except ValueError as exc:
                    st.warning(str(exc))
                    draft_ready = False
        else:
            st.info('Create a script using the current source and settings. Changes to the source, mode, model, language or duration require a fresh script.')
    can_generate = valid_source and draft_ready and bool(narration.strip()) and len(narration) <= MAX_CHARS and (mode != MODES[2] or bool(guest_voice and turns))
    signature = (mode, narration, code, voice, guest_voice, speed, pause_ms, speaker_pause, current_meta)
    generate = st.button('🎙️ Generate audio', type='primary', use_container_width=True, disabled=not can_generate)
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
                callback = lambda value: progress.progress(value, text=f'Synthesizing speech… {value:.0%}')
                if mode == MODES[2]:
                    result = generate_dialogue(engine, turns, code, voice, guest_voice, speed, pause_ms, speaker_pause, callback)
                else:
                    result = engine.generate(narration, code, voice, speed, pause_ms, on_progress=callback)
                progress.empty()
                st.session_state.audio_result = dict(data=result.data, duration=result.duration,
                    elapsed=time.monotonic()-start, voice=voice, language=language,
                    speed=speed, pause_ms=pause_ms, script=narration, mode=mode, guest=guest_voice, signature=signature)
                status.update(label='Audio is ready', state='complete', expanded=False)
            except Exception:
                logger.exception('Speech synthesis failed')
                status.update(label='Audio generation failed', state='error', expanded=False)
                st.error('Unable to generate audio. Check your text language and retry. If this persists, review the server logs and installation instructions.')

with right:
    st.subheader('Your audio')
    saved = st.session_state.get('audio_result')
    if saved:
        with st.container(border=True):
            st.markdown(f"**{saved.get('mode', 'Full narration')}**")
            st.caption(f"{saved['language']} · {voice_label(saved['voice'])} · {saved['speed']:.2f}x")
            if saved.get('guest'):
                st.caption(f"Guest: {voice_label(saved['guest'])}")
            if saved.get('signature') != signature:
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
            st.write('Paste text or upload a document, choose a narrator and generate your audio. Listen here or save it for later.')
            st.caption('Try a voice preview in the sidebar before generating.')
    with st.expander('About the model and privacy'):
        st.write(f'Open-weight Hugging Face model: {MODEL_ID}. Inference runs on the server hosting this application; no paid speech API is called. Text and audio are kept in the current session rather than deliberately written to disk by the app. For AI modes, source text is sent to the selected external script provider only after consent. Avoid sensitive text when using a public hosted app or third-party provider.')
        st.write('Voice quality varies by language and narrator. English is generally the strongest; French has only one built-in voice.')

st.divider()
st.caption('Text2Magic · Built with Streamlit & Kokoro · [Model card and attributions](https://huggingface.co/hexgrad/Kokoro-82M)')
