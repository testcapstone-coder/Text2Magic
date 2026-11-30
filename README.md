# Text2Magic — AI Voice Studio

A standalone Streamlit text-to-speech application using the open-weight [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) model. Choose from all 54 official voice IDs across 8 languages (9 language/accent settings), preview a voice, paste or extract up to 25,000 characters per audio generation, adjust speed and pauses, generate audio, and download mono 24 kHz WAV. No speech API key is needed. The app uses one shared CPU model and generates language pipelines on demand.

## Run locally (macOS)

Install Homebrew if necessary, then open Terminal in this folder:

```bash
brew install python@3.11 espeak-ng tesseract tesseract-lang
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501. The first generation downloads model files from Hugging Face and may initialize language dictionaries. Internet access is needed for first use of uncached assets. For Linux, install `espeak-ng`, `libespeak-ng1`, `tesseract-ocr`, `tesseract-ocr-eng` and `tesseract-ocr-fra` through the system package manager before installing the Python dependencies. The app uses CPU on both platforms and does not need Ollama.

## Deploy on Streamlit Community Cloud

1. Extract the ZIP. Create a GitHub repository (suggested name `text2magic`) and commit the **contents** of this folder, including the hidden `.streamlit` directory.
2. Open https://share.streamlit.io/ and choose **Create app** / deploy from GitHub.
3. Select your repository, branch `main`, and main file `app.py`.
4. In advanced settings, select Python **3.11** (recommended for compatibility). No secrets are required.
5. Choose a free available subdomain such as `text2magic`, then deploy. The actual URL is assigned by Streamlit.
6. Test an English voice first, then French and other languages. Check the app logs if a dependency, download, or synthesis fails.

`requirements.txt` lists Python dependencies and `packages.txt` lists Linux system dependencies. The CPU-specific PyTorch wheel keeps Linux installs smaller. Streamlit Cloud has resource limits; model/dictionary download, multiple active users, and long text may cause slowdowns or memory errors. If needed, reduce the character limit, remove optional Japanese/Mandarin support and extras together, or deploy on a larger CPU host. Cloud inference runs on the host, not on the visitor's device.

## Document-to-audio (V2)

1. Select **PDF / Word**, upload a PDF or `.docx` (up to 20 MB), then select the PDF page range if applicable. A maximum of 100 pages can be extracted at a time.
2. Keep **Remove page numbers and recurring headers / footers** enabled for standard PDFs. The parser uses page coordinates and repeated margin text; it does not strip all numbers from the document. Turn cleanup off if it removes meaningful marginal content.
3. For image-only PDFs, enable **Use OCR on scanned pages** and choose English, French or both. OCR is optional, uses Tesseract, and may miss or misrecognize characters. Scans with a substantial existing text layer do not receive OCR; text embedded in images and charts is not interpreted.
4. Click **Extract & clean document**. Review and edit the full extracted text or download a TXT copy. No generative model rewrites or summarizes the document. Word extraction includes body paragraphs and top-level tables in source order; Word headers and footers are excluded by design. Save older `.doc` files as `.docx` first.
5. Select a voice matching the document language and generate/download the WAV. For long documents, narrate up to 25,000 characters at a time. Larger text is not silently truncated: choose smaller PDF page ranges or manually split the preview into sections. Longer WAV files may be large and slow on free cloud instances.

Extraction is best for single-column text documents. Multi-column PDFs, tables, footnotes, floating Word text boxes, equations, embedded images, complex page layouts, and unusual page numbering may require manual cleanup. Word footnotes/endnotes, nested tables, and some embedded objects are not extracted. Repeated marginal text and page labels are detected heuristically and may be missed or occasionally misclassified; check the preview against the source. Uploaded files and extracted text are processed on the host, not sent to a separate extraction API. No Ollama or LLM is required.

## Smoke test

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python -m py_compile app.py tts.py documents.py
```

Fourteen unit tests cover PDF and Word extraction, pagination cleanup, preservation of body numbers, cross-page joining, scan warnings, voice identifiers/count, segmentation, input validation, WAV format, mock multi-section generation, and empty output. These tests do not download or invoke real model weights. For a real end-to-end smoke test after installation:

```bash
python - <<'PY'
from tts import SpeechEngine
engine = SpeechEngine()
result = engine.generate('Welcome to Text2Magic. This is a voice test.', 'a', 'af_heart')
with open('smoke.wav', 'wb') as f:
    f.write(result.data)
print('Generated', result.duration, 'seconds')
PY
```

Then verify playback, WAV download, voice switching, different speeds, a long multi-paragraph text, and non-English narration in the Streamlit interface. Real model inference and cloud deployment were not run in the authoring environment; dependencies are specified but not installation-tested here.

## Structure

- `app.py` — Streamlit interface, session state, playback and download.
- `documents.py` — PDF and DOCX extraction, margin cleanup, and optional scanned-page OCR.
- `requirements-dev.txt` — additional dependencies for test fixtures.
- `tts.py` — voice catalogue, text splitting, model initialization, audio synthesis and WAV encoding.
- `requirements.txt` — Python dependencies.
- `packages.txt` — Debian packages for Streamlit Cloud.
- `.streamlit/config.toml` — theme.
- `tests/test_tts.py` — offline unit tests.

## Limitations and credits

This is speech synthesis, not translation. Select a language matching the input. Voice quality varies; French has one official voice and Arabic is not supported by this model. Chunking is a heuristic and unusual text, very long individual words, symbols, or mixed languages may be pronounced incorrectly or truncated. Audio is WAV only. Text and generated audio remain in application session state rather than being intentionally persisted; public hosting is not suitable for confidential material without further controls.

Kokoro model weights are Apache-2.0 licensed. See the [model card](https://huggingface.co/hexgrad/Kokoro-82M) and [voice catalogue](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md) for upstream credits and voice-specific dataset attributions, including SIWIS and Japanese voices. [Streamlit Cloud deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).
