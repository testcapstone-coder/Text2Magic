# V4 deployment acceptance checklist

- [ ] Push all project files including `.streamlit/config.toml` to the GitHub repository. Never commit a real API key.
- [ ] Deploy or reboot the existing app with Python 3.11 and `app.py` as entrypoint. Check dependency install logs.
- [ ] Full narration: paste a short English paragraph, preview a voice, generate and download WAV with no key.
- [ ] PDF: upload a document with repeated headings and page numbers. Verify cleaned preview and preserved body numbers. Test scanned PDF OCR separately.
- [ ] Word: upload DOCX, verify paragraphs/table order, generate audio.
- [ ] Hugging Face: preserve the existing HF token in this app’s secrets, set HF_SPACE_ID if needed, choose the default Hugging Face engine and run Test Hugging Face connection.
- [ ] Briefing: choose Hugging Face, use the configured token and consent, create script, edit a sentence, generate WAV. Confirm no request is possible before consent.
- [ ] Podcast: choose two distinct English voices, generate transcript, verify HOST/GUEST labels, generate audio; verify audible speaker switching and absence of spoken labels.
- [ ] Change source, target language, duration or model; confirm a new AI script is required. Verify old audio is identified as stale.
- [ ] Test an invalid key, provider rate limit and malformed transcript; check friendly errors.
- [ ] Test a longer document within the source limit and observe CPU/memory. Avoid concurrent long synthesis on small hosts.

Offline unit tests and syntax compilation were run successfully. No live provider call, actual Kokoro inference, Streamlit UI runtime or cloud deployment was performed in the build environment.

- [ ] Verify Groq/OpenAI optional providers still work if configured; no automatic fallback.
- [ ] Confirm owner quota is not exposed to public visitors unless intended.
- [ ] Try 3-minute Qwen generation first; test longer targets after validating quota and latency.
