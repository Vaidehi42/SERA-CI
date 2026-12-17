# SERA·CI — Speech Emotion Recognition for Cybercrime Investigation (prototype)

Real-time and recorded call analysis that gives officers an **indicative** urgency signal.
Emotion predictions are **not evidence** of intent, honesty or guilt. A human always decides.

> **Status: Step 1 of 2 (backend first).**
> Done: fixes, emotion2vec+ model, live analysis, uploaded-call timeline, urgency scoring, tests, evaluation script.
> **Not done yet (Step 2):** officer login (hashed passwords), SQLite metadata history, human confirm/override log, consent
> audit. History and the dashboard currently still use this browser's `localStorage` (`sera_history`, metadata only, no audio).

## What changed in this step

| Request | Where |
|---|---|
| Live recording fix (`WaveSurfer.Record`) | already correct in `index.html` (`WaveSurfer.Record`); verified by reading the code, not by running it |
| Paid icon `fa-waveform-lines` | not present in the uploaded file; `fa-wave-square` is used |
| Dashboard computed from saved analyses, with empty state | `updateDashboard()` in `index.html` |
| Out-of-date "simulated" / Hugging Face text | replaced on Analyse, Results, About, Dashboard, Home, footer |
| Fake "frequency irregularities" / "reduced energy" | removed; replaced by measured pitch variation, speaking-rate proxy and pauses (`audio_utils.measure_features`) |
| Model | `iic/emotion2vec_plus_base` via FunASR, name configurable (`SERA_MODEL`) |
| Live windows | AudioWorklet → 16 kHz mono → 4 s WAV every 2 s → Socket.IO (`static/live.js`) |
| Uploaded calls | sliding 4 s windows, clickable timeline, play a moment |
| Urgency 0–100 | sustained median over 3 windows, fear/sad/angry
