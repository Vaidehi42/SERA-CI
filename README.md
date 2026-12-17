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
| Urgency 0–100 | sustained median over 3 windows, fear/sad/angry weighted, all in `config.py` |
| Honesty | distress = labelled combined score; nervousness = measured features marked "not validated"; "Uncertain" below 40 % confidence |
| Privacy | audio only in memory / one temp file deleted in `finally`; size + type limits; same-origin only; binds to 127.0.0.1 |

## Files

```
app.py              Flask + Socket.IO server (/, /analyse, /health, /config, live events)
config.py           ALL weights, thresholds, limits (edit urgency here)
emotion_model.py    FunASR wrapper + label mapping ("生气/angry" -> angry)
audio_utils.py      ffmpeg decode, windowing, silence gate, measured features
urgency.py          0-100 sustained urgency + plain explanation
pipeline.py         windows -> model -> urgency -> result JSON
static/live.js, static/pcm-worklet.js   browser live capture
index.html          the existing red/black UI (upgraded, not rebuilt)
test_core.py        unit tests (no model/ffmpeg needed)
smoke_test.py       end-to-end check against the running server
evaluate_ravdess.py per-emotion evaluation on RAVDESS
```

## Windows setup (exact steps)

1. Install **Python 3.10 or 3.11** from python.org (tick "Add python.exe to PATH").
2. Install **ffmpeg**: open PowerShell and run `winget install Gyan.FFmpeg`, then **close and reopen PowerShell**.
   Check: `ffmpeg -version`. (Manual alternative: download a build from gyan.dev, unzip to `C:\ffmpeg`,
   add `C:\ffmpeg\bin` to PATH, or set `SERA_FFMPEG=C:\ffmpeg\bin\ffmpeg.exe`.)
3. In the project folder:
   python -m venv .venv
   .venv\Scripts\activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
The first install is large (PyTorch). If `torch` fails, install the CPU build from pytorch.org, then rerun the last command.
4. Run the unit tests (no model needed): `python -m unittest test_core -v`
5. Start the server: `python app.py`. The **first start downloads the model** (internet needed, a few hundred MB, from ModelScope).
6. Open **http://127.0.0.1:5000** (open it through Flask, not by double-clicking `index.html`).
Microphone access works on `127.0.0.1`/`localhost`; other machines need HTTPS.
7. End-to-end check (second terminal, venv active): `python smoke_test.py`

## Evaluation (RAVDESS)

1. Download `Audio_Speech_Actors_01-24.zip` from https://zenodo.org/records/1188976 and unzip.
2. `python evaluate_ravdess.py --data "C:\path\to\Audio_Speech_Actors_01-24" --limit 40`
(`--limit 0` = all 1,440 files, slower.)
3. Results are written to `evaluation/ravdess_results.md`.

The model was evaluated on 140 RAVDESS clips (20 per emotion, 7 emotions) and classified 132 correctly (94.3%). Angry, sad and disgusted: 100%. Neutral and surprised: 95%. Happy: 90%. Fearful: 80% — the weakest category, which matters here since missing a frightened caller is the costliest kind of error.

This is not a claim that the system is "94% accurate." RAVDESS is acted, studio-quality North-American English. It says nothing about accuracy on real police calls, Hindi, Marathi, Indian accents or phone-quality audio, and it tests emotion labels only — not the urgency score itself. The model was not trained by this project; it is a pretrained model that was evaluated against this benchmark, and it may have been trained on RAVDESS or similar data, which would make this figure optimistic.

## Tuning urgency

Open `config.py`: `URGENCY_WEIGHTS`, `SUSTAIN_WINDOWS`, `HIGH_THRESHOLD`, `MEDIUM_THRESHOLD`.
These are reasoned starting values, **not** tuned on real call data.

## What I could NOT run or test (be aware)

- **Nothing was executed.** This environment has no Python, ffmpeg, FunASR or microphone. Every Python file and the
browser code were written but **not run**. Please run steps 4, 5 and 7 above and send me any error text.
- The FunASR call (`AutoModel.generate` with a NumPy array, `labels`/`scores` keys) follows the documented emotion2vec+
usage but is unverified here; if the array input fails, the code falls back to a temporary WAV automatically.
- The exact English label strings from FunASR were not observed; the mapper is covered by unit tests for the expected formats.
- Live microphone streaming, AudioWorklet, Socket.IO and the timeline UI are untested in a real browser session.
- Accuracy figures exist only for RAVDESS (acted, studio-quality, English — see Evaluation above); real-call accuracy has not been measured.
- Accuracy on **Hindi, Marathi, Indian accents and phone-quality audio is not validated** (also stated on the About page).

## Next step (Step 2, after you confirm Step 1 works)

Officer login with hashed passwords, SQLite metadata history replacing `localStorage`, confirm/override urgency with a note
and an audit trail (who / what / when), and server-side dashboard statistics.
