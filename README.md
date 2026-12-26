# SERA·CI — Speech Emotion Recognition for Cybercrime Investigation (prototype)

Real-time and recorded call analysis that gives officers an **indicative** urgency signal.
Emotion predictions are **not evidence** of intent, honesty or guilt. A human always decides.

> **Status: Step 1 + Step 2 complete.**
> Done: fixes, emotion2vec+ model, live analysis, uploaded-call timeline, urgency scoring,
> unit tests, evaluation script, **officer login (PBKDF2-hashed passwords), SQLite metadata
> history (replacing `localStorage`), human confirm/override reviews with required notes,
> consent recording and an audit log (who / what / when)**.
> Audio is still never stored; only analysis metadata, review notes and account/audit events
> live in `data/sera.sqlite3` (gitignored).

## What changed in Step 1 (consistency fixes)

| Request | Where |
|---|---|
| Repo layout paths | `backend/app.py` serves `frontend/index.html` and `frontend/static/`; tests and evaluation add `backend/` to `sys.path` |
| Live recording + live analysis | one microphone stream (`frontend/static/live.js` + `pcm-worklet.js`) powers both the live Socket.IO analysis and the full recording used by "Analyse recording" |
| Out-of-date "simulated" / Hugging Face text | replaced on Analyse, Results, About, Dashboard, Home, footer |
| Fake "frequency irregularities" / "reduced energy" | removed; replaced by measured pitch variation, speaking-rate proxy and pauses (`audio_utils.measure_features`) |
| Model | `iic/emotion2vec_plus_base` via FunASR, name configurable (`SERA_MODEL`) |
| Live windows | AudioWorklet → 16 kHz mono → 4 s WAV every 2 s → Socket.IO; live timeline + full-record WAV for upload |
| Uploaded calls | sliding 4 s windows, clickable timeline, play a moment |
| Urgency 0–100 | causal rolling median over 3 windows, fear/sad/angry weighted, all in `config.py`; same cap logic in live and upload |
| Honesty | distress = labelled combined score; nervousness = measured features marked "not validated"; "Uncertain" below 40 % confidence |
| Frontend result handling | `other` / `unknown` dominant labels supported; accepted upload formats match backend (WAV, MP3, M4A, OGG, WebM) |
| Offline assets | Inter, JetBrains Mono and Font Awesome vendored under `frontend/static/vendor/` (no CDN calls) |
| Privacy | audio only in memory / one temp file deleted in `finally`; size + type limits; same-origin only; binds to 127.0.0.1 |

## What changed in Step 2 (accounts, history, review, audit)

| Feature | Where / behaviour |
|---|---|
| Officer login | `POST /api/login`, signed HttpOnly session cookie (`SameSite=Lax`, 8 h), CSRF token required on every state-changing request |
| Password storage | PBKDF2-HMAC-SHA256 with a random salt (`backend/database.py`); no plaintext passwords anywhere |
| Roles | `officer`, `supervisor`, `admin`; audit log visible to `supervisor` and `admin` only |
| SQLite metadata history | `data/sera.sqlite3` — `cases` table stores only analysis metadata (no audio, no filename, no transcript) |
| Dashboard statistics | computed server-side in SQLite: totals, current High urgency, today, average confidence, pending reviews, overrides, emotion distribution, 7-day counts, recent cases |
| Human review | each saved case can be **confirmed** or **overridden** to Low/Medium/High with a mandatory note; model output stays unchanged, `effectiveUrgency` reflects the human decision |
| Consent audit | clicking Accept on the live-recording consent box records a consent event in `consents` and `audit_log` before the recorder unlocks |
| Audit log | `audit_log` records login / failed login / logout, consent, analyses run, saved cases, confirm/override decisions, account creation and password changes |
| Account management | `python backend/manage.py create-user …`, `set-password`, `list-users`, `init-db` |
| Frontend | login screen, header user chip/logout, server-backed History with reviews, review form in the report modal, Audit log page for supervisors/admins |

Notes on the review workflow:
- The original model urgency is preserved (`cases.urgency`); the human decision is stored in `reviews` and applied as `effectiveUrgency` in the UI and dashboard counts.
- A review note is required; override must choose a different level. Every review is also appended to the audit log.
- Saved cases cannot be deleted from the UI, so the review trail stays intact.

## Files

```
backend/app.py             Flask + Socket.IO server, auth/CSRF, API routes, live events
backend/config.py          ALL weights, thresholds, limits, DB/session settings
backend/database.py        SQLite schema + users, consents, cases, reviews, audit, dashboard
backend/manage.py          CLI to create users / reset passwords / list accounts
backend/emotion_model.py   FunASR wrapper + label mapping ("生气/angry" -> angry)
backend/audio_utils.py     ffmpeg decode, windowing, silence gate, measured features
backend/urgency.py         0-100 causal sustained urgency + plain explanation
backend/pipeline.py        windows -> model -> urgency -> result JSON
frontend/index.html        the red/black UI + login gate, dashboard, history, review modal, audit page
frontend/static/live.js, pcm-worklet.js   single-stream live capture + analysis
frontend/static/vendor/    Chart.js, WaveSurfer, Socket.IO, fonts, Font Awesome
tests/test_core.py         unit tests (no model/ffmpeg needed; API tests run when Flask is present)
tests/smoke_test.py        end-to-end check against the running server (login + /analyse)
evaluation/evaluate_ravdess.py   per-emotion evaluation on RAVDESS
evaluation/ravdess_results.md    saved evaluation report
data/                      created at runtime: sera.sqlite3 + secret.key (gitignored)
```

## Windows setup (exact steps)

1. Install **Python 3.10 or 3.11** from python.org (tick "Add python.exe to PATH").
2. Install **ffmpeg**: open PowerShell and run `winget install Gyan.FFmpeg`, then **close and reopen PowerShell**.
   Check: `ffmpeg -version`. (Manual alternative: download a build from gyan.dev, unzip to `C:\ffmpeg`,
   add `C:\ffmpeg\bin` to PATH, or set `SERA_FFMPEG=C:\ffmpeg\bin\ffmpeg.exe`.)
3. In the project folder:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
   The first install is large (PyTorch). If `torch` fails, install the CPU build from pytorch.org, then rerun the last command.
4. Run the unit tests (no model needed): `python -m unittest discover -s tests -p "test_core.py" -v`
5. Create the first account (prompts for the password; use `--role admin` or `supervisor` if you need the audit page):
   ```
   python backend/manage.py create-user admin --name "Your Name" --role admin
   ```
   Then add officer accounts:
   ```
   python backend/manage.py create-user dsouza --name "Insp. D'Souza" --role officer
   ```
6. Start the server from the project root: `python backend/app.py`. The **first start downloads the model** (internet needed, a few hundred MB, from ModelScope). It also creates `data/sera.sqlite3` and `data/secret.key` if missing.
7. Open **http://127.0.0.1:5000** (open it through Flask, not by double-clicking `frontend/index.html`).
   Microphone access works on `127.0.0.1`/`localhost`; other machines need HTTPS.
8. End-to-end check (second terminal, venv active):
   ```
   $env:SERA_USER = "admin"
   $env:SERA_PASSWORD = "your-password"
   python tests/smoke_test.py
   ```

### Optional environment variables

| Variable | Default | Purpose |
|---|---|---|
| `SERA_DB` | `data/sera.sqlite3` | SQLite database path |
| `SERA_DATA_DIR` | `<project>/data` | Where `secret.key` (session signing key) is stored |
| `SERA_SECRET_KEY` | generated into `data/secret.key` | Explicit Flask session signing key |
| `SERA_SESSION_HOURS` | `8` | Login session lifetime |
| `SERA_COOKIE_SECURE` | `0` | Set to `1` when serving over HTTPS |
| `SERA_USER`, `SERA_PASSWORD` | — | Credentials used by `tests/smoke_test.py` |

## API overview

Public: `GET /`, `/static/*`, `/health`, `/config`.
Auth: `POST /api/login`, `POST /api/logout`, `GET /api/me`, `POST /api/consent`.
Requires login (and `X-CSRF-Token` on POST): `POST /analyse`, `POST /api/cases`, `GET /api/cases`, `GET /api/cases/<caseId>`, `POST /api/cases/<caseId>/review`, `GET /api/dashboard`.
Supervisor/admin only: `GET /api/audit`.
Live Socket.IO (`/socket.io`): the handshake is rejected unless the session belongs to an active user.

## Evaluation (RAVDESS)

1. Download `Audio_Speech_Actors_01-24.zip` from https://zenodo.org/records/1188976 and unzip.
2. `python evaluation/evaluate_ravdess.py --data "C:\path\to\Audio_Speech_Actors_01-24" --limit 40`
(`--limit 0` = all 1,440 files, slower.)
3. Results are written to `evaluation/ravdess_results.md`.

The model was evaluated on 140 RAVDESS clips (20 per emotion, 7 emotions) and classified 132 correctly (94.3%). Angry, sad and disgusted: 100%. Neutral and surprised: 95%. Happy: 90%. Fearful: 80% — the weakest category, which matters here since missing a frightened caller is the costliest kind of error.

This is not a claim that the system is "94% accurate." RAVDESS is acted, studio-quality North-American English. It says nothing about accuracy on real police calls, Hindi, Marathi, Indian accents or phone-quality audio, and it tests emotion labels only — not the urgency score itself. The model was not trained by this project; it is a pretrained model that was evaluated against this benchmark, and it may have been trained on RAVDESS or similar data, which would make this figure optimistic.

## Tuning urgency

Open `backend/config.py`: `URGENCY_WEIGHTS`, `SUSTAIN_WINDOWS`, `HIGH_THRESHOLD`, `MEDIUM_THRESHOLD`.
These are reasoned starting values, **not** tuned on real call data.

## What has and has not been run (be aware)

- **Unit tests:** `tests/test_core.py` includes urgency, audio, database (users, consent, cases, reviews, audit, dashboard) and Flask API tests (auth, CSRF, save/review/audit). Run with `python -m unittest discover -s tests -p "test_core.py" -v`.
- **End-to-end smoke test:** `tests/smoke_test.py` logs in, sends a synthetic 6 s tone to `/analyse` and checks the result shape.
- **RAVDESS evaluation:** `evaluation/ravdess_results.md` was produced by running `evaluate_ravdess.py` on 140 clips (see Evaluation above).
- **Real browser session:** after Step 2, please verify login, consent, live recording, save, reviewing and the audit page manually in Chrome/Edge on your machine.
- The FunASR call (`AutoModel.generate` with a NumPy array, `labels`/`scores` keys) follows the documented emotion2vec+ usage; if the array input fails, the code falls back to a temporary WAV automatically.
- The exact English label strings from FunASR were not observed; the mapper is covered by unit tests for the expected formats.
- Accuracy figures exist only for RAVDESS (acted, studio-quality, English — see Evaluation above); real-call accuracy has not been measured.
- Accuracy on **Hindi, Marathi, Indian accents and phone-quality audio is not validated** (also stated on the About page).
