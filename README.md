# SERA·CI — Speech Emotion Recognition for Cybercrime Investigation (prototype)

Real-time and recorded call analysis that gives officers an **indicative** urgency signal.
Emotion predictions are **not evidence** of intent, honesty or guilt. A human always decides.

> **Status: Steps 1–4 complete.**
> Done: fixes, emotion2vec+ model, live analysis, uploaded-call timeline, urgency scoring,
> unit tests, evaluation script, **officer login (PBKDF2-hashed passwords), SQLite metadata
> history (replacing `localStorage`), human confirm/override reviews with required notes,
> consent recording and an audit log (who / what / when)**, login rate limiting, case export
> (CSV + per-case Markdown report), a small validation on public Hindi/Marathi/Indian-English
> speech clips (see Validation below; not real call data), and **web-based password change
> plus a supervisor/admin user-management screen (create, deactivate/reactivate, reset
> password), all audited**.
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

## What changed in Step 3 (validation, login rate limiting, case export)

| Item | Where / behaviour |
|---|---|
| Public regional-language validation | `evaluation/download_validation_data.py` fetches 108 public clips into gitignored `evaluation/data/` (acted Hindi/Urdu Rasa, audiobook Hindi Vaani with weak labels, neutral read Marathi FLEURS, mixed-tone Indian-English Humyn); `evaluation/validate_urgency.py` runs the real analysis pipeline and writes `evaluation/validation_results.md` |
| Login rate limiting | `backend/rate_limit.py` keeps in-memory sliding counters per username (default 5 failures / 5 min → 5 min lockout) and per client IP (20 failures / 5 min across usernames); `POST /api/login` returns HTTP 429 with `Retry-After` and a generic message while locked, and writes a `login_blocked` audit event. A successful login clears the username counter, not the IP counter. State resets when the server restarts |
| Case export | `GET /api/cases/export.csv` exports all saved cases (metadata, model output, effective urgency and latest review) as UTF-8 CSV with spreadsheet-formula-injection protection; `GET /api/cases/<caseId>/report.md` exports a single case as a Markdown report. Both require login, audit (`cases_exported` / `case_exported`) and never include audio |
| Frontend | History toolbar has **Export CSV**; each case report has **Export report** |

## What changed in Step 4 (web password change, user management)

| Item | Where / behaviour |
|---|---|
| Change own password | Header **Password** button opens a form that requires the current password, then a new password (min 8 characters) with confirmation. `POST /api/me/password` reuses `database.change_password` (same PBKDF2 hashing) and requires login + CSRF. Success audits `password_changed`; a wrong current password returns HTTP 400 without logging the user out and audits `password_change_failed` |
| User management screen | **Users** nav page, visible and accessible only to `supervisor` and `admin` roles (officers get 403 from the API and are redirected away from the page). Lists accounts with username, name, role, active status, last sign-in and creation time |
| Create user | Form with username, display name, role and initial password; calls `POST /api/users`, which reuses `database.create_user` validation/hashing and audits `user_created` attributed to the acting supervisor/admin |
| Deactivate / reactivate | Per-user button calls `POST /api/users/<username>/status` with `{active: true/false}`. Deactivated users cannot sign in and their existing sessions stop working; accounts are never deleted, so case/review history stays intact. Self-deactivation is blocked. Audits `user_deactivated` / `user_reactivated` |
| Reset another user's password | Per-user **Reset password** button opens a modal and calls `POST /api/users/<username>/password` with `{newPassword}`. The target must be another user (use Change password for your own account). Reuses `database.set_password` and audits `password_reset` attributed to the actor with the target username in the detail. Existing sessions of the target are not forcibly signed out by a reset (deactivation does that) |
| Role limits | Supervisors see and use the Users page, but only admins can create admin accounts or deactivate/reset an admin account; the API enforces this with `403`, and the UI disables those controls. Since self-deactivation is refused, an active admin cannot lock out the last admin |

Account-management notes:
- All mutating calls require the existing logged-in session and `X-CSRF-Token`; APIs are role-gated server-side, not just hidden in the UI.
- Passwords are never returned by the user list API and are still stored only as PBKDF2-HMAC-SHA256 hashes.

## Files

```
backend/app.py             Flask + Socket.IO server, auth/CSRF, API routes, live events
backend/config.py          ALL weights, thresholds, limits, DB/session settings
backend/database.py        SQLite schema + users, consents, cases, reviews, audit, dashboard, account helpers
backend/manage.py          CLI to create users / reset passwords / list accounts (web UI covers the same actions)
backend/emotion_model.py   FunASR wrapper + label mapping ("生气/angry" -> angry)
backend/audio_utils.py     ffmpeg decode, windowing, silence gate, measured features
backend/urgency.py         0-100 causal sustained urgency + plain explanation
backend/pipeline.py        windows -> model -> urgency -> result JSON
backend/rate_limit.py      in-memory per-username and per-IP login rate limiter
backend/exporting.py       CSV / Markdown export formatting + formula-injection protection
frontend/index.html        the red/black UI + login gate, dashboard, history, review modal, audit page
frontend/static/live.js, pcm-worklet.js   single-stream live capture + analysis
frontend/static/vendor/    Chart.js, WaveSurfer, Socket.IO, fonts, Font Awesome
tests/test_core.py         unit tests (no model/ffmpeg needed; API tests run when Flask is present)
tests/smoke_test.py        end-to-end check against the running server (login + /analyse)
evaluation/evaluate_ravdess.py   per-emotion evaluation on RAVDESS
evaluation/ravdess_results.md    saved evaluation report
evaluation/download_validation_data.py   downloader for the public validation clips
evaluation/validate_urgency.py   regional-language validation run + threshold sensitivity report
evaluation/validation_results.md  saved validation report (read its limitations)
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
| `SERA_LOGIN_MAX_FAILURES` | `5` | Failed logins allowed per username inside the window before lockout (`0` disables) |
| `SERA_LOGIN_MAX_IP_FAILURES` | `20` | Failed logins allowed per client IP inside the window across all usernames (`0` disables) |
| `SERA_LOGIN_WINDOW_SECONDS` | `300` | Sliding window for counting failures |
| `SERA_LOGIN_LOCKOUT_SECONDS` | `300` | Lockout duration once a limit is reached |
| `SERA_USER`, `SERA_PASSWORD` | — | Credentials used by `tests/smoke_test.py` |

## API overview

Public: `GET /`, `/static/*`, `/health`, `/config`.
Auth: `POST /api/login`, `POST /api/logout`, `GET /api/me`, `POST /api/consent`, `POST /api/me/password`.
`POST /api/login` returns `429` with a `Retry-After` header and `{"retryAfter": seconds}` after too many failed attempts for that username or client IP.
`POST /api/me/password` takes `{"currentPassword", "newPassword"}` and requires login + `X-CSRF-Token`; a wrong current password returns `400` so the existing session stays usable.
Requires login (and `X-CSRF-Token` on POST): `POST /analyse`, `POST /api/cases`, `GET /api/cases`, `GET /api/cases/export.csv`, `GET /api/cases/<caseId>`, `GET /api/cases/<caseId>/report.md`, `POST /api/cases/<caseId>/review`, `GET /api/dashboard`.
Supervisor/admin only: `GET /api/audit`, `GET /api/users`, `POST /api/users` (`{username, displayName, role, password}` -> 201), `POST /api/users/<username>/status` (`{active: true|false}`), `POST /api/users/<username>/password` (`{newPassword}`). The user-management POSTs require login + `X-CSRF-Token`; resetting your own password through the admin route is refused, and you cannot deactivate your own account. Supervisors cannot create admin accounts or deactivate/reset an admin account (`403`).
Live Socket.IO (`/socket.io`): the handshake is rejected unless the session belongs to an active user.
Exports contain metadata, model output and human review history only — audio is never stored or exported. CSV cells starting with `=`, `+`, `-`, `@`, tab or carriage return are prefixed with `'` before quoting so spreadsheet apps do not run them as formulas.

## Evaluation (RAVDESS)

1. Download `Audio_Speech_Actors_01-24.zip` from https://zenodo.org/records/1188976 and unzip.
2. `python evaluation/evaluate_ravdess.py --data "C:\path\to\Audio_Speech_Actors_01-24" --limit 40`
(`--limit 0` = all 1,440 files, slower.)
3. Results are written to `evaluation/ravdess_results.md`.

The model was evaluated on 140 RAVDESS clips (20 per emotion, 7 emotions) and classified 132 correctly (94.3%). Angry, sad and disgusted: 100%. Neutral and surprised: 95%. Happy: 90%. Fearful: 80% — the weakest category, which matters here since missing a frightened caller is the costliest kind of error.

This is not a claim that the system is "94% accurate." RAVDESS is acted, studio-quality North-American English. It says nothing about accuracy on real police calls, Hindi, Marathi, Indian accents or phone-quality audio, and it tests emotion labels only — not the urgency score itself. The model was not trained by this project; it is a pretrained model that was evaluated against this benchmark, and it may have been trained on RAVDESS or similar data, which would make this figure optimistic.

## Validation (Hindi / Marathi / Indian English speech)

Run `python evaluation/download_validation_data.py` (downloads 108 clips into gitignored `evaluation/data/`), then `python evaluation/validate_urgency.py`. Full per-clip results, confusion matrix, threshold sweeps and limitations are in [`evaluation/validation_results.md`](evaluation/validation_results.md).

**No real cybercrime calls were used.** The clips are public acted, audiobook or read speech, not phone-quality police calls, and no Marathi emotion-labelled data was available. Marathi was tested only for false alarms on neutral read speech.

| Check | Result | Caveat |
|---|---|---|
| Rasa Hindi/Urdu acted (36 clips, 6 Ekman emotions, ~5 s) | top-1 accuracy **30.6%** (11/36), balanced recall 30.6%; angry 5/6, happy 3/6, surprised 2/6, fearful 1/6, disgusted 0/6, sad 0/6 | acted studio speech, Hindi+Urdu mixed, tiny sample; 0/36 were marked Uncertain (<40% confidence) |
| Vaani Hindi narration (32 clips, weak ear-assigned tags) | elevated sensitivity 18.8% (3/16), low specificity 87.5% | labels are weak and not a benchmark |
| FLEURS Marathi neutral read (24 clips) | **3/24 (12.5%) false alarms** at Medium/High (scores 57, 79, 84; two High) | neutral read speech, no Marathi emotion labels |
| Humyn Indian-English mixed-tone (16 clips, 4 tones per clip) | 3/16 clips reached High; 7/16 had at least one raw 4 s window with risk ≥55 | no section timestamps, so cannot check alignment with the angry part |
| Urgency screening at current thresholds (92 labelled clips) | elevated sensitivity **41.2%** (14/34), specificity **84.5%** (49/58); acted Rasa 61.1%/77.8% | "elevated" is derived from emotion labels, not officer-assessed urgency |
| Extra unlabelled clip `cybercrime_distress_test.wav` (18.6 s) | Low, score 10, marked Uncertain (dominant Uncertain 34%) | not scored in metrics |

**Thresholds were left unchanged** (`MEDIUM_THRESHOLD=30`, `HIGH_THRESHOLD=55`). In the sweep on these clips, 30 was already the best `MEDIUM_THRESHOLD` for balanced accuracy on the acted clips (69.4%). `HIGH_THRESHOLD` is flat from 40 to 55; raising it to 60 would drop one false High (the Marathi clip at 57) but 80 would still leave the Marathi false High at 84, and 85 suppresses every true High too. No threshold value fixes the reliability problem. Changing thresholds on this many clips would be overfitting; collect real, consented, officer-labelled calls before tuning in earnest.

## Tuning urgency

Open `backend/config.py`: `URGENCY_WEIGHTS`, `SUSTAIN_WINDOWS`, `HIGH_THRESHOLD`, `MEDIUM_THRESHOLD`.
These are reasoned starting values, checked for sensitivity on the small public validation set above, **not** tuned on real call data. The validation did not justify changing any threshold.

## What has and has not been run (be aware)

- **Unit tests:** `tests/test_core.py` includes urgency, audio, database (users, consents, cases, reviews, audit, dashboard, password change/reset, deactivate/reactivate), validation metric helpers, login rate limiter, export formatting and Flask API tests (auth, CSRF, 403 role checks and supervisor/admin boundary, rate-limit 429, password change, user management, save/review/audit, exports). Run with `python -m unittest discover -s tests -p "test_core.py" -v`. API tests need Flask installed.
- **End-to-end smoke test:** `tests/smoke_test.py` logs in, sends a synthetic 6 s tone to `/analyse` and checks the result shape.
- **RAVDESS evaluation:** `evaluation/ravdess_results.md` was produced by running `evaluate_ravdess.py` on 140 clips (see Evaluation above).
- **Regional-language validation:** `evaluation/validation_results.md` was produced by running `validate_urgency.py` on 108 public clips (see Validation above). It covers small acted Hindi/Urdu, weak-tagged Hindi narration, neutral Marathi read speech and mixed-tone Indian English. It is **not** real call data, and it found weak acted Hindi/Urdu accuracy, false alarms on neutral Marathi, and a confidence flag that did not warn on the acted Hindi/Urdu errors.
- **Real browser session:** please verify login, consent, live recording, save, reviewing, export buttons, password change, the Users page (create, deactivate/reactivate, reset password), the audit page and logout manually in Chrome/Edge on your machine.
- The FunASR call (`AutoModel.generate` with a NumPy array, `labels`/`scores` keys) follows the documented emotion2vec+ usage; if the array input fails, the code falls back to a temporary WAV automatically.
- The exact English label strings from FunASR were not observed; the mapper is covered by unit tests for the expected formats.
- Accuracy figures exist for RAVDESS (acted studio English) and the small public validation set above. Accuracy on **real Hindi, Marathi, Indian-accent or phone-quality cybercrime calls has not been measured**, and some neutral Marathi read clips were falsely flagged.
- Login rate limiting is in memory only and resets on server restart; it is not shared across multiple workers/processes.
- Case exports contain metadata, model output and human review history only — never audio.
