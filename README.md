# SERA·CI — Speech Emotion Recognition for Cybercrime Investigation (prototype)

Real-time and recorded call analysis that gives officers an **indicative** urgency signal.
Emotion predictions are **not evidence** of intent, honesty or guilt. A human always decides.

> **Status: Steps 1–6 complete.**
> Done: fixes, emotion2vec+ model, live analysis, uploaded-call timeline, urgency scoring,
> unit tests, evaluation script, **officer login (PBKDF2-hashed passwords), SQLite metadata
> history (replacing `localStorage`), human confirm/override reviews with required notes,
> consent recording and an audit log (who / what / when)**, login rate limiting, case export
> (CSV + per-case Markdown report), a small validation on public Hindi/Marathi/Indian-English
> speech clips (see Validation below; not real call data), **web-based password change
> plus a supervisor/admin user-management screen (create, deactivate/reactivate, reset
> password), all audited**, **deployment readiness: HTTPS/reverse-proxy setup, filtered
> audit log, and SQLite backup/restore tooling**, and a **live-analysis performance evaluation
> and memory fix** (`backend/app.py` now sets Flask-SocketIO `async_handlers=False`; a 5-minute
> re-test on the production server eliminated the pre-fix ~55 MB/window private-memory growth,
> though 3 concurrent sessions still saturate the single model lock — see Live analysis
> performance below), and an **optional, experimental transcription + Hindi/Marathi
> keyword-cue layer** (`backend/transcription.py`, Whisper via Transformers, shown separately
> from acoustic urgency; kept toggleable but **unvalidated** on real distress language - see
> the root-cause summary in Step 6 below; the 92-clip 0/92 result is not treated as proof
> that keyword cues are ineffective).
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

## What changed in Step 5 (deployment readiness, audit filters, backups)

| Item | Where / behaviour |
|---|---|
| HTTPS / reverse proxy | Documented nginx + TLS deployment below. `SERA_COOKIE_SECURE=1` sets the session cookie's `Secure` flag; `SERA_TRUST_PROXY=1` enables `ProxyFix` for one trusted proxy so `X-Forwarded-For/Proto/Host` give the real client IP (for login rate limiting) and HTTPS scheme. Keep the backend bound to `127.0.0.1` behind nginx |
| Audit log filters | `GET /api/audit` accepts `user` (acting username), `action`, `from` / `to` (`YYYY-MM-DD`, inclusive whole UTC days) and `limit` (`1`–`1000`, default `200`). It returns `events`, `total`, `limit`, `filters` and `options` (`users`, `actions`) for the filter dropdowns. The Audit log page has User, Action type, From (UTC) and To (UTC) controls, Apply/Clear buttons, and shows how many matching events are displayed out of the total. Indexes on `audit_log.user_id` and `audit_log.action` support the filters |
| Backup / restore | `backend/backup.py` provides `backup` (SQLite online backup API — WAL-safe while the server runs; validates the copy; refuses to overwrite an existing file) and `restore <file> --yes` (validates the backup, saves the current database to a pre-restore safety copy first, swaps files atomically and cleans stale `-wal`/`-shm`/`-journal` files). Stop the service before restoring; details below |
| Deployment guide | New section below with fresh-server steps, environment variables, systemd unit, nginx TLS/WebSocket config, certificate options, proxy/session safety and verification steps |

## What changed in Step 6 (optional transcription + keyword cue)

| Item | Where / behaviour |
|---|---|
| Separate supplementary signal (experimental, unvalidated) | `backend/transcription.py` lazy-loads `openai/whisper-small` through Hugging Face Transformers (CPU, multilingual Hindi/Marathi/Indian-English) and matches Hindi/Marathi/Hinglish distress phrases in the transcript. **It never changes the acoustic urgency score or thresholds.** Results expose a top-level `keywordCue` object alongside the acoustic fields; live `window_result` carries `keywordCue` as pending and a separate `keyword_result` Socket.IO event delivers the finished cue. The cue is kept as an optional trial feature and is **not validated** on real distress language |
| Keyword lexicon | `KEYWORD_GROUPS` covers pleading/help, fear/panic, threats/violence, danger/emergency, police/legal and cyber-fraud cues in Devanagari plus common romanised variants. Matching is pure-string, Unicode-normalised, word-boundary-safe and unit-testable without a model |
| Toggle / optional dependency | `SERA_TRANSCRIPTION=0` disables the layer completely (no model load/download, cue shows "Not assessed (disabled)"). Dependencies are optional: `pip install -r requirements-transcription.txt`; otherwise the acoustic pipeline still works and the cue degrades gracefully to "Not assessed". `SERA_ASR_MODEL`, `SERA_ASR_LANGUAGE` and `SERA_ASR_LIVE_QUEUE` are configurable |
| Upload and live behaviour | `/analyse` transcribes the clip once and returns `keywordCue` with the result. Live windows hand ASR to **one bounded background worker** (`LiveTranscriptionQueue`, default 2 pending windows, oldest dropped) so the ~0.7 s acoustic path is not blocked; first use loads/downloads the ASR model and is slow (~1 GB download, or ~5-10 s per few-second clip on this CPU after caching) |
| UI and reporting | Both the results card and live panel show **"Keyword-based concern: Yes/No"** separately from emotion-based urgency, with matched terms, the ASR transcript, and an explicit ASR-accuracy caveat. Saved cases store the plain-language keyword indicator line (not the full transcript); exported reports include it. `/health` exposes transcription status and `/config` exposes `transcriptionEnabled` |
| Evaluation | `evaluation/evaluate_keyword_cues.py` transcribes the same 92 labelled validation clips and reports acoustic-only vs keyword-only vs combined OR/AND sensitivity/specificity in [`evaluation/keyword_cue_results.md`](evaluation/keyword_cue_results.md) (raw: `evaluation/keyword_cue_results.json`; transcripts cached locally in gitignored `evaluation/data/keyword_eval_raw.json`) |
| Honest result (unvalidated, not disproven) | **0/92 labelled clips produced a keyword cue** (0/34 elevated, 0/58 low), so combining it (OR/AND) left acoustic-only sensitivity/specificity unchanged at **41.2% / 84.5%**. Root-cause review found (a) Whisper auto-language misdetection on Hindi audio, (b) substantial ASR word/spacing/truncation errors plus one 741.5 s outlier, and (c) a deeper mismatch: the labels are emotion/prosody tags, not distress-vocabulary labels. Even on perfect reference transcripts for the 55 Vaani/FLEURS clips, keyword matching yielded only **1/16 elevated hits** and **4/39 low false positives**. **The cue remains experimental and unvalidated, not proven ineffective** - see the root-cause summary below |

**ASR limitations (read before use):** automatic speech recognition can mis-transcribe Hindi, Marathi, Urdu, code-mixed speech, names, dialects and noisy phone audio, and with the default `SERA_ASR_LANGUAGE` auto setting it can also detect the wrong language/script (measured: 11/32 Vaani Hindi clips came out in Urdu script, and 2/24 FLEURS Marathi clips were detected as Hindi). The keyword list cannot understand context, negation, sarcasm or paraphrased distress, and can match a word used in a different sense. A "No" keyword cue does **not** mean the call is safe. Hindi/Marathi emotional speech validation here is still small, acted/read and not real calls, and no Marathi emotion-labelled distress clips exist in the validation set. Keep human review and treat this cue strictly as supplementary and **unvalidated**.

### Keyword-cue root-cause summary (experiment paused, cue unvalidated)

The 0/92 result on the 92-clip public validation set is **not** a clean test of keyword-cue viability and should not be read as "keyword cues do not work." The experiment is paused here and the module stays in the app as an optional, toggleable supplementary signal, clearly marked **unvalidated**; no further tuning was done on this dataset.

1. **Whisper language-misdetection bug (correctness issue, separate from keyword-cue viability).** `SERA_ASR_LANGUAGE` is empty by default, so Whisper-small auto-detects language per clip. Measured on the 92 clips: **11/32 Vaani Hindi clips were detected as Urdu** and came out fully in Urdu script (6 more had stray Arabic-script characters mixed into Devanagari); **2/24 FLEURS Marathi clips were detected as Hindi**; all 34 Rasa clips whose manifest language is Urdu were detected as Hindi (Whisper does not reliably separate Hindi and Urdu). The current Devanagari/romanised lexicon cannot match Urdu-script output. A small language-hint / per-clip language-selection fix is worth doing **for correctness and script consistency**, independently of the keyword-cue question: forcing `hi` on sample Vaani clips restored Devanagari but left many word errors, forcing `mr` on the two misdetected FLEURS clips did not fix their garbled transcripts, and forcing `ur` on Rasa switches to Urdu script (which would require transliteration or an Urdu lexicon). No such fix has been applied to the recorded 0/92 evaluation.
2. **Even perfect transcripts barely help on this validation set.** On the 55 Vaani/FLEURS clips with official public reference text, running the keyword matcher on the **reference transcript** (bypassing ASR entirely) produced only **1/16 elevated hits** and **4/39 low false positives**. The one elevated hit is `बदनाम` in a sentence meaning "I am being defamed" (not a threat); the low false positives are `डर`/`भय` in ordinary narrative/rhetorical sentences and `मदत` ("help") in neutral "can I help you?" Marathi sentences. Many "elevated" clips are acted/audiobook sad or angry prosody over ordinary text with no distress vocabulary. **Emotion label is not the same as distress language.**
3. **ASR reliability and the 741 s outlier.** One clip (`fleurs_mr_00298.wav`) took **741.5 s** on this CPU; the other 91 clips ranged 3.8-19.9 s (median 6.4 s/clip). The run produced no error, but that latency is a known ASR performance issue and is unacceptable for a live/optional layer. Across clips ASR also merged words (`मत मारो` -> `मत्मारो`), substituted letters (`डर` -> `दर`, `बेचैन` -> `भे चैं`, `मदत` -> `मडत`), truncated a 15.3 s Vaani clip to five words, and mixed scripts. Exact-string matching is therefore brittle to decoding changes (an earlier decoding pass matched two terms that disappeared after enabling `repetition_penalty=1.2`).

**Conclusion:** the current keyword cue is **unvalidated** on real distress language, not disproven. A meaningful evaluation needs a dataset labelled for **actual distress language present** (pleas, threats, fear/panic wording in real or realistic calls, with negation and context), not emotional-prosody tags with little or no lexical distress content. Until then keep the layer optional/toggleable (`SERA_TRANSCRIPTION=0` disables it), show it separately from acoustic urgency, and do not cite the 0/92 figure as evidence that keyword cues cannot work.

## Files

```
backend/app.py             Flask + Socket.IO server, auth/CSRF, API routes, live events
backend/config.py          ALL weights, thresholds, limits, DB/session settings
backend/database.py        SQLite schema + users, consents, cases, reviews, audit, dashboard, account helpers
backend/manage.py          CLI to create users / reset passwords / list accounts (web UI covers the same actions)
backend/emotion_model.py   FunASR wrapper + label mapping ("生气/angry" -> angry)
backend/audio_utils.py     ffmpeg decode, windowing, silence gate, measured features
backend/urgency.py         0-100 causal sustained urgency + plain explanation
backend/transcription.py   OPTIONAL, experimental/unvalidated ASR (Whisper via Transformers) + keyword cue, separate from urgency
backend/pipeline.py        windows -> model -> urgency -> result JSON (+ separate keywordCue)
backend/rate_limit.py      in-memory per-username and per-IP login rate limiter
backend/exporting.py       CSV / Markdown export formatting + formula-injection protection
backend/backup.py          SQLite online backup / verified restore script (WAL-safe backup)
frontend/index.html        the red/black UI + login gate, dashboard, history, review modal, audit page, users page
frontend/static/live.js, pcm-worklet.js   single-stream live capture + analysis
frontend/static/vendor/    Chart.js, WaveSurfer, Socket.IO, fonts, Font Awesome
tests/test_core.py         unit tests (no model/ffmpeg needed; API tests run when Flask is present)
tests/smoke_test.py        end-to-end check against the running server (login + /analyse)
evaluation/evaluate_ravdess.py   per-emotion evaluation on RAVDESS
evaluation/ravdess_results.md    saved evaluation report
evaluation/download_validation_data.py   downloader for the public validation clips
evaluation/validate_urgency.py   regional-language validation run + threshold sensitivity report
evaluation/validation_results.md  saved validation report (read its limitations)
evaluation/evaluate_keyword_cues.py   keyword-cue evaluation on the same 92 labelled validation clips
evaluation/keyword_cue_results.md   saved keyword-cue results (honest comparison vs acoustic-only; read limitations)
evaluation/keyword_cue_results.json per-clip acoustic + ASR keyword results
evaluation/live_performance.py   live Socket.IO latency/memory benchmark (evaluation only)
evaluation/perf_server.py        evaluation-only launcher with optional diagnostic flag
evaluation/live_performance_results.md   saved live performance report (read its limitations)
evaluation/live_performance_results.json consolidated raw live benchmark data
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
   The optional transcription + keyword-cue layer needs `pip install -r requirements-transcription.txt`
   (Transformers; first use downloads `openai/whisper-small` from Hugging Face unless already cached, ~1 GB).
   Set `SERA_TRANSCRIPTION=0` to run the acoustic pipeline only.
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

Environment variables are read from the process environment. The app does **not** load `.env` automatically; copy `.env.example` as a reference, source it in your shell, or pass it via your service manager (the deployment guide uses systemd `EnvironmentFile=`).

| Variable | Default | Purpose |
|---|---|---|
| `SERA_MODEL` | `iic/emotion2vec_plus_base` | FunASR model id |
| `SERA_MODEL_HUB` | `ms` | Model hub: `ms` (ModelScope) or `hf` (Hugging Face) |
| `SERA_PRELOAD_MODEL` | `1` | Preload the model at startup (`0` loads on first request) |
| `SERA_TRANSCRIPTION` | `1` | Enable the optional ASR + keyword-cue layer (`0` disables it entirely: no Whisper load/download, keyword cue shown as "Not assessed") |
| `SERA_ASR_MODEL` | `openai/whisper-small` | Hugging Face Whisper model id used by `backend/transcription.py` (lazy-loaded on first use) |
| `SERA_ASR_LANGUAGE` | empty (auto-detect) | Optional forced Whisper language code, e.g. `hi` or `mr` |
| `SERA_ASR_LIVE_QUEUE` | `2` | Recent live windows kept for the background ASR worker; older pending windows are dropped if ASR falls behind |
| `SERA_HOST` | `127.0.0.1` | Bind address; keep loopback behind a reverse proxy |
| `SERA_PORT` | `5000` | Bind port |
| `SERA_FFMPEG` | `ffmpeg` | ffmpeg binary name or path |
| `SERA_DATA_DIR` | `<project>/data` | Where `secret.key` and default `backups/` live |
| `SERA_DB` | `data/sera.sqlite3` | SQLite database path (defaults under `SERA_DATA_DIR`) |
| `SERA_SECRET_KEY` | generated into `data/secret.key` | Explicit Flask session signing key; changing it logs everyone out |
| `SERA_SESSION_HOURS` | `8` | Login session lifetime |
| `SERA_COOKIE_SECURE` | `0` | Set to `1` when serving over HTTPS so the session cookie has the `Secure` flag |
| `SERA_TRUST_PROXY` | `0` | Set to `1` only behind one trusted reverse proxy so forwarded client IP/proto/host headers are honoured |
| `SERA_LOGIN_MAX_FAILURES` | `5` | Failed logins allowed per username inside the window before lockout (`0` disables) |
| `SERA_LOGIN_MAX_IP_FAILURES` | `20` | Failed logins allowed per client IP inside the window across all usernames (`0` disables) |
| `SERA_LOGIN_WINDOW_SECONDS` | `300` | Sliding window for counting failures |
| `SERA_LOGIN_LOCKOUT_SECONDS` | `300` | Lockout duration once a limit is reached |
| `SERA_USER`, `SERA_PASSWORD` | — | Credentials used by `tests/smoke_test.py` |

## Deployment (beyond localhost)

SERA·CI runs as **one Python process** (Flask-SocketIO in threading mode) with the emotion model loaded in memory. Live Socket.IO session state and login rate-limit counters are also in memory. Run one instance/worker: multiple workers would each load another copy of the model and would not share rate-limit counters or live connections.

Recommended topology:

```
browser -- HTTPS / WSS --> nginx (TLS on 443) -- HTTP --> 127.0.0.1:5000 SERA·CI
```

Do **not** expose port `5000` directly. Browsers only allow microphone access in a secure context, so live recording needs HTTPS on any hostname other than `localhost`/`127.0.0.1`.

### 1. Fresh Ubuntu/Debian server (example)

These steps assume the domain `sera.example.org` points at the server and that you run commands from a copy of this repository placed at `/opt/sera-ci` (for example with `git clone` or `rsync`). Replace paths/domains as needed.

1. Install system packages (Python 3.10/3.11 is recommended; a version with PyTorch wheels for your platform is required):

   ```bash
   sudo apt update
   sudo apt install -y python3 python3-venv python3-pip ffmpeg nginx certbot
   ```

2. Create a service account and writable data directory, then copy the project into `/opt/sera-ci`:

   ```bash
   sudo useradd --system --home-dir /opt/sera-ci --shell /usr/sbin/nologin sera-ci || true
   sudo mkdir -p /opt/sera-ci /var/lib/sera-ci
   sudo chown -R sera-ci:sera-ci /opt/sera-ci /var/lib/sera-ci
   ```

3. Create the virtual environment and install dependencies as the service user:

   ```bash
   sudo -u sera-ci bash -lc 'cd /opt/sera-ci && python3 -m venv .venv && \
     .venv/bin/python -m pip install --upgrade pip && \
     .venv/bin/pip install -r requirements.txt'
   ```

4. Create `/etc/sera-ci.env` (generate the key with `openssl rand -hex 32`):

   ```ini
   SERA_HOST=127.0.0.1
   SERA_PORT=5000
   SERA_DATA_DIR=/var/lib/sera-ci
   SERA_DB=/var/lib/sera-ci/sera.sqlite3
   SERA_SECRET_KEY=replace-with-a-long-random-secret
   SERA_COOKIE_SECURE=1
   SERA_TRUST_PROXY=1
   SERA_SESSION_HOURS=8
   SERA_LOGIN_MAX_FAILURES=5
   SERA_LOGIN_MAX_IP_FAILURES=20
   SERA_LOGIN_WINDOW_SECONDS=300
   SERA_LOGIN_LOCKOUT_SECONDS=300
   SERA_PRELOAD_MODEL=1
   SERA_MODEL=iic/emotion2vec_plus_base
   SERA_MODEL_HUB=ms
   SERA_FFMPEG=ffmpeg
   PYTHONDONTWRITEBYTECODE=1
   HOME=/var/lib/sera-ci
   ```

   Lock down the file: `sudo chown root:sera-ci /etc/sera-ci.env && sudo chmod 640 /etc/sera-ci.env`.

   - `SERA_COOKIE_SECURE=1` and `SERA_TRUST_PROXY=1` are for the HTTPS nginx setup below. Leave `SERA_COOKIE_SECURE=0` for plain local HTTP tests (`http://127.0.0.1:5000`), otherwise the browser will not send the cookie over HTTP.
   - `SERA_TRUST_PROXY=1` trusts exactly one proxy hop (`X-Forwarded-For/Proto/Host`). Never set it if clients can reach port 5000 directly. Behind nginx it lets login rate limiting use each caller's real IP instead of seeing every request as `127.0.0.1`.
   - `SERA_SECRET_KEY` (or keeping the generated `secret.key` in `SERA_DATA_DIR`) signs session cookies; changing it forces everyone to sign in again. Never commit it.
   - `HOME=/var/lib/sera-ci` puts the ModelScope model cache under the writable data directory. The first start downloads the model (hundreds of MB); `/health` reports `modelLoaded` once ready. If you do not set `SERA_SECRET_KEY`, the app writes `/var/lib/sera-ci/secret.key` with restrictive permissions.

5. Create the first admin account (the command prompts for a password):

   ```bash
   sudo -u sera-ci bash -c 'set -a; . /etc/sera-ci.env; set +a; cd /opt/sera-ci && \
     .venv/bin/python backend/manage.py create-user admin --name "Administrator" --role admin'
   ```

   Further accounts can be created from the web **Users** page after signing in.

6. Install the systemd service at `/etc/systemd/system/sera-ci.service`:

   ```ini
   [Unit]
   Description=SERA CI speech emotion recognition server
   After=network.target

   [Service]
   Type=simple
   User=sera-ci
   Group=sera-ci
   WorkingDirectory=/opt/sera-ci
   EnvironmentFile=/etc/sera-ci.env
   ExecStart=/opt/sera-ci/.venv/bin/python backend/app.py
   Restart=on-failure
   RestartSec=5
   TimeoutStopSec=30
   NoNewPrivileges=true
   PrivateTmp=true
   ProtectSystem=strict
   ProtectHome=true
   ReadWritePaths=/var/lib/sera-ci
   UMask=0077

   [Install]
   WantedBy=multi-user.target
   ```

   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable --now sera-ci
   sudo systemctl status sera-ci --no-pager
   curl http://127.0.0.1:5000/health   # modelLoaded becomes true after first model load
   ```

   Follow logs with `sudo journalctl -u sera-ci -f`. If the model download fails, check the service user's network access and the cache under `/var/lib/sera-ci/.cache`.

### 2. nginx, HTTPS and certificates

1. Allow only web traffic through the firewall (keep `5000` private):

   ```bash
   sudo ufw allow 'Nginx Full'
   ```

2. Put a temporary HTTP-only nginx site in place to obtain a certificate with certbot's webroot method. Create `/etc/nginx/sites-available/sera-ci`:

   ```nginx
   server {
       listen 80;
       listen [::]:80;
       server_name sera.example.org;

       root /var/www/html;
       location /.well-known/acme-challenge/ {
           try_files $uri =404;
       }
       location / {
           return 301 https://$host$request_uri;
       }
   }
   ```

   Enable it and get the certificate:

   ```bash
   sudo mkdir -p /var/www/html
   sudo ln -sf /etc/nginx/sites-available/sera-ci /etc/nginx/sites-enabled/sera-ci
   sudo rm -f /etc/nginx/sites-enabled/default
   sudo nginx -t && sudo systemctl reload nginx
   sudo certbot certonly --webroot -w /var/www/html -d sera.example.org
   ```

   For an internal/lab hostname without public DNS, use an internal CA certificate or a self-signed certificate instead (the browser must trust it or you must accept the warning once):

   ```bash
   sudo mkdir -p /etc/ssl/sera
   sudo openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
     -keyout /etc/ssl/sera/key.pem -out /etc/ssl/sera/cert.pem \
     -subj "/CN=sera.internal"
   ```

3. Replace `/etc/nginx/sites-available/sera-ci` with the TLS + WebSocket config (for a public cert; adjust the certificate paths if using the self-signed example):

   ```nginx
   map $http_upgrade $connection_upgrade {
       default upgrade;
       ''      close;
   }

   server {
       listen 80;
       listen [::]:80;
       server_name sera.example.org;

       location /.well-known/acme-challenge/ {
           root /var/www/html;
       }
       location / {
           return 301 https://$host$request_uri;
       }
   }

   server {
       listen 443 ssl;
       listen [::]:443 ssl;
       # On nginx >= 1.25 use `listen 443 ssl;` plus `http2 on;` instead.
       server_name sera.example.org;

       ssl_certificate     /etc/letsencrypt/live/sera.example.org/fullchain.pem;
       ssl_certificate_key /etc/letsencrypt/live/sera.example.org/privkey.pem;
       ssl_protocols TLSv1.2 TLSv1.3;
       ssl_prefer_server_ciphers off;

       client_max_body_size 30m;   # >= app MAX_UPLOAD_MB (25 MB) plus multipart overhead
       proxy_read_timeout 300s;
       proxy_send_timeout 300s;

       location / {
           proxy_pass http://127.0.0.1:5000;
           proxy_http_version 1.1;
           proxy_set_header Host $host;
           proxy_set_header X-Real-IP $remote_addr;
           proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
           proxy_set_header X-Forwarded-Proto $scheme;
           proxy_set_header X-Forwarded-Host $host;
           proxy_set_header Upgrade $http_upgrade;
           proxy_set_header Connection $connection_upgrade;
           proxy_buffering off;
       }
   }
   ```

   ```bash
   sudo nginx -t && sudo systemctl reload nginx
   ```

   The `Upgrade`/`Connection` headers and `/socket.io` traffic keep the live-analysis WebSocket working over `wss://`. Certbot's systemd timer renews the certificate automatically; the webroot location remains available for renewals.

4. Verify from another machine:

   ```bash
   curl -I http://sera.example.org/          # 301 redirect to https://
   curl -sS https://sera.example.org/health  # {"ok": true, "modelLoaded": true, ...}
   curl -sS -i -X POST https://sera.example.org/api/login \
     -H 'Content-Type: application/json' \
     -d '{"username":"admin","password":"your-password"}' | grep -i set-cookie
   # expect: HttpOnly; SameSite=Lax; Secure
   ```

   Then sign in through the browser, confirm the cookie shows `Secure`, `HttpOnly` and `SameSite=Lax`, test live recording over HTTPS (microphone permission), save/review a case, and confirm Socket.IO/WSS connects. Session cookies are HttpOnly, SameSite=Lax and, with `SERA_COOKIE_SECURE=1`, Secure; CSRF tokens are still required on every mutating request.

Deployment notes:
- `X-Forwarded-Proto` is trusted only because `SERA_TRUST_PROXY=1`; keep `SERA_HOST=127.0.0.1` and firewall port `5000` so clients cannot bypass nginx and spoof forwarded headers.
- `SERA_COOKIE_SECURE=1` requires HTTPS. If you test the backend directly on `http://127.0.0.1:5000`, temporarily set it to `0` or logins will not stick.
- This guide runs the included single-process Werkzeug/Flask-SocketIO server behind nginx. That is suitable for a small controlled pilot, not a hardened multi-worker public deployment. Keep one instance because model memory, live session state and rate-limit counters are per process.
- Before a long live pilot, read **Live analysis performance** below. `backend/app.py` sets Flask-SocketIO `async_handlers=False` to avoid the per-event-thread private-memory growth seen with Flask-SocketIO's default (roughly 55 MB per window before the fix; a 5-minute re-test on `backend/app.py` held private memory at 1.75–1.84 GB with 726 ms median latency). 3 concurrent sessions still queue behind the single model lock; longer soak testing on the target host is recommended.
- Login rate-limit state is in memory and resets when the service restarts; add edge rate limiting at nginx/proxy if you need it to survive restarts.

### 3. Backups and restore

SQLite runs in WAL mode, so do not simply copy `sera.sqlite3` while the server is running. Use `backend/backup.py`; it uses SQLite's online backup API, captures committed WAL data consistently, integrity-checks the result and refuses to overwrite an existing backup path.

```bash
# While the server is running (WAL-safe)
python backend/backup.py backup

# Explicit paths (use the service account so files keep the right ownership)
python backend/backup.py backup --db /var/lib/sera-ci/sera.sqlite3 \
  --out /var/backups/sera/sera-$(date -u +%Y%m%d-%H%M%S).sqlite3
```

With no `--out`, backups go to `$SERA_DATA_DIR/backups/sera-<UTC timestamp>.sqlite3` (or `data/backups/` locally). Backups contain case metadata, review notes, audit history and password hashes (not audio) — treat them as sensitive and keep them access-restricted/encrypted and offsite as appropriate.

To restore (stop the service first):

```bash
sudo systemctl stop sera-ci
sudo -u sera-ci bash -c 'set -a; . /etc/sera-ci.env; set +a; cd /opt/sera-ci && \
  .venv/bin/python backend/backup.py restore /var/backups/sera/sera-YYYYMMDD-HHMMSS.sqlite3 --yes'
sudo systemctl start sera-ci
curl http://127.0.0.1:5000/health
```

`restore` validates SQLite integrity and the SERA·CI tables, refuses to overwrite the database without `--yes`, saves the current database to `backups/pre-restore-<UTC timestamp>.sqlite3` next to the target first, then replaces the database and removes stale `-wal`/`-shm`/`-journal` files. The session signing key (`SERA_SECRET_KEY` or `data/secret.key`) is not inside the SQLite backup; losing it only invalidates existing sessions, not case data.

Example cron entry (runs as `sera-ci`, creates a timestamped backup daily at 02:15 UTC; adjust path/retention/offsite copy):

```cron
15 2 * * * cd /opt/sera-ci && set -a && . /etc/sera-ci.env && set +a && .venv/bin/python backend/backup.py backup --out /var/backups/sera/sera-$(date -u +\%Y\%m\%d-\%H\%M\%S).sqlite3
```

## API overview

Public: `GET /`, `/static/*`, `/health`, `/config`.
Auth: `POST /api/login`, `POST /api/logout`, `GET /api/me`, `POST /api/consent`, `POST /api/me/password`.
`POST /api/login` returns `429` with a `Retry-After` header and `{"retryAfter": seconds}` after too many failed attempts for that username or client IP.
`POST /api/me/password` takes `{"currentPassword", "newPassword"}` and requires login + `X-CSRF-Token`; a wrong current password returns `400` so the existing session stays usable.
Requires login (and `X-CSRF-Token` on POST): `POST /analyse`, `POST /api/cases`, `GET /api/cases`, `GET /api/cases/export.csv`, `GET /api/cases/<caseId>`, `GET /api/cases/<caseId>/report.md`, `POST /api/cases/<caseId>/review`, `GET /api/dashboard`.
Supervisor/admin only: `GET /api/audit`, `GET /api/users`, `POST /api/users` (`{username, displayName, role, password}` -> 201), `POST /api/users/<username>/status` (`{active: true|false}`), `POST /api/users/<username>/password` (`{newPassword}`). The user-management POSTs require login + `X-CSRF-Token`; resetting your own password through the admin route is refused, and you cannot deactivate your own account. Supervisors cannot create admin accounts or deactivate/reset an admin account (`403`).
`GET /api/audit` filters: `user` (actor username, case-insensitive), `action`, `from` and `to` (`YYYY-MM-DD`, inclusive whole UTC days), and `limit` (`1`–`1000`, default `200`). It returns `{events, total, limit, filters, options}` where `options.users` / `options.actions` populate the UI filter controls; invalid or reversed dates return `400`. Events are newest first.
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

The optional transcription + keyword-cue layer is evaluated separately on the same 92 labelled clips by `python evaluation/evaluate_keyword_cues.py`; results and limitations are in [`evaluation/keyword_cue_results.md`](evaluation/keyword_cue_results.md). On this small set it found **0/92 keyword positives** (keyword-only sensitivity 0%, specificity 100%), so combining it (OR/AND) left acoustic-only sensitivity/specificity unchanged at **41.2% / 84.5%**. That 0/92 is **not** evidence that keyword cues cannot work: the labels are emotion/prosody tags rather than lexical distress labels, Whisper auto-detection put 11/32 Vaani Hindi clips into Urdu script, and perfect reference transcripts for the 55 Vaani/FLEURS clips would still give only 1/16 elevated hits and 4/39 low false positives. The layer remains experimental and **unvalidated**; see the root-cause summary in Step 6 and the report's limitations.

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

## Live analysis performance

Full results, method, limitations and options: [`evaluation/live_performance_results.md`](evaluation/live_performance_results.md); consolidated raw data: `evaluation/live_performance_results.json`.

The benchmark (`evaluation/live_performance.py`) logs in through the normal endpoint, opens real Socket.IO **WebSocket** clients and sends 4 s / 16 kHz mono WAV windows every 2 s, matching `frontend/static/live.js`. It measures client end-to-end latency (`audio_window` sent → matching `window_result` received), server-reported latency, trend, 30 s buckets and the server process's RSS/private memory/CPU. It was run on an **isolated server** (port `5055`, temporary DB) on one CPU-only Windows 11 laptop (Intel Core Ultra 5 225H, 14 logical cores, 16 GB RAM, machine under memory pressure), using four overlapping windows looped from one public neutral Hindi clip (`vaani_147_neutral.wav`). **It is not a real browser-microphone or real-call test.** Install the evaluation-only client dependency with `python -m pip install websocket-client` (not needed by the app).

| Run (server variant) | Clients | Client latency min / median / p95 / max (ms) | Private memory change | Outcome |
|---|---:|---|---|---|
| Baseline (pre-fix default) | 1 | 615.9 / **690.7** / 741.7 / 751.6 | 2.55 → 4.21 GB (+1.66 GB in 59 s) | 30/30 windows, no errors; memory grew |
| Sustained (pre-fix default) | 1 | 407.7 / **717.8** / 796.2 / 815.1 | 1.78 → 4.49 GB (+2.71 GB in 97 s) | **Stopped early** at 49/150 windows by 4.5 GB safety guard |
| Concurrent 2 (pre-fix default) | 2 | 562.7 / **861.9** / 1533.5 / 1553.6 | 1.77 → 3.99 GB (+2.22 GB in 40 s) | 40/40 windows, no errors; usable but tail ~1.5 s |
| Concurrent 3 (pre-fix default) | 3 | 703.4 / **1830.6** / 2986.3 / 3168.0 | 1.76 → 4.34 GB (+2.58 GB in 30 s) | 45/45 windows; queues, ~1.7–3.2 s |
| Sustained diagnostic (pre-fix, `async_handlers=False`) | 1 | 537.0 / **687.8** / 753.9 / 1068.1 | 1.75 → 1.92 GB (+0.16 GB over 5 min) | 150/150 windows over 300 s; no trend (-0.24 ms/min) |
| Concurrent 3 diagnostic (pre-fix, `async_handlers=False`) | 3 | 628.9 / **2413.7** / 4027.6 / 4477.3 | 1.87 → 2.12 GB (+0.26 GB in 60 s) | 90/90 windows; slower per-client medians 1.84–3.11 s |
| **Sustained post-fix (`backend/app.py`, `async_handlers=False`)** | **1** | **277.7 / 726.2 / 789.5 / 919.5** | **1.75 → 1.84 GB (+0.08 GB over 5 min; peak 1.93 GB)** | **150/150 windows over 299 s, no errors** |

What this means:

- **Single live session latency is about 0.7 s** end-to-end and stayed below the 2 s hop. The post-fix run against `backend/app.py` had median 726.2 ms, p95 789.5 ms, max 919.5 ms. Its first 90 s were faster (~434–456 ms per 30 s bucket); after that, 30 s bucket medians held at ~711–761 ms through 300 s (last six: 732, 761, 759, 738, 730, 732 ms). The earlier 5-minute diagnostic median was 687.8 ms. Each window costs about 3 CPU-seconds; sustained runs averaged ~1.5–1.6 cores.
- **The pre-fix memory growth is fixed in `backend/app.py`.** Flask-SocketIO's old default `async_handlers=True` started a new handler thread for every Socket.IO event, so every `audio_window` created a thread. Pre-fix private committed memory grew ~55 MB per window (~1.6 GB/min at the 2 s cadence; working-set RSS looked flat only because pages were paged out), and the default 5-minute run was stopped at 97 s by the script's 4.5 GB guard. A direct check showed main-thread calls stayed flat at ~1.82 GB private while fresh-thread calls added ~40–60 MB each. **`backend/app.py` now constructs `SocketIO(..., async_handlers=False)`** (with a regression test). The post-fix 5-minute run on the real `backend/app.py` completed 150/150 windows with private memory 1.75 → 1.84 GB (+82 MB, peak 1.93 GB) and no errors.
- **Concurrency is still limited by one model lock.** `EmotionModel.predict` serialises `AutoModel.generate` with `_infer_lock`, so throughput is about 1.4–1.5 windows/s. Two sessions fit with modest queueing; three sessions (1.5 windows/s demand) saturate it and results lag by 1–2 steps (median 1.8–2.4 s, max 3.2–4.5 s). No requests failed in any run; they queued. The `async_handlers=False` fix addresses memory growth, not this concurrency limit, and 3-client load was not re-run after the fix.
- **Remaining options (unapplied, need their own testing):** per-session backpressure/single-flight so stale windows are skipped when busy, a bounded shared inference queue with fair scheduling, or lower inference cost/GPU. Multiple processes would each load another ~1.8 GB model copy and need shared session/rate-limit state. See the detailed report for trade-offs.

**Not tested:** real Chrome/Edge microphone capture, real network/TLS/nginx, varied speakers/emotions/noise/silence, polling transport, runs longer than 5 minutes (including post-fix soak beyond 5 min), other CPUs/OS/GPUs, or post-fix 2–3-client load. The fix was verified on this Windows laptop with one client for 5 minutes.

## Tuning urgency

Open `backend/config.py`: `URGENCY_WEIGHTS`, `SUSTAIN_WINDOWS`, `HIGH_THRESHOLD`, `MEDIUM_THRESHOLD`.
These are reasoned starting values, checked for sensitivity on the small public validation set above, **not** tuned on real call data. The validation did not justify changing any threshold.

## What has and has not been run (be aware)

- **Unit tests:** `tests/test_core.py` includes urgency, audio, database (users, consents, cases, reviews, audit filtering/counts/options, dashboard, password change/reset, deactivate/reactivate), validation metric helpers, login rate limiter, export formatting, backup/restore round-trip and CLI validation, transcription keyword matching/normalisation/toggle/graceful-unavailable/live-queue/pipeline-separation, and Flask API tests (auth, CSRF, secure session-cookie flags, trusted-proxy headers, 403 role checks and supervisor/admin boundary, rate-limit 429, password change, user management, audit filters + 400 validation, save/review/audit, exports, Socket.IO `async_handlers=False` regression guard). Run with `python -m unittest discover -s tests -p "test_core.py" -v`. API tests need Flask installed.
- **End-to-end smoke test:** `tests/smoke_test.py` logs in, sends a synthetic 6 s tone to `/analyse` and checks the result shape.
- **RAVDESS evaluation:** `evaluation/ravdess_results.md` was produced by running `evaluate_ravdess.py` on 140 clips (see Evaluation above).
- **Regional-language validation:** `evaluation/validation_results.md` was produced by running `validate_urgency.py` on 108 public clips (see Validation above). It covers small acted Hindi/Urdu, weak-tagged Hindi narration, neutral Marathi read speech and mixed-tone Indian English. It is **not** real call data, and it found weak acted Hindi/Urdu accuracy, false alarms on neutral Marathi, and a confidence flag that did not warn on the acted Hindi/Urdu errors.
- **Transcription + keyword-cue evaluation (unvalidated, not disproven):** `evaluation/keyword_cue_results.md` and `.json` were produced by running `evaluate_keyword_cues.py` with `openai/whisper-small` on the same 92 labelled clips (all 92 transcribed, 0 errors; median 6.4 s/clip on CPU, with one `fleurs_mr_00298.wav` outlier at **741.5 s** while the other 91 clips were 3.8-19.9 s). It found **0 keyword positives** (no improvement over acoustic-only, 41.2% / 84.5%). Root-cause review showed this is not a clean test of keyword cues: Whisper auto-language detection put 11/32 Vaani Hindi clips into Urdu script and 2/24 FLEURS Marathi clips into Hindi; ASR also had word merges, spelling errors and one severe truncation; and on the 55 Vaani/FLEURS clips with official reference text, the matcher on **perfect transcripts** gave only 1/16 elevated hits and 4/39 low false positives because the validation "elevated" label is acted/audiobook emotion, not distress vocabulary. A meaningful keyword-cue evaluation needs a dataset labelled for actual distress language present. Live ASR runs in a bounded background queue and was not benchmarked for latency/memory alongside the acoustic pipeline; first use is slow (model load/download) and `SERA_TRANSCRIPTION=0` disables it.
- **Live performance evaluation and fix:** `evaluation/live_performance_results.md` and `.json` were produced by running `live_performance.py` against an isolated server on port `5055` with pre-encoded windows from one public Hindi clip over WebSocket on a CPU-only Windows laptop. The pre-fix runs found private committed memory growing ~55 MB/window with Flask-SocketIO's default `async_handlers=True` (the 5-minute default run was stopped at 97 s / 49 windows by the script's 4.5 GB guard) and 3-session saturation of the model lock. **Fix applied:** `backend/app.py` now creates `SocketIO(..., async_handlers=False)`; a regression test in `tests/test_core.py` checks it. A **post-fix 5-minute sustained run against the real `backend/app.py`** (isolated temp DB, port `5055`, 2026-12-28) completed **150/150 windows** with client latency median 726 ms / p95 790 ms / max 920 ms and private memory 1.75 → 1.84 GB (+82 MB, peak 1.93 GB), no errors or silence skips; the pre-fix growth did not reproduce. It did **not** test a real browser microphone/network, calls longer than 5 minutes, post-fix 3-client concurrency (pre-fix 3-client tests reached 30–60 s), HTTP polling, or non-Windows/GPU hardware. The 3-session single-lock saturation remains a known limitation.
- **Real browser session:** please verify login, consent, live recording, save, reviewing, export buttons, password change, the Users page (create, deactivate/reactivate, reset password), the audit page **including its user/action/date filters**, and logout manually in Chrome/Edge on your machine.
- **Deployment guide:** the nginx/TLS/systemd/Ubuntu steps and backup cron example are documented examples that have **not** been run against a live nginx + certbot server from this Windows workstation. Secure-cookie config, trusted-proxy headers, audit filters and backup/restore are covered by automated tests; verify the server-specific steps on the target machine before relying on them.
- The FunASR call (`AutoModel.generate` with a NumPy array, `labels`/`scores` keys) follows the documented emotion2vec+ usage; if the array input fails, the code falls back to a temporary WAV automatically.
- The exact English label strings from FunASR were not observed; the mapper is covered by unit tests for the expected formats.
- Accuracy figures exist for RAVDESS (acted studio English) and the small public validation set above. Accuracy on **real Hindi, Marathi, Indian-accent or phone-quality cybercrime calls has not been measured**, and some neutral Marathi read clips were falsely flagged.
- Login rate limiting is in memory only and resets on server restart; it is not shared across multiple workers/processes.
- Case exports contain metadata, model output and human review history only — never audio.
