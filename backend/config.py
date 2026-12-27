"""
SERA·CI configuration.

Every tunable weight, threshold and limit lives in THIS file so it can be
reviewed and changed in one place. Nothing secret belongs here: secrets are
read from environment variables (see .env.example).

IMPORTANT: the urgency weights and thresholds below are reasoned starting
points for a college prototype. They have NOT been tuned or validated against
real police-call data.
"""
import os

# ---------------------------------------------------------------- model ----
# Model name is configurable. Default: emotion2vec+ base through FunASR.
MODEL_ID = os.environ.get("SERA_MODEL", "iic/emotion2vec_plus_base")
# FunASR model hub: "ms" = ModelScope (matches the iic/... id), "hf" = Hugging Face
# (for "hf" use an id such as "emotion2vec/emotion2vec_plus_base").
MODEL_HUB = os.environ.get("SERA_MODEL_HUB", "ms")
# Load the model when the server starts (True) or on the first request (False).
PRELOAD_MODEL = os.environ.get("SERA_PRELOAD_MODEL", "1") == "1"

# ------------------------------------------- optional transcription (ASR) ----
# Supplementary keyword-cue layer in transcription.py. It is separate from the
# acoustic urgency score. The Whisper model is lazy-loaded via Transformers;
# if the optional stack/model is missing the emotion pipeline still works and
# the keyword cue is reported as "Not assessed". Set SERA_TRANSCRIPTION=0 to
# disable it explicitly (saves CPU/RAM and avoids downloading the ASR model).
TRANSCRIPTION_ENABLED = os.environ.get("SERA_TRANSCRIPTION", "1") == "1"
TRANSCRIPTION_MODEL = os.environ.get("SERA_ASR_MODEL", "openai/whisper-small")
# Leave empty for automatic language detection; "hi"/"mr" can force a language.
TRANSCRIPTION_LANGUAGE = os.environ.get("SERA_ASR_LANGUAGE", "").strip() or None
# Live windows are transcribed by one background worker so the acoustic result
# is not delayed; if ASR falls behind, only the newest windows are kept.
TRANSCRIPTION_LIVE_QUEUE = int(os.environ.get("SERA_ASR_LIVE_QUEUE", "2"))

# ---------------------------------------------------------------- audio ----
SAMPLE_RATE = 16000                 # model input: 16 kHz mono
FFMPEG_BIN = os.environ.get("SERA_FFMPEG", "ffmpeg")
FFMPEG_TIMEOUT_S = 120

WINDOW_S = 4.0                      # analysis window length
HOP_S = 2.0                         # a new window every 2 s (50 % overlap)
MIN_AUDIO_S = 1.0                   # shorter clips are rejected
MAX_AUDIO_S = 600                   # 10 minutes max per call

# Silence gating: a 25 ms frame is "voiced" when its level is above this.
SILENCE_DBFS = -45.0
FRAME_S = 0.025
MIN_VOICED_FRACTION = 0.10          # window skipped if < 10 % of frames are voiced

# --------------------------------------------------------------- limits ----
MAX_UPLOAD_MB = 25
ALLOWED_EXTENSIONS = {"wav", "mp3", "webm", "ogg", "m4a"}
ALLOWED_SOURCES = {"Uploaded", "Recorded"}

# -------------------------------------------------------------- urgency ----
# Per-window risk = 100 * sum(weight[emotion] * probability[emotion]).
# Fear and sadness are weighted so that a frightened or sad caller can reach
# High, not only an angry one.
URGENCY_WEIGHTS = {
    "fearful":   1.00,
    "angry":     0.90,
    "sad":       0.80,
    "surprised": 0.25,
    "disgusted": 0.10,
    "happy":     0.00,
    "neutral":   0.00,
    "other":     0.00,
    "unknown":   0.00,
}

# A window only counts when the MEDIAN risk over the last N windows is high,
# so a single noisy window cannot raise an alert.
SUSTAIN_WINDOWS = 3

HIGH_THRESHOLD = 55                 # sustained score >= 55  -> High
MEDIUM_THRESHOLD = 30               # sustained score >= 30  -> Medium

# Clips with fewer analysed windows than SUSTAIN_WINDOWS cannot show
# "sustained" behaviour, so their level is capped here.
SHORT_CLIP_MAX_LEVEL = "Medium"

# Model confidence below this => show "uncertain".
UNCERTAIN_CONFIDENCE = 0.40

# The model has NO "distress" class. "Distress" is shown as a clearly labelled
# COMBINED score: the summed probability of these emotions (0-100).
DISTRESS_COMPONENTS = ("fearful", "sad")

ACTIONS = {
    "High": "Flag for priority human review",
    "Medium": "Routine follow-up",
    "Low": "No immediate action required",
}

# ------------------------------------------- measured acoustic features ----
# Used only to report measured values for "nervousness". These are NOT
# validated indicators of nervousness.
PITCH_FMIN = 65
PITCH_FMAX = 400
PAUSE_MIN_S = 0.40                  # a silent gap >= 0.4 s inside speech = pause
MIN_VOICED_S_FOR_FEATURES = 1.0

# ------------------------------------------------------- server (Flask) ----
HOST = os.environ.get("SERA_HOST", "127.0.0.1")   # local only by default
PORT = int(os.environ.get("SERA_PORT", "5000"))

# ------------------------------------------------------ Step 2: storage ----
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("SERA_DATA_DIR", os.path.join(_PROJECT_ROOT, "data"))
DB_PATH = os.environ.get("SERA_DB", os.path.join(DATA_DIR, "sera.sqlite3"))
SESSION_HOURS = int(os.environ.get("SERA_SESSION_HOURS", "8"))
# Set to "1" when serving over HTTPS so the session cookie is Secure.
COOKIE_SECURE = os.environ.get("SERA_COOKIE_SECURE", "0") == "1"
# Set to "1" only when one trusted reverse proxy (e.g. nginx) sits in front and
# sets X-Forwarded-For / X-Forwarded-Proto / X-Forwarded-Host. This lets the app
# see the real client IP for login rate limiting and know the request was HTTPS.
# Never enable it when clients can reach the backend directly.
TRUST_PROXY = os.environ.get("SERA_TRUST_PROXY", "0") == "1"

# ------------------------------------------------ login rate limiting ----
# After LOGIN_MAX_FAILURES wrong passwords for one username inside
# LOGIN_WINDOW_SECONDS, that username is locked for LOGIN_LOCKOUT_SECONDS.
# LOGIN_MAX_IP_FAILURES does the same per client IP across all usernames.
# 0 disables the corresponding limit. State is in memory and resets on restart.
LOGIN_MAX_FAILURES = int(os.environ.get("SERA_LOGIN_MAX_FAILURES", "5"))
LOGIN_WINDOW_SECONDS = int(os.environ.get("SERA_LOGIN_WINDOW_SECONDS", "300"))
LOGIN_LOCKOUT_SECONDS = int(os.environ.get("SERA_LOGIN_LOCKOUT_SECONDS", "300"))
LOGIN_MAX_IP_FAILURES = int(os.environ.get("SERA_LOGIN_MAX_IP_FAILURES", "20"))
