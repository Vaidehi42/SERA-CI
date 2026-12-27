"""
SERA·CI Flask backend (Step 2: officer login, SQLite history, review/audit trail).

Run:  python backend/app.py   then open http://127.0.0.1:5000
Create the first user with:  python backend/manage.py create-user <username> --role admin
"""
import datetime
import functools
import hmac
import logging
import os
import secrets
import time

from flask import Flask, g, jsonify, request, send_from_directory, session
from flask_socketio import SocketIO, emit
from werkzeug.middleware.proxy_fix import ProxyFix

import audio_utils
import config
import database
import exporting
import pipeline
import rate_limit
import transcription
import urgency
from emotion_model import EmotionModel, SHORT

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("sera.app")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
FRONTEND_DIR = os.path.join(PROJECT_ROOT, "frontend")


def _load_secret_key():
    """Session signing key: SERA_SECRET_KEY env var, else data/secret.key (generated once)."""
    env = os.environ.get("SERA_SECRET_KEY")
    if env:
        return env
    path = os.path.join(config.DATA_DIR, "secret.key")
    try:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                value = f.read().strip()
            if value:
                return value
        os.makedirs(config.DATA_DIR, exist_ok=True)
        value = secrets.token_hex(32)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(value)
        return value
    except OSError:
        log.warning("Could not persist a session key; sessions will end when the server restarts.")
        return secrets.token_hex(32)


app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024
app.config["SECRET_KEY"] = _load_secret_key()
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = config.COOKIE_SECURE
app.config["PERMANENT_SESSION_LIFETIME"] = datetime.timedelta(hours=config.SESSION_HOURS)
# cors_allowed_origins=None => same-origin only (no wildcard CORS). The page is served by this same server.
# async_handlers=False: handle Socket.IO events on each connection's reader thread instead of
# spawning a fresh thread per event. Flask-SocketIO's default True created a new thread for
# every audio_window; private committed memory grew ~55 MB/window in the live performance test
# (evaluation/live_performance_results.md). Per-event handlers still queue on the model lock.
socketio = SocketIO(app, async_mode="threading", cors_allowed_origins=None,
                    async_handlers=False, max_http_buffer_size=2 * 1024 * 1024)
# When deployed behind one trusted HTTPS reverse proxy, honour its forwarded
# client IP / scheme / host headers. Leave off for direct local use.
if config.TRUST_PROXY:
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
if not config.COOKIE_SECURE and config.HOST not in ("127.0.0.1", "localhost", "::1"):
    log.warning("SERA_COOKIE_SECURE is off while binding to %s; serve behind HTTPS "
                "and set SERA_COOKIE_SECURE=1 outside localhost.", config.HOST)

model = EmotionModel()
_model_error = None
_db_ready_path = None
LOGIN_LIMITER = rate_limit.LoginRateLimiter(
    max_failures=config.LOGIN_MAX_FAILURES,
    window_seconds=config.LOGIN_WINDOW_SECONDS,
    lockout_seconds=config.LOGIN_LOCKOUT_SECONDS,
    max_ip_failures=config.LOGIN_MAX_IP_FAILURES,
)


def ensure_model():
    """Load once; remember a failure so /health can explain it."""
    global _model_error
    try:
        model.load()
        _model_error = None
    except Exception as e:  # noqa: BLE001
        _model_error = "%s: %s" % (type(e).__name__, e)
        log.exception("Model failed to load")
        raise


def ensure_db():
    """Create the SQLite schema once per configured database path."""
    global _db_ready_path
    if _db_ready_path != config.DB_PATH:
        database.init_db()
        _db_ready_path = config.DB_PATH


# ------------------------------------------------------------- auth utils ---
def current_user():
    uid = session.get("user_id")
    if not uid:
        return None
    user = database.get_user_by_id(uid)
    if not user:
        session.clear()
        return None
    return user


def login_required(roles=None):
    """Require a logged-in officer and a valid CSRF token on mutating requests."""
    def deco(fn):
        @functools.wraps(fn)
        def wrap(*args, **kwargs):
            ensure_db()
            user = current_user()
            if not user:
                return jsonify({"error": "Please log in."}), 401
            if request.method not in ("GET", "HEAD", "OPTIONS"):
                sent = request.headers.get("X-CSRF-Token", "")
                expected = session.get("csrf", "")
                if not sent or not expected or not hmac.compare_digest(sent, expected):
                    return jsonify({"error": "Invalid or missing security token. Reload the page and try again."}), 403
            if roles and user["role"] not in roles:
                return jsonify({"error": "You do not have permission for this action."}), 403
            g.user = user
            return fn(*args, **kwargs)
        return wrap
    return deco


@app.before_request
def _before_request():
    ensure_db()


# ------------------------------------------------------------------ pages ---
@app.after_request
def security_headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; font-src 'self'; "
        "img-src 'self' data: blob:; media-src 'self' blob:; "
        "connect-src 'self' ws: wss:; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
    )
    return resp


@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.get("/static/<path:name>")
def static_files(name):
    return send_from_directory(os.path.join(FRONTEND_DIR, "static"), name)


@app.get("/health")
def health():
    return jsonify({"ok": True, "model": config.MODEL_ID, "modelLoaded": model.loaded,
                    "modelError": _model_error, "windowSeconds": config.WINDOW_S,
                    "hopSeconds": config.HOP_S,
                    "transcription": transcription.get_transcriber().status()})


@app.get("/config")
def public_config():
    """Non-secret settings the frontend needs."""
    return jsonify({"windowSeconds": config.WINDOW_S, "hopSeconds": config.HOP_S,
                    "sampleRate": config.SAMPLE_RATE, "maxUploadMB": config.MAX_UPLOAD_MB,
                    "allowedExtensions": sorted(config.ALLOWED_EXTENSIONS),
                    "thresholds": {"high": config.HIGH_THRESHOLD, "medium": config.MEDIUM_THRESHOLD},
                    "transcriptionEnabled": config.TRANSCRIPTION_ENABLED})


# ------------------------------------------------------------------- auth ---
@app.post("/api/login")
def api_login():
    data = request.get_json(silent=True) or {}
    username = str(data.get("username") or "").strip()
    password = str(data.get("password") or "")
    if not username or not password:
        return jsonify({"error": "Enter your username and password."}), 400
    ip = request.remote_addr or "unknown"
    wait = LOGIN_LIMITER.retry_after(username, ip)
    if wait > 0:
        database.audit_event(None, "login_blocked",
                             detail={"username": username[:64], "retryAfter": wait})
        resp = jsonify({
            "error": "Too many failed sign-in attempts. Try again in %d second%s."
                     % (wait, "" if wait == 1 else "s"),
            "retryAfter": wait,
        })
        resp.status_code = 429
        resp.headers["Retry-After"] = str(wait)
        return resp
    user = database.authenticate(username, password)
    if not user:
        LOGIN_LIMITER.record_failure(username, ip)
        return jsonify({"error": "Invalid username or password."}), 401
    LOGIN_LIMITER.record_success(username, ip)
    session.clear()
    session["user_id"] = user["id"]
    session["csrf"] = secrets.token_urlsafe(32)
    session.permanent = True
    return jsonify({"user": user, "csrf": session["csrf"]})


@app.post("/api/logout")
@login_required()
def api_logout():
    database.audit_event(g.user["id"], "logout")
    session.clear()
    return jsonify({"ok": True})


@app.post("/api/me/password")
@login_required()
def api_change_password():
    data = request.get_json(silent=True) or {}
    current = str(data.get("currentPassword") or "")
    new = str(data.get("newPassword") or "")
    if not current or not new:
        return jsonify({"error": "Enter your current password and a new password."}), 400
    try:
        database.change_password(g.user["id"], current, new)
    except (PermissionError, ValueError) as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"ok": True})


@app.get("/api/me")
def api_me():
    user = current_user()
    if not user:
        return jsonify({"error": "Not logged in."}), 401
    token = session.get("csrf")
    if not token:
        token = session["csrf"] = secrets.token_urlsafe(32)
    return jsonify({"user": user, "csrf": token,
                    "liveConsentAt": database.latest_consent(user["id"])})


@app.post("/api/consent")
@login_required()
def api_consent():
    data = request.get_json(silent=True) or {}
    context = str(data.get("context") or "live_recording")
    try:
        database.record_consent(g.user["id"], context)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"ok": True, "consentedAt": database.latest_consent(g.user["id"], context)}), 201


# ---------------------------------------------------------------- upload ---
@app.errorhandler(413)
def too_large(_e):
    return jsonify({"error": "File is too large (maximum %d MB)." % config.MAX_UPLOAD_MB}), 413


@app.post("/analyse")
@login_required()
def analyse():
    f = request.files.get("audio")
    if f is None or not f.filename:
        return jsonify({"error": "No audio file was sent."}), 400
    ext = f.filename.rsplit(".", 1)[-1].lower() if "." in f.filename else ""
    if ext not in config.ALLOWED_EXTENSIONS:
        return jsonify({"error": "Unsupported file type. Allowed: %s." % ", ".join(sorted(config.ALLOWED_EXTENSIONS))}), 400
    source = request.form.get("source", "Uploaded")
    if source not in config.ALLOWED_SOURCES:
        source = "Uploaded"

    raw = f.read()                       # audio lives in memory only
    try:
        if not raw:
            raise audio_utils.AudioError("The file is empty.")
        samples = audio_utils.decode_to_mono16k(raw, ext)   # temp file deleted inside
    except audio_utils.AudioError as e:
        return jsonify({"error": str(e)}), 400
    finally:
        raw = None                       # drop the reference

    try:
        ensure_model()
        result = pipeline.analyse_samples(model, samples, source=source)
    except Exception:  # noqa: BLE001
        return jsonify({"error": "The emotion model is not available. Check the server console and /health."}), 503
    finally:
        samples = None                   # audio discarded after processing

    database.audit_event(
        g.user["id"], "analysis_run", case_id=result.get("caseId"),
        detail={"source": source, "duration": result.get("duration"),
                "windowsAnalysed": result.get("windowsAnalysed"),
                "urgency": result.get("urgency"),
                "keywordConcern": (result.get("keywordCue") or {}).get("concern")},
    )
    return jsonify(result)


# ------------------------------------------------------------------ cases ---
@app.post("/api/cases")
@login_required()
def api_save_case():
    data = request.get_json(silent=True)
    try:
        out = database.save_case(g.user["id"], data)
    except ValueError as e:
        status = 409 if "already" in str(e).lower() else 400
        return jsonify({"error": str(e)}), status
    return jsonify(out), 201


@app.get("/api/cases")
@login_required()
def api_list_cases():
    try:
        limit = int(request.args.get("limit", 500))
    except (TypeError, ValueError):
        limit = 500
    return jsonify({"cases": database.list_cases(limit)})


@app.get("/api/cases/export.csv")
@login_required()
def api_export_cases():
    rows = database.export_case_rows()
    database.audit_event(g.user["id"], "cases_exported",
                         detail={"format": "csv", "count": len(rows)})
    resp = app.response_class(exporting.cases_csv(rows), content_type="text/csv; charset=utf-8")
    resp.headers["Content-Disposition"] = (
        'attachment; filename="sera-cases-%s.csv"' % datetime.date.today().isoformat())
    return resp


@app.get("/api/cases/<case_id>/report.md")
@login_required()
def api_export_case_report(case_id):
    case = database.get_case(case_id)
    if not case:
        return jsonify({"error": "Case not found."}), 404
    database.audit_event(g.user["id"], "case_exported", case_id=case_id,
                         detail={"format": "markdown"})
    resp = app.response_class(exporting.case_report_markdown(case),
                              content_type="text/markdown; charset=utf-8")
    resp.headers["Content-Disposition"] = 'attachment; filename="%s-report.md"' % case["caseId"]
    return resp


@app.get("/api/cases/<case_id>")
@login_required()
def api_get_case(case_id):
    case = database.get_case(case_id)
    if not case:
        return jsonify({"error": "Case not found."}), 404
    return jsonify({"case": case})


@app.post("/api/cases/<case_id>/review")
@login_required()
def api_review_case(case_id):
    data = request.get_json(silent=True) or {}
    try:
        review = database.save_review(g.user["id"], case_id, data.get("decision"),
                                      data.get("urgency"), data.get("note"))
    except LookupError as e:
        return jsonify({"error": str(e)}), 404
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"ok": True, "review": review, "case": database.get_case(case_id)}), 201


@app.get("/api/dashboard")
@login_required()
def api_dashboard():
    return jsonify(database.dashboard_stats())


@app.get("/api/audit")
@login_required(roles=("supervisor", "admin"))
def api_audit():
    try:
        limit = int(request.args.get("limit", 200))
    except (TypeError, ValueError):
        limit = 200
    limit = max(1, min(limit, 1000))
    username = (request.args.get("user") or request.args.get("username") or "").strip()
    action = (request.args.get("action") or "").strip()
    date_from = (request.args.get("from") or "").strip()
    date_to = (request.args.get("to") or "").strip()
    filters = {
        "username": username or None,
        "action": action or None,
        "date_from": date_from or None,
        "date_to": date_to or None,
    }
    try:
        events = database.list_audit(limit, **filters)
        total = database.count_audit(**filters)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({
        "events": events,
        "total": total,
        "limit": limit,
        "filters": {"user": username, "action": action,
                    "from": date_from, "to": date_to},
        "options": database.audit_filter_options(),
    })


# ------------------------------------------------------ user management ---
@app.get("/api/users")
@login_required(roles=("supervisor", "admin"))
def api_list_users():
    return jsonify({"users": database.list_users()})


@app.post("/api/users")
@login_required(roles=("supervisor", "admin"))
def api_create_user():
    data = request.get_json(silent=True) or {}
    username = str(data.get("username") or "").strip()
    display_name = str(data.get("displayName") or data.get("name") or "").strip() or None
    role = str(data.get("role") or "officer").strip()
    password = str(data.get("password") or "")
    if role == "admin" and g.user["role"] != "admin":
        return jsonify({"error": "Only admins can create admin accounts."}), 403
    try:
        uid = database.create_user(username, password, display_name=display_name,
                                   role=role, actor_id=g.user["id"])
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"ok": True, "id": uid}), 201


def _can_manage_target(username):
    """Supervisors may not change admin accounts, including deactivation and password resets."""
    target = database.get_user_by_username(username)
    return not (target and g.user["role"] != "admin" and target["role"] == "admin")


@app.post("/api/users/<username>/status")
@login_required(roles=("supervisor", "admin"))
def api_set_user_status(username):
    data = request.get_json(silent=True) or {}
    active = data.get("active")
    if not isinstance(active, bool):
        return jsonify({"error": "Specify active: true or false."}), 400
    if not active and username.strip().lower() == g.user["username"].lower():
        return jsonify({"error": "You cannot deactivate your own account."}), 400
    if not _can_manage_target(username):
        return jsonify({"error": "Only admins can change admin accounts."}), 403
    try:
        result = database.set_user_active(username, active, actor_id=g.user["id"])
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"ok": True, "user": result})


@app.post("/api/users/<username>/password")
@login_required(roles=("supervisor", "admin"))
def api_reset_user_password(username):
    data = request.get_json(silent=True) or {}
    new = str(data.get("newPassword") or "")
    if not new:
        return jsonify({"error": "Enter a new password."}), 400
    if username.strip().lower() == g.user["username"].lower():
        return jsonify({"error": "Use Change password for your own account."}), 400
    if not _can_manage_target(username):
        return jsonify({"error": "Only admins can reset an admin password."}), 403
    try:
        database.set_password(username, new, actor_id=g.user["id"], action="password_reset")
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"ok": True})


# ------------------------------------------------------------------ live ---
# Per-connection state: recent risks so urgency is sustained across windows.
_sessions = {}
_live_asr_queue = None


def _emit_live_keyword(sid, seq, cue):
    try:
        socketio.emit("keyword_result", {"seq": seq, "keywordCue": cue}, to=sid)
    except Exception:  # noqa: BLE001 - a dropped live connection must not kill the worker
        log.exception("Could not emit live keyword result")


def live_keyword_queue():
    """Single bounded background ASR worker; created lazily so emotion latency is unaffected."""
    global _live_asr_queue
    if _live_asr_queue is None:
        _live_asr_queue = transcription.LiveTranscriptionQueue(
            _emit_live_keyword, max_pending=config.TRANSCRIPTION_LIVE_QUEUE)
    return _live_asr_queue


@socketio.on("connect")
def on_connect():
    ensure_db()
    user = current_user()
    if not user:
        return False
    _sessions[request.sid] = {"risks": [], "count": 0, "userId": user["id"]}
    emit("ready", {"windowSeconds": config.WINDOW_S, "hopSeconds": config.HOP_S,
                   "modelLoaded": model.loaded, "user": user["username"],
                   "transcriptionEnabled": config.TRANSCRIPTION_ENABLED})
    return True


@socketio.on("disconnect")
def on_disconnect():
    _sessions.pop(request.sid, None)


@socketio.on("reset")
def on_reset():
    if request.sid in _sessions:
        _sessions[request.sid] = {"risks": [], "count": 0,
                                  "userId": _sessions[request.sid].get("userId")}


@socketio.on("audio_window")
def on_audio_window(data):
    """data = {seq: int, wav: bytes (16-bit mono 16 kHz WAV, ~4 s)}"""
    if request.sid not in _sessions:
        emit("window_error", {"seq": None, "error": "Not signed in."})
        return
    t0 = time.perf_counter()
    sess = _sessions[request.sid]
    seq = data.get("seq") if isinstance(data, dict) else None
    wav = data.get("wav") if isinstance(data, dict) else None
    if not isinstance(wav, (bytes, bytearray)) or len(wav) > 400_000:
        emit("window_error", {"seq": seq, "error": "Invalid audio window."})
        return
    window_samples = None
    try:
        samples = audio_utils.wav_bytes_to_samples(bytes(wav))
        wav = None
        if len(samples) < config.MIN_AUDIO_S * config.SAMPLE_RATE:
            raise audio_utils.AudioError("Window too short.")
        ensure_model()
        probs, skip = pipeline.analyse_window(model, samples)
        if not skip:
            window_samples = samples
    except audio_utils.AudioError as e:
        emit("window_error", {"seq": seq, "error": str(e)})
        return
    except Exception:  # noqa: BLE001
        emit("window_error", {"seq": seq, "error": "Model unavailable."})
        return
    finally:
        samples = None

    if skip:
        emit("window_result", {"seq": seq, "skipped": True, "reason": "silence",
                               "latencyMs": int((time.perf_counter() - t0) * 1000)})
        return

    sess["risks"].append(urgency.window_risk(probs))
    sess["count"] += 1
    sustained = urgency.sustained_series(sess["risks"])[-1]
    level = urgency.capped_level(sustained, sess["count"])
    top, conf = pipeline.top_of(probs)
    pending_cue = transcription.unavailable_cue(
        "pending", enabled=config.TRANSCRIPTION_ENABLED, pending=True)
    emit("window_result", {
        "seq": seq, "skipped": False,
        "top": SHORT[top], "topLabel": pipeline.NAMES[top],
        "topConfidence": int(round(conf * 100)),
        "uncertain": conf < config.UNCERTAIN_CONFIDENCE,
        "scores": pipeline.pct_scores(probs),
        "distress": pipeline.distress_score(probs),
        "risk": round(urgency.window_risk(probs), 1),
        "urgencyScore": int(round(sustained)),
        "urgency": level,
        "windowsSoFar": sess["count"],
        "keywordCue": pending_cue,
        "latencyMs": int((time.perf_counter() - t0) * 1000),
    })
    # The optional ASR cue runs off the emotion path and arrives as a separate event.
    if config.TRANSCRIPTION_ENABLED and window_samples is not None:
        live_keyword_queue().submit(request.sid, seq, window_samples)


if __name__ == "__main__":
    ensure_db()
    if config.PRELOAD_MODEL:
        try:
            ensure_model()
        except Exception:  # noqa: BLE001
            log.error("Starting without the model. Fix the error above; /health shows the reason.")
    log.info("Open http://%s:%d", config.HOST, config.PORT)
    socketio.run(app, host=config.HOST, port=config.PORT, allow_unsafe_werkzeug=True)
