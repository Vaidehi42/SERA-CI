"""
SERA·CI Flask backend (step 1: model, upload analysis, live WebSocket, urgency).

Run:  python app.py   then open http://127.0.0.1:5000
Login + SQLite history are planned for the next step and are NOT in this file yet.
"""
import logging
import os
import time

from flask import Flask, jsonify, request, send_from_directory
from flask_socketio import SocketIO, emit

import audio_utils
import config
import pipeline
import urgency
from emotion_model import EmotionModel, SHORT

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("sera.app")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024
# cors_allowed_origins=None => same-origin only (no wildcard CORS). The page is served by this same server.
socketio = SocketIO(app, async_mode="threading", cors_allowed_origins=None,
                    max_http_buffer_size=2 * 1024 * 1024)

model = EmotionModel()
_model_error = None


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


# ------------------------------------------------------------------ pages ---
@app.after_request
def security_headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.get("/static/<path:name>")
def static_js(name):
    return send_from_directory(os.path.join(BASE_DIR, "static"), name)


@app.get("/health")
def health():
    return jsonify({"ok": True, "model": config.MODEL_ID, "modelLoaded": model.loaded,
                    "modelError": _model_error, "windowSeconds": config.WINDOW_S,
                    "hopSeconds": config.HOP_S})


@app.get("/config")
def public_config():
    """Non-secret settings the frontend needs."""
    return jsonify({"windowSeconds": config.WINDOW_S, "hopSeconds": config.HOP_S,
                    "sampleRate": config.SAMPLE_RATE, "maxUploadMB": config.MAX_UPLOAD_MB,
                    "allowedExtensions": sorted(config.ALLOWED_EXTENSIONS),
                    "thresholds": {"high": config.HIGH_THRESHOLD, "medium": config.MEDIUM_THRESHOLD}})


# ---------------------------------------------------------------- upload ---
@app.errorhandler(413)
def too_large(_e):
    return jsonify({"error": "File is too large (maximum %d MB)." % config.MAX_UPLOAD_MB}), 413


@app.post("/analyse")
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

    return jsonify(result)


# ------------------------------------------------------------------ live ---
# Per-connection state: recent risks so urgency is sustained across windows.
_sessions = {}


@socketio.on("connect")
def on_connect():
    _sessions[request.sid] = {"risks": [], "count": 0}
    emit("ready", {"windowSeconds": config.WINDOW_S, "hopSeconds": config.HOP_S,
                   "modelLoaded": model.loaded})


@socketio.on("disconnect")
def on_disconnect():
    _sessions.pop(request.sid, None)


@socketio.on("reset")
def on_reset():
    _sessions[request.sid] = {"risks": [], "count": 0}


@socketio.on("audio_window")
def on_audio_window(data):
    """data = {seq: int, wav: bytes (16-bit mono 16 kHz WAV, ~4 s), sentAt: ms}"""
    t0 = time.perf_counter()
    sess = _sessions.setdefault(request.sid, {"risks": [], "count": 0})
    seq = data.get("seq") if isinstance(data, dict) else None
    wav = data.get("wav") if isinstance(data, dict) else None
    if not isinstance(wav, (bytes, bytearray)) or len(wav) > 400_000:
        emit("window_error", {"seq": seq, "error": "Invalid audio window."})
        return
    try:
        samples = audio_utils.wav_bytes_to_samples(bytes(wav))
        wav = None
        if len(samples) < config.MIN_AUDIO_S * config.SAMPLE_RATE:
            raise audio_utils.AudioError("Window too short.")
        ensure_model()
        probs, skip = pipeline.analyse_window(model, samples)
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
    recent = sess["risks"][-config.SUSTAIN_WINDOWS:]
    sustained = sorted(recent)[len(recent) // 2] if len(recent) % 2 else \
        (sorted(recent)[len(recent) // 2 - 1] + sorted(recent)[len(recent) // 2]) / 2
    level = urgency.level_for(sustained)
    if len(sess["risks"]) < config.SUSTAIN_WINDOWS and level == "High":
        level = config.SHORT_CLIP_MAX_LEVEL
    top, conf = pipeline.top_of(probs)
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
        "latencyMs": int((time.perf_counter() - t0) * 1000),
    })


if __name__ == "__main__":
    if config.PRELOAD_MODEL:
        try:
            ensure_model()
        except Exception:  # noqa: BLE001
            log.error("Starting without the model. Fix the error above; /health shows the reason.")
    log.info("Open http://%s:%d", config.HOST, config.PORT)
    socketio.run(app, host=config.HOST, port=config.PORT, allow_unsafe_werkzeug=True)
