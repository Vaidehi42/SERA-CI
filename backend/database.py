"""SQLite storage for Step 2: users, case metadata, reviews, consents and audit log.

No audio is ever stored here. All timestamps are UTC ISO-8601 strings.
"""
import contextlib
import datetime
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3

import config

PBKDF2_ITERATIONS = 260_000

URGENCY_LEVELS = ("Low", "Medium", "High")
SOURCES = ("Uploaded", "Recorded")
ROLES = ("officer", "supervisor", "admin")
CONSENT_CONTEXTS = ("live_recording",)
EMOTION_CODES = {"ang", "fea", "sad", "dis", "sur", "hap", "neu", "oth", "unk", "unc"}

_CASE_ID_RE = re.compile(r"^SERA-\d{4}-[0-9A-F]{6}$")
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT NOT NULL UNIQUE COLLATE NOCASE,
  display_name TEXT NOT NULL,
  password_hash TEXT NOT NULL,
  role TEXT NOT NULL DEFAULT 'officer' CHECK (role IN ('officer','supervisor','admin')),
  is_active INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL,
  last_login_at TEXT
);

CREATE TABLE IF NOT EXISTS cases (
  id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  created_by INTEGER NOT NULL REFERENCES users(id),
  source TEXT NOT NULL CHECK (source IN ('Uploaded','Recorded')),
  duration REAL NOT NULL DEFAULT 0,
  dominant TEXT NOT NULL,
  dominant_label TEXT NOT NULL,
  top_guess TEXT,
  confidence INTEGER NOT NULL DEFAULT 0,
  uncertain INTEGER NOT NULL DEFAULT 0,
  urgency TEXT NOT NULL CHECK (urgency IN ('Low','Medium','High')),
  urgency_score INTEGER NOT NULL DEFAULT 0,
  urgency_explanation TEXT,
  action TEXT,
  basis TEXT,
  scores_json TEXT NOT NULL,
  distress_json TEXT NOT NULL,
  features_json TEXT NOT NULL,
  indicators_json TEXT NOT NULL,
  model TEXT,
  windows_analysed INTEGER,
  windows_skipped_silent INTEGER
);

CREATE TABLE IF NOT EXISTS reviews (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  case_id TEXT NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
  user_id INTEGER NOT NULL REFERENCES users(id),
  created_at TEXT NOT NULL,
  decision TEXT NOT NULL CHECK (decision IN ('confirm','override')),
  urgency_from TEXT NOT NULL CHECK (urgency_from IN ('Low','Medium','High')),
  urgency_to TEXT NOT NULL CHECK (urgency_to IN ('Low','Medium','High')),
  note TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS consents (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES users(id),
  context TEXT NOT NULL,
  acknowledged_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL,
  user_id INTEGER REFERENCES users(id),
  action TEXT NOT NULL,
  case_id TEXT,
  detail_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_cases_created ON cases(created_at);
CREATE INDEX IF NOT EXISTS idx_reviews_case ON reviews(case_id);
CREATE INDEX IF NOT EXISTS idx_consents_user ON consents(user_id);
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log(ts);
CREATE INDEX IF NOT EXISTS idx_audit_user ON audit_log(user_id);
CREATE INDEX IF NOT EXISTS idx_audit_action ON audit_log(action);
"""


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _connect():
    path = config.DB_PATH
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(path, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextlib.contextmanager
def db_conn():
    conn = _connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    with db_conn() as conn:
        try:
            conn.execute("PRAGMA journal_mode = WAL")
        except sqlite3.DatabaseError:
            pass
        conn.executescript(SCHEMA)


# ------------------------------------------------------------------ users ---
def hash_password(password):
    """PBKDF2-HMAC-SHA256 with a random salt (stdlib only, no extra dependency)."""
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return "pbkdf2_sha256$%d$%s$%s" % (PBKDF2_ITERATIONS, salt.hex(), digest.hex())


def verify_password(password, stored):
    try:
        algo, iters, salt_hex, hash_hex = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"),
                                     bytes.fromhex(salt_hex), int(iters))
        return hmac.compare_digest(digest.hex(), hash_hex)
    except (AttributeError, ValueError):
        return False


def create_user(username, password, display_name=None, role="officer", actor_id=None):
    username = (username or "").strip()
    if not _USERNAME_RE.match(username):
        raise ValueError("Username must be 3-32 characters: letters, numbers, _ . -")
    if not isinstance(password, str) or len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    if role not in ROLES:
        raise ValueError("Role must be one of: %s." % ", ".join(ROLES))
    name = (display_name or username).strip() or username
    with db_conn() as conn:
        if conn.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
            raise ValueError("A user with that username already exists.")
        cur = conn.execute(
            "INSERT INTO users (username, display_name, password_hash, role, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (username, name, hash_password(password), role, now_iso()),
        )
        uid = cur.lastrowid
        log_audit(conn, actor_id if actor_id is not None else uid, "user_created",
                  detail={"username": username, "role": role})
        return uid


def set_password(username, password, actor_id=None, action="password_changed",
                 detail=None):
    """Set a password. When actor_id is given, attribute the audit event to that actor."""
    if not isinstance(password, str) or len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    username = (username or "").strip()
    with db_conn() as conn:
        row = conn.execute("SELECT id, username FROM users WHERE username = ?",
                           (username,)).fetchone()
        if not row:
            raise ValueError("User not found.")
        conn.execute("UPDATE users SET password_hash = ? WHERE id = ?",
                     (hash_password(password), row["id"]))
        event_detail = dict(detail or {})
        if actor_id is not None:
            event_detail.setdefault("username", row["username"])
            event_detail.setdefault("targetUserId", row["id"])
        log_audit(conn, actor_id if actor_id is not None else row["id"], action,
                  detail=event_detail or None)


def change_password(user_id, current_password, new_password):
    """Self-service password change; requires the current password to match."""
    if not isinstance(new_password, str) or len(new_password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    mismatch = False
    with db_conn() as conn:
        row = conn.execute(
            "SELECT id, username, password_hash FROM users WHERE id = ? AND is_active = 1",
            (user_id,),
        ).fetchone()
        if not row:
            raise ValueError("User not found.")
        if not verify_password(current_password or "", row["password_hash"]):
            log_audit(conn, row["id"], "password_change_failed",
                      detail={"reason": "current password did not match"})
            mismatch = True
        else:
            conn.execute("UPDATE users SET password_hash = ? WHERE id = ?",
                         (hash_password(new_password), row["id"]))
            log_audit(conn, row["id"], "password_changed", detail={"self": True})
    if mismatch:
        raise PermissionError("Current password is incorrect.")


def set_user_active(username, active, actor_id=None):
    """Activate or deactivate a user account without deleting its history."""
    username = (username or "").strip()
    with db_conn() as conn:
        row = conn.execute("SELECT id, username, is_active FROM users WHERE username = ?",
                           (username,)).fetchone()
        if not row:
            raise ValueError("User not found.")
        new_state = 1 if active else 0
        if int(row["is_active"]) == new_state:
            return {"id": row["id"], "username": row["username"],
                    "isActive": bool(new_state), "changed": False}
        conn.execute("UPDATE users SET is_active = ? WHERE id = ?", (new_state, row["id"]))
        log_audit(conn, actor_id if actor_id is not None else row["id"],
                  "user_reactivated" if new_state else "user_deactivated",
                  detail={"username": row["username"], "targetUserId": row["id"]})
    return {"id": row["id"], "username": row["username"],
            "isActive": bool(new_state), "changed": True}


def list_users():
    with db_conn() as conn:
        rows = conn.execute(
            "SELECT id, username, display_name, role, is_active, created_at, last_login_at "
            "FROM users ORDER BY id"
        ).fetchall()
    return [dict(r) for r in rows]


def get_user_by_username(username):
    username = (username or "").strip()
    with db_conn() as conn:
        row = conn.execute(
            "SELECT id, username, display_name, role, is_active, created_at, last_login_at "
            "FROM users WHERE username = ?", (username,)
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id):
    if user_id is None:
        return None
    with db_conn() as conn:
        row = conn.execute(
            "SELECT id, username, display_name, role, is_active FROM users "
            "WHERE id = ? AND is_active = 1", (user_id,)
        ).fetchone()
    return dict(row) if row else None


def authenticate(username, password):
    """Return the public user dict on success, else None. Logs login success/failure."""
    username = (username or "").strip()
    with db_conn() as conn:
        row = conn.execute(
            "SELECT id, username, display_name, role, password_hash, is_active "
            "FROM users WHERE username = ?", (username,)
        ).fetchone()
        if (not row or not row["is_active"]
                or not verify_password(password or "", row["password_hash"])):
            log_audit(conn, None, "login_failed", detail={"username": username[:64]})
            return None
        conn.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (now_iso(), row["id"]))
        log_audit(conn, row["id"], "login")
        return {"id": row["id"], "username": row["username"],
                "display_name": row["display_name"], "role": row["role"]}


# ------------------------------------------------------------------ audit ---
def log_audit(conn, user_id, action, case_id=None, detail=None):
    conn.execute(
        "INSERT INTO audit_log (ts, user_id, action, case_id, detail_json) "
        "VALUES (?, ?, ?, ?, ?)",
        (now_iso(), user_id, action, case_id,
         json.dumps(detail or {}, ensure_ascii=False)),
    )


def audit_event(user_id, action, case_id=None, detail=None):
    with db_conn() as conn:
        log_audit(conn, user_id, action, case_id=case_id, detail=detail)


def _parse_audit_date(value, label):
    if value is None or str(value).strip() == "":
        return None
    if isinstance(value, datetime.datetime):
        return value.date()
    if isinstance(value, datetime.date):
        return value
    text = str(value).strip()
    if len(text) != 10:
        raise ValueError("%s date must be YYYY-MM-DD." % label)
    try:
        return datetime.date.fromisoformat(text)
    except ValueError:
        raise ValueError("%s date must be YYYY-MM-DD." % label)


def _audit_filter_sql(username=None, action=None, date_from=None, date_to=None):
    clauses, params = [], []
    username = (username or "").strip()
    action = (action or "").strip()
    if username:
        clauses.append("u.username = ? COLLATE NOCASE")
        params.append(username)
    if action:
        clauses.append("a.action = ?")
        params.append(action)
    start = _parse_audit_date(date_from, "From")
    end = _parse_audit_date(date_to, "To")
    if start and end and start > end:
        raise ValueError("From date must be on or before To date.")
    if start:
        clauses.append("a.ts >= ?")
        params.append(start.isoformat() + "T00:00:00")
    if end:
        clauses.append("a.ts < ?")
        params.append((end + datetime.timedelta(days=1)).isoformat() + "T00:00:00")
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    return where, params


def list_audit(limit=200, username=None, action=None, date_from=None, date_to=None):
    limit = max(1, min(int(limit), 1000))
    where, params = _audit_filter_sql(username, action, date_from, date_to)
    with db_conn() as conn:
        rows = conn.execute(
            "SELECT a.id, a.ts, a.user_id, u.username, a.action, a.case_id, a.detail_json "
            "FROM audit_log a LEFT JOIN users u ON u.id = a.user_id" + where +
            " ORDER BY a.id DESC LIMIT ?", tuple(params) + (limit,)
        ).fetchall()
    out = []
    for r in rows:
        try:
            detail = json.loads(r["detail_json"] or "{}")
        except ValueError:
            detail = {}
        out.append({
            "id": r["id"], "ts": r["ts"], "userId": r["user_id"],
            "username": r["username"], "action": r["action"],
            "caseId": r["case_id"], "detail": detail,
        })
    return out


def count_audit(username=None, action=None, date_from=None, date_to=None):
    where, params = _audit_filter_sql(username, action, date_from, date_to)
    with db_conn() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM audit_log a LEFT JOIN users u ON u.id = a.user_id" + where,
            tuple(params),
        ).fetchone()
    return int(row["n"])


def audit_filter_options():
    """Usernames and action types available for the audit-log filter controls."""
    with db_conn() as conn:
        users = [r["username"] for r in conn.execute(
            "SELECT username FROM users ORDER BY username COLLATE NOCASE")]
        actions = [r["action"] for r in conn.execute(
            "SELECT DISTINCT action FROM audit_log ORDER BY action")]
    return {"users": users, "actions": actions}


def record_consent(user_id, context):
    context = (context or "").strip()
    if context not in CONSENT_CONTEXTS:
        raise ValueError("Unknown consent context.")
    with db_conn() as conn:
        cur = conn.execute(
            "INSERT INTO consents (user_id, context, acknowledged_at) VALUES (?, ?, ?)",
            (user_id, context, now_iso()),
        )
        log_audit(conn, user_id, "consent_given", detail={"context": context})
        return cur.lastrowid


def latest_consent(user_id, context="live_recording"):
    with db_conn() as conn:
        row = conn.execute(
            "SELECT acknowledged_at FROM consents WHERE user_id = ? AND context = ? "
            "ORDER BY id DESC LIMIT 1", (user_id, context),
        ).fetchone()
    return row["acknowledged_at"] if row else None


# ------------------------------------------------------------------ cases ---
def _latest_review(conn, case_id):
    row = conn.execute(
        "SELECT r.id, r.case_id, r.user_id, r.created_at, r.decision, r.urgency_from, "
        "r.urgency_to, r.note, u.username, u.display_name "
        "FROM reviews r JOIN users u ON u.id = r.user_id "
        "WHERE r.case_id = ? ORDER BY r.id DESC LIMIT 1", (case_id,)
    ).fetchone()
    return _review_row(row) if row else None


def _review_row(row):
    return {
        "id": row["id"], "caseId": row["case_id"],
        "decision": row["decision"],
        "urgencyFrom": row["urgency_from"], "urgencyTo": row["urgency_to"],
        "note": row["note"], "createdAt": row["created_at"],
        "user": {"username": row["username"], "displayName": row["display_name"]},
    }


def _effective_urgency(conn, case_id, original):
    review = _latest_review(conn, case_id)
    return review["urgencyTo"] if review else original


def save_case(user_id, data):
    """Validate and persist analysis metadata. Raises ValueError for bad input."""
    if not isinstance(data, dict):
        raise ValueError("Invalid case data.")
    case_id = str(data.get("caseId") or "").strip()
    if not _CASE_ID_RE.match(case_id):
        raise ValueError("Invalid case ID.")
    source = data.get("source")
    if source not in SOURCES:
        raise ValueError("Invalid source.")
    urgency = data.get("urgency")
    if urgency not in URGENCY_LEVELS:
        raise ValueError("Invalid urgency.")
    dominant = str(data.get("dominant") or "")
    if dominant not in EMOTION_CODES:
        raise ValueError("Invalid dominant emotion.")
    scores = data.get("scores")
    if not isinstance(scores, dict) or not all(
            k in scores and isinstance(scores[k], (int, float)) for k in
            ("ang", "fea", "sad", "dis", "sur", "hap", "neu", "oth", "unk")):
        raise ValueError("Invalid scores.")
    try:
        duration = max(0.0, float(data.get("duration") or 0))
        confidence = max(0, min(100, int(data.get("confidence") or 0)))
        urgency_score = max(0, min(100, int(data.get("urgencyScore") or 0)))
        windows_analysed = int(data.get("windowsAnalysed") or 0)
        windows_skipped = int(data.get("windowsSkippedSilent") or 0)
    except (TypeError, ValueError):
        raise ValueError("Invalid numeric field.")
    indicators = data.get("indicators")
    if not isinstance(indicators, list):
        raise ValueError("Invalid indicators.")
    distress = data.get("distress") if isinstance(data.get("distress"), dict) else {}
    features = data.get("features") if isinstance(data.get("features"), dict) else {}
    dominant_label = str(data.get("dominantLabel") or dominant)[:80]
    top_guess = data.get("topGuess")
    if top_guess is not None:
        top_guess = str(top_guess)[:10]

    with db_conn() as conn:
        if conn.execute("SELECT 1 FROM cases WHERE id = ?", (case_id,)).fetchone():
            raise ValueError("This case has already been saved.")
        conn.execute(
            "INSERT INTO cases (id, created_at, created_by, source, duration, dominant, "
            "dominant_label, top_guess, confidence, uncertain, urgency, urgency_score, "
            "urgency_explanation, action, basis, scores_json, distress_json, features_json, "
            "indicators_json, model, windows_analysed, windows_skipped_silent) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (case_id, now_iso(), user_id, source, duration, dominant, dominant_label,
             top_guess, confidence, 1 if data.get("uncertain") else 0, urgency,
             urgency_score, str(data.get("urgencyExplanation") or ""),
             str(data.get("action") or ""), str(data.get("basis") or ""),
             json.dumps(scores, ensure_ascii=False),
             json.dumps(distress, ensure_ascii=False),
             json.dumps(features, ensure_ascii=False),
             json.dumps([str(x) for x in indicators], ensure_ascii=False),
             str(data.get("model") or "")[:120], windows_analysed, windows_skipped),
        )
        log_audit(conn, user_id, "case_saved", case_id=case_id,
                  detail={"source": source, "urgency": urgency,
                          "urgencyScore": urgency_score})
    return {"ok": True, "caseId": case_id}


def _case_from_row(row, latest_review=None):
    effective = latest_review["urgencyTo"] if latest_review else row["urgency"]
    return {
        "caseId": row["id"], "createdAt": row["created_at"],
        "createdBy": {"username": row["created_by_username"],
                      "displayName": row["created_by_name"]},
        "source": row["source"], "duration": row["duration"],
        "dominant": row["dominant"], "dominantLabel": row["dominant_label"],
        "topGuess": row["top_guess"], "confidence": row["confidence"],
        "uncertain": bool(row["uncertain"]),
        "urgency": row["urgency"], "urgencyScore": row["urgency_score"],
        "urgencyExplanation": row["urgency_explanation"], "action": row["action"],
        "basis": row["basis"],
        "scores": json.loads(row["scores_json"]),
        "distress": json.loads(row["distress_json"]),
        "features": json.loads(row["features_json"]),
        "indicators": json.loads(row["indicators_json"]),
        "model": row["model"],
        "windowsAnalysed": row["windows_analysed"],
        "windowsSkippedSilent": row["windows_skipped_silent"],
        "effectiveUrgency": effective,
        "latestReview": latest_review,
    }


def get_case(case_id):
    with db_conn() as conn:
        row = conn.execute(
            "SELECT c.*, u.username AS created_by_username, u.display_name AS created_by_name "
            "FROM cases c JOIN users u ON u.id = c.created_by WHERE c.id = ?", (case_id,)
        ).fetchone()
        if not row:
            return None
        reviews = [_review_row(r) for r in conn.execute(
            "SELECT r.id, r.case_id, r.user_id, r.created_at, r.decision, r.urgency_from, "
            "r.urgency_to, r.note, u.username, u.display_name "
            "FROM reviews r JOIN users u ON u.id = r.user_id "
            "WHERE r.case_id = ? ORDER BY r.id DESC", (case_id,)
        ).fetchall()]
    latest = reviews[0] if reviews else None
    case = _case_from_row(row, latest)
    case["reviews"] = reviews
    return case


def list_cases(limit=500):
    limit = max(1, min(int(limit), 2000))
    with db_conn() as conn:
        rows = conn.execute(
            "SELECT c.*, u.username AS created_by_username, u.display_name AS created_by_name "
            "FROM cases c JOIN users u ON u.id = c.created_by "
            "ORDER BY c.created_at DESC, c.rowid DESC LIMIT ?", (limit,)
        ).fetchall()
        out = []
        for row in rows:
            latest = _latest_review(conn, row["id"])
            effective = latest["urgencyTo"] if latest else row["urgency"]
            out.append({
                "caseId": row["id"], "createdAt": row["created_at"],
                "createdBy": {"username": row["created_by_username"],
                              "displayName": row["created_by_name"]},
                "source": row["source"], "duration": row["duration"],
                "dominant": row["dominant"], "dominantLabel": row["dominant_label"],
                "confidence": row["confidence"],
                "urgency": row["urgency"], "urgencyScore": row["urgency_score"],
                "action": row["action"], "effectiveUrgency": effective,
                "latestReview": latest,
            })
    return out


def export_case_rows():
    """All saved cases flattened for CSV export, with the latest human review decision."""
    with db_conn() as conn:
        rows = conn.execute(
            "SELECT c.*, u.username AS created_by_username, u.display_name AS created_by_name "
            "FROM cases c JOIN users u ON u.id = c.created_by "
            "ORDER BY c.created_at DESC, c.rowid DESC"
        ).fetchall()
        out = []
        for row in rows:
            latest = _latest_review(conn, row["id"])
            out.append({
                "caseId": row["id"], "createdAt": row["created_at"],
                "createdBy": row["created_by_username"],
                "createdByName": row["created_by_name"],
                "source": row["source"], "durationSeconds": row["duration"],
                "dominant": row["dominant"], "dominantLabel": row["dominant_label"],
                "confidence": row["confidence"], "uncertain": bool(row["uncertain"]),
                "model": row["model"] or "",
                "modelUrgency": row["urgency"], "urgencyScore": row["urgency_score"],
                "effectiveUrgency": latest["urgencyTo"] if latest else row["urgency"],
                "action": row["action"] or "",
                "reviewDecision": latest["decision"] if latest else "",
                "reviewedBy": latest["user"]["username"] if latest else "",
                "reviewedAt": latest["createdAt"] if latest else "",
                "reviewNote": latest["note"] if latest else "",
            })
    return out


def save_review(user_id, case_id, decision, urgency, note):
    decision = (decision or "").strip().lower()
    if decision not in ("confirm", "override"):
        raise ValueError("Decision must be 'confirm' or 'override'.")
    note = (note or "").strip()
    if not note:
        raise ValueError("A note is required for every review.")
    if len(note) > 1000:
        raise ValueError("Note is too long (maximum 1000 characters).")
    urgency = (urgency or "").strip()
    with db_conn() as conn:
        row = conn.execute("SELECT id, urgency FROM cases WHERE id = ?", (case_id,)).fetchone()
        if not row:
            raise LookupError("Case not found.")
        current = _effective_urgency(conn, case_id, row["urgency"])
        if decision == "confirm":
            target = current
        else:
            if urgency not in URGENCY_LEVELS:
                raise ValueError("Override must choose Low, Medium or High.")
            if urgency == current:
                raise ValueError("Choose a different urgency level to override.")
            target = urgency
        created = now_iso()
        cur = conn.execute(
            "INSERT INTO reviews (case_id, user_id, created_at, decision, urgency_from, "
            "urgency_to, note) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (case_id, user_id, created, decision, current, target, note),
        )
        rid = cur.lastrowid
        log_audit(conn, user_id, "review_" + decision, case_id=case_id,
                  detail={"reviewId": rid, "from": current, "to": target, "note": note})
    return {"id": rid, "caseId": case_id, "decision": decision,
            "urgencyFrom": current, "urgencyTo": target, "note": note,
            "createdAt": created}


# -------------------------------------------------------------- dashboard ---
def dashboard_stats():
    now = datetime.datetime.now(datetime.timezone.utc)
    today = now.date().isoformat()
    with db_conn() as conn:
        rows = conn.execute(
            "SELECT c.*, u.username AS created_by_username, u.display_name AS created_by_name "
            "FROM cases c JOIN users u ON u.id = c.created_by "
            "ORDER BY c.created_at DESC, c.rowid DESC"
        ).fetchall()
        summaries = []
        for row in rows:
            latest = _latest_review(conn, row["id"])
            effective = latest["urgencyTo"] if latest else row["urgency"]
            summaries.append({
                "caseId": row["id"], "createdAt": row["created_at"],
                "duration": row["duration"], "dominant": row["dominant"],
                "dominantLabel": row["dominant_label"], "confidence": row["confidence"],
                "urgency": row["urgency"], "effectiveUrgency": effective,
                "urgencyScore": row["urgency_score"], "source": row["source"],
                "latestReview": latest,
            })

    total = len(summaries)
    high = sum(1 for s in summaries if s["effectiveUrgency"] == "High")
    today_count = sum(1 for s in summaries if (s["createdAt"] or "")[:10] == today)
    avg_conf = round(sum(s["confidence"] for s in summaries) / total) if total else None
    dist = {}
    for s in summaries:
        k = s["dominant"] or "unc"
        dist[k] = dist.get(k, 0) + 1
    daily_counts = {}
    for s in summaries:
        d = (s["createdAt"] or "")[:10]
        if d:
            daily_counts[d] = daily_counts.get(d, 0) + 1
    daily = []
    for i in range(6, -1, -1):
        d = (now.date() - datetime.timedelta(days=i)).isoformat()
        daily.append({"date": d, "count": daily_counts.get(d, 0)})
    reviewed = sum(1 for s in summaries if s["latestReview"])
    overrides = sum(1 for s in summaries if s["latestReview"]
                    and s["latestReview"]["decision"] == "override")
    return {
        "total": total, "high": high, "today": today_count,
        "avgConfidence": avg_conf,
        "reviewed": reviewed, "pendingReview": total - reviewed,
        "overrides": overrides,
        "emotionDistribution": dist,
        "daily": daily,
        "recent": summaries[:5],
    }
