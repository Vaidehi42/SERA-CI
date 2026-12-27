"""
End-to-end smoke test. Needs the server running (python backend/app.py), the model loaded,
and an existing officer account.

Set credentials in the environment first, for example:
    $env:SERA_USER = "admin"
    $env:SERA_PASSWORD = "your-password"
    python tests/smoke_test.py

Logs in, sends a synthetic 6-second 'voice-like' tone to /analyse and checks the response.
A tone is NOT real speech, so the emotion label itself means nothing here; this only
proves login, CSRF, ffmpeg decoding, windowing, the model call and the JSON contract work.
"""
import http.cookiejar
import io
import json
import os
import sys
import urllib.error
import urllib.request
import uuid
import wave

import numpy as np

BASE = os.environ.get("SERA_BASE", "http://127.0.0.1:5000")
SR = 16000


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def make_wav():
    t = np.arange(6 * SR) / SR
    x = 0.3 * np.sin(2 * np.pi * 160 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def open_json(opener, path, data=None, headers=None):
    req = urllib.request.Request(BASE + path, data=data, headers=headers or {})
    try:
        with opener.open(req, timeout=180) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        raise SystemExit("HTTP %d on %s: %s" % (e.code, path, body))


def post_analyse(opener, csrf, wav):
    b = uuid.uuid4().hex
    body = (
        ("--%s\r\nContent-Disposition: form-data; name=\"source\"\r\n\r\nUploaded\r\n" % b).encode()
        + ("--%s\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"t.wav\"\r\n"
           "Content-Type: audio/wav\r\n\r\n" % b).encode() + wav + ("\r\n--%s--\r\n" % b).encode()
    )
    headers = {"Content-Type": "multipart/form-data; boundary=" + b, "X-CSRF-Token": csrf}
    return open_json(opener, "/analyse", data=body, headers=headers)


if __name__ == "__main__":
    user = os.environ.get("SERA_USER")
    password = os.environ.get("SERA_PASSWORD")
    if not user or not password:
        sys.exit("Set SERA_USER and SERA_PASSWORD first (see backend/manage.py create-user).")

    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    print("health:", open_json(opener, "/health"))

    login = open_json(opener, "/api/login",
                      data=json.dumps({"username": user, "password": password}).encode(),
                      headers={"Content-Type": "application/json"})
    csrf = login["csrf"]
    print("signed in as:", login["user"]["username"], "(%s)" % login["user"]["role"])

    r = post_analyse(opener, csrf, make_wav())
    need = ["caseId", "dominant", "confidence", "scores", "urgency", "urgencyScore",
            "urgencyExplanation", "timeline", "distress", "features", "indicators",
            "keywordCue", "limitations"]
    missing = [k for k in need if k not in r]
    assert not missing, "missing keys: %s" % missing
    assert r["urgency"] in ("High", "Medium", "Low")
    assert 0 <= r["urgencyScore"] <= 100
    assert len(r["timeline"]) >= 2
    assert "not validated" in " ".join(r["indicators"]).lower() or r["features"]["pitchVariationSemitones"] is None
    assert isinstance(r["keywordCue"], dict) and "concern" in r["keywordCue"]
    print("OK  windows=%d  urgency=%s (%d)  dominant=%s  keywordCue=%s" %
          (len(r["timeline"]), r["urgency"], r["urgencyScore"], r["dominantLabel"],
           r["keywordCue"].get("label")))
