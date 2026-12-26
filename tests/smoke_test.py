"""
End-to-end smoke test. Needs the server running (python app.py) and the model loaded.
Sends a synthetic 6-second 'voice-like' tone to /analyse and checks the response shape.
A tone is NOT real speech, so the emotion label itself means nothing here; this only
proves ffmpeg decoding, windowing, the model call and the JSON contract work.

    python tests/smoke_test.py
"""
import io
import json
import urllib.request
import uuid
import wave

import numpy as np

BASE = "http://127.0.0.1:5000"
SR = 16000


def make_wav():
    t = np.arange(6 * SR) / SR
    x = 0.3 * np.sin(2 * np.pi * 160 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def post(wav):
    b = uuid.uuid4().hex
    body = (
        ("--%s\r\nContent-Disposition: form-data; name=\"source\"\r\n\r\nUploaded\r\n" % b).encode()
        + ("--%s\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"t.wav\"\r\n"
           "Content-Type: audio/wav\r\n\r\n" % b).encode() + wav + ("\r\n--%s--\r\n" % b).encode()
    )
    req = urllib.request.Request(BASE + "/analyse", data=body,
                                 headers={"Content-Type": "multipart/form-data; boundary=" + b})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())


if __name__ == "__main__":
    print("health:", json.loads(urllib.request.urlopen(BASE + "/health").read()))
    r = post(make_wav())
    need = ["caseId", "dominant", "confidence", "scores", "urgency", "urgencyScore",
            "urgencyExplanation", "timeline", "distress", "features", "indicators", "limitations"]
    missing = [k for k in need if k not in r]
    assert not missing, "missing keys: %s" % missing
    assert r["urgency"] in ("High", "Medium", "Low")
    assert 0 <= r["urgencyScore"] <= 100
    assert len(r["timeline"]) >= 2
    assert "not validated" in " ".join(r["indicators"]).lower() or r["features"]["pitchVariationSemitones"] is None
    print("OK  windows=%d  urgency=%s (%d)  dominant=%s" %
          (len(r["timeline"]), r["urgency"], r["urgencyScore"], r["dominantLabel"]))
