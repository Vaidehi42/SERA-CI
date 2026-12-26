"""
Unit tests for the parts that do NOT need the model or ffmpeg:
label mapping, windowing, silence gating, WAV parsing, urgency scoring.

Run from the project root:  python -m unittest discover -s tests -p "test_core.py" -v
Model/ffmpeg end-to-end check:  python tests/smoke_test.py  (needs the server running)
"""
import io
import json
import os
import sys
import tempfile
import unittest
import wave
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))

import numpy as np

import audio_utils
import config
import database
import emotion_model
import pipeline
import urgency

SR = config.SAMPLE_RATE


def probs(**kw):
    p = {k: 0.0 for k in emotion_model.CANONICAL}
    p.update(kw)
    return p


class LabelMapping(unittest.TestCase):
    def test_chinese_slash_english(self):
        self.assertEqual(emotion_model.normalise_label("生气/angry"), "angry")
        self.assertEqual(emotion_model.normalise_label("恐惧/fearful"), "fearful")
        self.assertEqual(emotion_model.normalise_label("厌恶/disgusted"), "disgusted")
        self.assertEqual(emotion_model.normalise_label("吃惊/surprised"), "surprised")
        self.assertEqual(emotion_model.normalise_label("其他/other"), "other")
        self.assertEqual(emotion_model.normalise_label("<unk>"), "unknown")

    def test_plain_and_unexpected(self):
        self.assertEqual(emotion_model.normalise_label("Sad"), "sad")
        self.assertEqual(emotion_model.normalise_label("something new"), "unknown")

    def test_map_scores_sums_to_one_and_has_all_keys(self):
        labels = ["生气/angry", "开心/happy", "中立/neutral", "难过/sad", "恐惧/fearful",
                  "厌恶/disgusted", "吃惊/surprised", "其他/other", "<unk>"]
        out = emotion_model.map_scores(labels, [0.1] * 9)
        self.assertEqual(set(out), set(emotion_model.CANONICAL))
        self.assertAlmostEqual(sum(out.values()), 1.0, places=6)


class Windows(unittest.TestCase):
    def test_four_second_windows_every_two_seconds(self):
        w = audio_utils.make_windows(10 * SR)
        starts = [s / SR for s, _ in w]
        self.assertEqual(starts[:4], [0.0, 2.0, 4.0, 6.0])
        self.assertEqual(w[0][1] - w[0][0], 4 * SR)
        self.assertEqual(w[-1][1], 10 * SR)

    def test_short_clip_single_window(self):
        self.assertEqual(len(audio_utils.make_windows(int(2.5 * SR))), 1)


class Silence(unittest.TestCase):
    def test_silence_skipped_speechlike_kept(self):
        self.assertTrue(audio_utils.is_silent(np.zeros(4 * SR, dtype=np.float32)))
        t = np.arange(4 * SR) / SR
        tone = (0.2 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
        self.assertFalse(audio_utils.is_silent(tone))


class WavParsing(unittest.TestCase):
    def _wav(self, rate=SR, channels=1):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(channels)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes((np.zeros(SR) * 32767).astype("<i2").tobytes() * channels)
        return buf.getvalue()

    def test_valid(self):
        self.assertEqual(len(audio_utils.wav_bytes_to_samples(self._wav())), SR)

    def test_wrong_rate_and_garbage_rejected(self):
        with self.assertRaises(audio_utils.AudioError):
            audio_utils.wav_bytes_to_samples(self._wav(rate=44100))
        with self.assertRaises(audio_utils.AudioError):
            audio_utils.wav_bytes_to_samples(b"not a wav")


class Features(unittest.TestCase):
    def test_pitch_variation_and_pauses_measured_from_audio(self):
        t = np.arange(int(1.0 * SR)) / SR
        tone = (0.3 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)
        gap = np.zeros(int(0.6 * SR), dtype=np.float32)
        x = np.concatenate([tone, gap, tone])
        f = audio_utils.measure_features(x)
        self.assertFalse(f["validated"])
        self.assertEqual(f["pauseCount"], 1)
        self.assertLess(f["pitchVariationSemitones"], 0.5)   # steady tone => ~no variation

    def test_not_enough_speech_gives_none(self):
        f = audio_utils.measure_features(np.zeros(SR, dtype=np.float32))
        self.assertIsNone(f["pitchVariationSemitones"])


class Urgency(unittest.TestCase):
    def test_sustained_fear_reaches_high(self):
        r = urgency.assess([probs(fearful=0.8, neutral=0.2)] * 4)
        self.assertEqual(r["level"], "High")

    def test_sustained_sadness_reaches_high(self):
        r = urgency.assess([probs(sad=0.85, neutral=0.15)] * 4)
        self.assertEqual(r["level"], "High")

    def test_sustained_anger_reaches_high(self):
        r = urgency.assess([probs(angry=0.9, neutral=0.1)] * 4)
        self.assertEqual(r["level"], "High")

    def test_single_noisy_window_cannot_alert(self):
        calm = probs(neutral=0.9, happy=0.1)
        spike = probs(angry=0.95, neutral=0.05)
        r = urgency.assess([calm, calm, spike, calm, calm])
        self.assertEqual(r["level"], "Low")

    def test_spike_in_first_window_cannot_alert(self):
        calm = probs(neutral=1.0)
        r = urgency.assess([probs(angry=0.95, neutral=0.05)] + [calm] * 4)
        self.assertEqual(r["level"], "Low")

    def test_neutral_and_happy_are_low(self):
        r = urgency.assess([probs(neutral=0.7, happy=0.3)] * 5)
        self.assertEqual(r["level"], "Low")
        self.assertEqual(r["score"], 0)

    def test_very_short_clip_capped_at_medium(self):
        r = urgency.assess([probs(fearful=0.95, neutral=0.05)])
        self.assertEqual(r["level"], "Medium")
        self.assertIn("limited", r["explanation"].lower())

    def test_no_speech(self):
        r = urgency.assess([])
        self.assertEqual(r["level"], "Low")

    def test_explanation_never_claims_guilt(self):
        r = urgency.assess([probs(fearful=0.9, neutral=0.1)] * 3)
        self.assertIn("not evidence", r["explanation"])

    def test_weights_all_come_from_config(self):
        self.assertAlmostEqual(urgency.window_risk(probs(fearful=1.0)), 100 * config.URGENCY_WEIGHTS["fearful"])

    def test_sustained_series_is_causal(self):
        risks = [90.0, 0.0, 0.0]
        out = urgency.sustained_series(risks)
        # First window must not depend on later windows.
        self.assertEqual(out[0], 90.0)
        self.assertEqual(out[1], 45.0)
        self.assertEqual(out[2], 0.0)

    def test_capped_level_helper(self):
        self.assertEqual(urgency.capped_level(95, 1), config.SHORT_CLIP_MAX_LEVEL)
        self.assertEqual(urgency.capped_level(95, 2), config.SHORT_CLIP_MAX_LEVEL)
        self.assertEqual(urgency.capped_level(95, config.SUSTAIN_WINDOWS), "High")
        self.assertEqual(urgency.capped_level(40, 1), "Medium")

    def test_confirmed_high_requires_sustained_windows(self):
        high = probs(fearful=0.9, neutral=0.1)
        low = probs(neutral=1.0)
        r = urgency.assess([high, low, low, high, low])
        self.assertEqual(r["level"], "Low")

    def test_pipeline_timeline_level_matches_short_clip_cap(self):
        high = probs(fearful=0.9, neutral=0.1)
        fake_features = {"pitchVariationSemitones": None, "speakingRateProxy": None,
                         "pauseCount": None, "pauseRatio": None, "voicedSeconds": 0.0,
                         "validated": False}
        with mock.patch.object(pipeline, "analyse_window", return_value=(high, None)), \
             mock.patch.object(audio_utils, "measure_features", return_value=fake_features):
            one = pipeline.analyse_samples(mock.Mock(), np.zeros(config.SAMPLE_RATE * 3, dtype=np.float32))
        self.assertEqual(one["urgency"], config.SHORT_CLIP_MAX_LEVEL)
        self.assertEqual(one["timeline"][0]["level"], config.SHORT_CLIP_MAX_LEVEL)

        with mock.patch.object(pipeline, "analyse_window", return_value=(high, None)), \
             mock.patch.object(audio_utils, "measure_features", return_value=fake_features):
            three = pipeline.analyse_samples(mock.Mock(), np.zeros(config.SAMPLE_RATE * 8, dtype=np.float32))
        # 8 s audio => windows starting at 0, 2 and 4 s (4s, 4s, 4s)
        self.assertEqual(len(three["timeline"]), config.SUSTAIN_WINDOWS)
        self.assertEqual([w["level"] for w in three["timeline"]],
                         [config.SHORT_CLIP_MAX_LEVEL] * (config.SUSTAIN_WINDOWS - 1) + ["High"])
        self.assertEqual(three["urgency"], "High")


def sample_case(case_id="SERA-2026-ABCDEF", urgency="High", dominant="fea",
                label="Fearful", source="Uploaded", duration=8.0):
    return {
        "caseId": case_id, "source": source, "duration": duration,
        "dominant": dominant, "dominantLabel": label, "topGuess": dominant,
        "confidence": 84, "uncertain": False, "urgency": urgency,
        "urgencyScore": 72, "urgencyExplanation": "Sustained fear. Not evidence of guilt.",
        "action": config.ACTIONS[urgency], "basis": "the highest-urgency part of the call",
        "scores": {"ang": 1, "fea": 84, "sad": 9, "dis": 0, "sur": 0, "hap": 0,
                   "neu": 4, "oth": 1, "unk": 1},
        "distress": {"score": 93}, "features": {"validated": False},
        "indicators": ["Combined distress score: 93 / 100"],
        "model": "test-model", "windowsAnalysed": 3, "windowsSkippedSilent": 0,
    }


class Database(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_db = config.DB_PATH
        config.DB_PATH = os.path.join(self._tmp.name, "sera-test.sqlite3")
        database.init_db()
        self.officer_id = database.create_user("officer1", "secretpass1",
                                               display_name="Officer One", role="officer")
        self.supervisor_id = database.create_user("sup1", "secretpass2", role="supervisor")

    def tearDown(self):
        config.DB_PATH = self._old_db
        self._tmp.cleanup()

    def test_password_hashing_and_authentication(self):
        stored = database.hash_password("secretpass1")
        self.assertTrue(stored.startswith("pbkdf2_sha256$"))
        self.assertNotEqual(stored, database.hash_password("secretpass1"))  # random salt
        self.assertTrue(database.verify_password("secretpass1", stored))
        self.assertFalse(database.verify_password("wrongpass", stored))
        user = database.authenticate("officer1", "secretpass1")
        self.assertEqual(user["role"], "officer")
        self.assertNotIn("password_hash", user)
        self.assertIsNone(database.authenticate("officer1", "wrongpass"))
        actions = [e["action"] for e in database.list_audit(10)]
        self.assertIn("login", actions)
        self.assertIn("login_failed", actions)

    def test_user_validation(self):
        with self.assertRaises(ValueError):
            database.create_user("officer1", "anotherpass")
        with self.assertRaises(ValueError):
            database.create_user("ab", "anotherpass")
        with self.assertRaises(ValueError):
            database.create_user("newuser", "short")
        with self.assertRaises(ValueError):
            database.create_user("newuser", "longenough", role="root")
        database.set_password("officer1", "newsecret123")
        self.assertIsNone(database.authenticate("officer1", "secretpass1"))
        self.assertIsNotNone(database.authenticate("officer1", "newsecret123"))

    def test_consent_is_recorded_and_audited(self):
        self.assertIsNone(database.latest_consent(self.officer_id))
        database.record_consent(self.officer_id, "live_recording")
        self.assertIsNotNone(database.latest_consent(self.officer_id))
        with self.assertRaises(ValueError):
            database.record_consent(self.officer_id, "other_context")
        events = database.list_audit(20)
        self.assertEqual(events[0]["action"], "consent_given")
        self.assertEqual(events[0]["userId"], self.officer_id)

    def test_case_validation_save_and_retrieve(self):
        payload = sample_case()
        self.assertEqual(database.save_case(self.officer_id, payload), {"ok": True, "caseId": payload["caseId"]})
        with self.assertRaises(ValueError):
            database.save_case(self.officer_id, payload)
        for bad in ({"caseId": "bad-id"}, dict(payload, caseId="SERA-2026-123456", urgency="Urgent"),
                    dict(payload, caseId="SERA-2026-123456", dominant="bogus"),
                    dict(payload, caseId="SERA-2026-123456", scores={"fea": 1})):
            with self.assertRaises(ValueError):
                database.save_case(self.officer_id, bad)
        case = database.get_case(payload["caseId"])
        self.assertEqual(case["effectiveUrgency"], "High")
        self.assertEqual(case["reviews"], [])
        self.assertEqual(case["createdBy"]["username"], "officer1")
        listed = database.list_cases()
        self.assertEqual([c["caseId"] for c in listed], [payload["caseId"]])

    def test_review_confirm_and_override_are_logged(self):
        payload = sample_case(urgency="Medium")
        database.save_case(self.officer_id, payload)
        with self.assertRaises(ValueError):
            database.save_review(self.officer_id, payload["caseId"], "confirm", None, "")
        with self.assertRaises(ValueError):
            database.save_review(self.officer_id, payload["caseId"], "override", "Medium", "same")
        confirm = database.save_review(self.officer_id, payload["caseId"], "confirm", None, "Agree with triage")
        self.assertEqual(confirm["urgencyFrom"], "Medium")
        self.assertEqual(confirm["urgencyTo"], "Medium")
        override = database.save_review(self.supervisor_id, payload["caseId"], "override", "High", "Caller escalated")
        self.assertEqual(override["urgencyFrom"], "Medium")
        self.assertEqual(override["urgencyTo"], "High")
        case = database.get_case(payload["caseId"])
        self.assertEqual(case["urgency"], "Medium")               # model output unchanged
        self.assertEqual(case["effectiveUrgency"], "High")        # human decision wins
        self.assertEqual(case["latestReview"]["decision"], "override")
        self.assertEqual(len(case["reviews"]), 2)
        self.assertEqual(case["reviews"][0]["user"]["username"], "sup1")
        events = database.list_audit(20)
        actions = [e["action"] for e in events]
        self.assertIn("review_confirm", actions)
        self.assertIn("review_override", actions)
        override_event = events[0]
        self.assertEqual(override_event["action"], "review_override")
        self.assertEqual(override_event["detail"]["from"], "Medium")
        self.assertEqual(override_event["detail"]["to"], "High")
        with self.assertRaises(LookupError):
            database.save_review(self.officer_id, "SERA-2026-FFFFFF", "confirm", None, "missing")

    def test_dashboard_reflects_effective_urgency_and_reviews(self):
        low = sample_case(case_id="SERA-2026-AAAAAA", urgency="Low", dominant="neu", label="Neutral")
        high = sample_case(case_id="SERA-2026-BBBBBB", urgency="High", dominant="fea")
        database.save_case(self.officer_id, low)
        database.save_case(self.officer_id, high)
        stats = database.dashboard_stats()
        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["high"], 1)
        self.assertEqual(stats["pendingReview"], 2)
        self.assertEqual(stats["reviewed"], 0)
        self.assertEqual(stats["emotionDistribution"], {"neu": 1, "fea": 1})
        self.assertEqual(len(stats["daily"]), 7)
        database.save_review(self.officer_id, high["caseId"], "override", "Low", "No acute distress")
        stats = database.dashboard_stats()
        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["high"], 0)
        self.assertEqual(stats["reviewed"], 1)
        self.assertEqual(stats["pendingReview"], 1)
        self.assertEqual(stats["overrides"], 1)
        recent = {r["caseId"]: r for r in stats["recent"]}
        self.assertEqual(recent[high["caseId"]]["effectiveUrgency"], "Low")
        self.assertEqual(recent[high["caseId"]]["urgency"], "High")


try:
    import flask  # noqa: F401
    import app as backend_app
    HAS_FLASK = True
except Exception:  # Flask not installed in the minimal test environment
    backend_app = None
    HAS_FLASK = False


@unittest.skipUnless(HAS_FLASK, "Flask is not installed; API tests skipped")
class Api(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_db = config.DB_PATH
        config.DB_PATH = os.path.join(self._tmp.name, "sera-api.sqlite3")
        database.init_db()
        database.create_user("admin1", "secretpass1", role="admin")
        database.create_user("off1", "secretpass2", role="officer")
        self.client = backend_app.app.test_client()

    def tearDown(self):
        config.DB_PATH = self._old_db
        self._tmp.cleanup()

    def _login(self, username, password):
        res = self.client.post("/api/login", json={"username": username, "password": password})
        self.assertEqual(res.status_code, 200)
        return res.get_json()["csrf"]

    def test_login_required_and_api_flow(self):
        self.assertEqual(self.client.post("/api/login", json={"username": "off1", "password": "bad"}).status_code, 401)
        self.assertEqual(self.client.get("/api/cases").status_code, 401)
        self.assertEqual(self.client.post("/analyse").status_code, 401)
        csrf = self._login("off1", "secretpass2")
        me = self.client.get("/api/me").get_json()
        self.assertEqual(me["user"]["username"], "off1")
        self.assertEqual(me["csrf"], csrf)
        # CSRF token is mandatory for state-changing calls.
        self.assertEqual(self.client.post("/api/consent", json={"context": "live_recording"}).status_code, 403)
        h = {"X-CSRF-Token": csrf}
        self.assertEqual(self.client.post("/api/consent", json={"context": "live_recording"}, headers=h).status_code, 201)
        payload = sample_case()
        saved = self.client.post("/api/cases", json=payload, headers=h)
        self.assertEqual(saved.status_code, 201)
        self.assertEqual(self.client.post("/api/cases", json=payload, headers=h).status_code, 409)
        listed = self.client.get("/api/cases").get_json()["cases"]
        self.assertEqual(listed[0]["caseId"], payload["caseId"])
        review = self.client.post("/api/cases/%s/review" % payload["caseId"],
                                  json={"decision": "override", "urgency": "Low", "note": "Checked"},
                                  headers=h)
        self.assertEqual(review.status_code, 201)
        case = self.client.get("/api/cases/%s" % payload["caseId"]).get_json()["case"]
        self.assertEqual(case["effectiveUrgency"], "Low")
        dash = self.client.get("/api/dashboard").get_json()
        self.assertEqual(dash["total"], 1)
        self.assertEqual(dash["overrides"], 1)
        # Officers cannot read the audit log; admins can.
        self.assertEqual(self.client.get("/api/audit").status_code, 403)
        csrf_admin = self._login("admin1", "secretpass1")
        events = self.client.get("/api/audit").get_json()["events"]
        self.assertTrue(any(e["action"] == "review_override" for e in events))
        self.assertEqual(self.client.post("/api/logout", headers={"X-CSRF-Token": csrf_admin}).status_code, 200)
        self.assertEqual(self.client.get("/api/me").status_code, 401)


if __name__ == "__main__":
    unittest.main()
