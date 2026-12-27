"""
Unit tests for the parts that do NOT need the model or ffmpeg:
label mapping, windowing, silence gating, WAV parsing, urgency scoring.

Run from the project root:  python -m unittest discover -s tests -p "test_core.py" -v
Model/ffmpeg end-to-end check:  python tests/smoke_test.py  (needs the server running)
"""
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
import wave
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "evaluation"))

import numpy as np

import audio_utils
import backup as backup_tool
import config
import database
import emotion_model
import exporting
import pipeline
import rate_limit
import transcription
import urgency
import validate_urgency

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


class LoginRateLimiterTests(unittest.TestCase):
    class Clock:
        def __init__(self):
            self.t = 1000.0

        def __call__(self):
            return self.t

    def setUp(self):
        self.clock = self.Clock()
        self.limiter = rate_limit.LoginRateLimiter(
            max_failures=3, window_seconds=60, lockout_seconds=120,
            max_ip_failures=5, clock=self.clock)

    def test_username_lockout_and_expiry(self):
        self.assertEqual(self.limiter.retry_after("alice", "10.0.0.1"), 0)
        for _ in range(2):
            self.limiter.record_failure("alice", "10.0.0.1")
        self.assertEqual(self.limiter.retry_after("alice", "10.0.0.1"), 0)
        self.limiter.record_failure("alice", "10.0.0.1")       # 3rd failure
        self.assertEqual(self.limiter.retry_after("alice", "10.0.0.1"), 120)
        # Username matching is case-insensitive and trimmed.
        self.assertEqual(self.limiter.retry_after("  ALICE ", "10.0.0.2"), 120)
        # Another username on another IP is unaffected.
        self.assertEqual(self.limiter.retry_after("bob", "10.0.0.2"), 0)
        self.clock.t += 119
        self.assertEqual(self.limiter.retry_after("alice", "10.0.0.1"), 1)
        self.clock.t += 1
        self.assertEqual(self.limiter.retry_after("alice", "10.0.0.1"), 0)
        # After expiry the failure count starts fresh: one failure does not re-lock.
        self.limiter.record_failure("alice", "10.0.0.1")
        self.assertEqual(self.limiter.retry_after("alice", "10.0.0.1"), 0)

    def test_old_failures_outside_window_do_not_accumulate(self):
        self.limiter.record_failure("alice", "10.0.0.1")
        self.limiter.record_failure("alice", "10.0.0.1")
        self.clock.t += 61
        self.limiter.record_failure("alice", "10.0.0.1")
        self.assertEqual(self.limiter.retry_after("alice", "10.0.0.1"), 0)

    def test_success_clears_username_but_not_ip_history(self):
        for _ in range(2):
            self.limiter.record_failure("alice", "10.0.0.1")
        self.limiter.record_success("alice", "10.0.0.1")
        for _ in range(2):
            self.limiter.record_failure("alice", "10.0.0.1")
        self.assertEqual(self.limiter.retry_after("alice", "10.0.0.1"), 0)

        # IP failures span usernames and survive another user's successful login.
        for user in ("u1", "u2", "u3"):
            self.limiter.record_failure(user, "10.0.0.9")
        self.limiter.record_success("u4", "10.0.0.9")
        self.assertEqual(self.limiter.retry_after("u1", "10.0.0.9"), 0)  # u1 had 1 failure
        self.assertEqual(self.limiter.retry_after("u5", "10.0.0.9"), 0)  # IP has 3/5
        self.limiter.record_failure("u5", "10.0.0.9")
        self.limiter.record_failure("u6", "10.0.0.9")
        self.assertEqual(self.limiter.retry_after("u5", "10.0.0.9"), 120)
        self.assertEqual(self.limiter.retry_after("fresh", "10.0.0.9"), 120)

    def test_zero_disables_limit(self):
        limiter = rate_limit.LoginRateLimiter(
            max_failures=0, window_seconds=60, lockout_seconds=120,
            max_ip_failures=0, clock=self.clock)
        for i in range(50):
            limiter.record_failure("alice", "10.0.0.1")
        self.assertEqual(limiter.retry_after("alice", "10.0.0.1"), 0)


class ExportingTests(unittest.TestCase):
    def test_csv_formula_injection_is_neutralised(self):
        for raw in ("=1+1", "=cmd|' /C calc'!A0", "+SUM(A1)", "-2+3", "@SUM(A1)",
                    "\t=1", "  =1"):
            self.assertEqual(exporting.csv_safe(raw), "'" + raw)
        self.assertEqual(exporting.csv_safe("normal note"), "normal note")
        self.assertEqual(exporting.csv_safe(42), 42)
        self.assertEqual(exporting.csv_safe(False), "false")
        self.assertEqual(exporting.csv_safe(None), "")

    def test_cases_csv_has_bom_columns_and_escaped_cells(self):
        csv_text = exporting.cases_csv([{
            "caseId": "SERA-2026-ABCDEF", "createdAt": "2026-01-02T03:04:05+00:00",
            "createdBy": "off1", "createdByName": "Officer One", "source": "Uploaded",
            "durationSeconds": 8.0, "dominant": "fea", "dominantLabel": "Fearful",
            "confidence": 80, "uncertain": False, "model": "test-model",
            "modelUrgency": "High", "urgencyScore": 70, "effectiveUrgency": "Low",
            "action": "Escalate", "reviewDecision": "override", "reviewedBy": "sup1",
            "reviewedAt": "2026-01-02T04:00:00+00:00",
            "reviewNote": "=HYPERLINK(\"http://example.invalid\",\"click\")\nsecond line",
        }])
        self.assertTrue(csv_text.startswith("\ufeff"))
        rows = list(__import__("csv").reader(io.StringIO(csv_text.lstrip("\ufeff"))))
        self.assertEqual(rows[0], exporting.CSV_COLUMNS)
        self.assertEqual(len(rows), 2)
        row = dict(zip(rows[0], rows[1]))
        self.assertEqual(row["caseId"], "SERA-2026-ABCDEF")
        self.assertEqual(row["uncertain"], "false")
        self.assertEqual(row["effectiveUrgency"], "Low")
        self.assertEqual(row["modelUrgency"], "High")
        self.assertTrue(row["reviewNote"].startswith("'=HYPERLINK"))
        self.assertNotIn("audio", row)

    def test_case_report_markdown_contains_review_and_no_audio(self):
        case = sample_case(urgency="Medium")
        case["reviews"] = [{
            "decision": "override", "urgencyFrom": "Medium", "urgencyTo": "High",
            "note": "Caller escalated\nsecond line", "createdAt": "2026-01-02T04:00:00+00:00",
            "user": {"username": "sup1", "displayName": "Supervisor"},
        }]
        case["effectiveUrgency"] = "High"
        md = exporting.case_report_markdown(case, generated_at="2026-01-02T05:00:00+00:00")
        self.assertIn(case["caseId"], md)
        self.assertIn("High (human override)", md)
        self.assertIn("Supervisor", md)
        self.assertIn("> Caller escalated", md)
        self.assertIn("> second line", md)
        self.assertIn("not evidence of intent", md.lower())
        self.assertIn("Audio is not stored", md)


class ValidationMetrics(unittest.TestCase):
    def _rec(self, dataset="AI4Bharat Rasa", label="angry", quality="acted",
             expected="elevated", score=60, capped=False, windows=5,
             top="ang", uncertain=False, urgency="High"):
        return {"dataset": dataset, "file": "clip.wav", "language": "hi", "speaker": "s",
                "label": label, "label_quality": quality, "expected": expected,
                "urgencyScore": score, "capped": capped, "windowsAnalysed": windows,
                "topGuess": top, "uncertain": uncertain, "urgency": urgency,
                "dominantLabel": "Fearful", "confidence": 80, "scores": {},
                "distress": 10, "urgencyExplanation": "x", "duration": 8.0,
                "windowsSkippedSilent": 0,
                "timeline": [{"start": 0.0, "end": 4.0, "skipped": False, "top": "fear",
                              "topConfidence": 80, "risk": 70.0, "sustained": 70.0,
                              "level": "High"}]}

    def test_level_at_matches_cap_and_custom_thresholds(self):
        self.assertEqual(validate_urgency.level_at(29, False, 30, 55), "Low")
        self.assertEqual(validate_urgency.level_at(30, False, 30, 55), "Medium")
        self.assertEqual(validate_urgency.level_at(55, False, 30, 55), "High")
        self.assertEqual(validate_urgency.level_at(70, True, 30, 55), "Medium")
        self.assertEqual(validate_urgency.level_at(40, True, 30, 55), "Medium")
        self.assertEqual(validate_urgency.level_at(10, True, 30, 55), "Low")
        self.assertEqual(validate_urgency.level_at(40, False, 35, 70), "Medium")
        self.assertEqual(validate_urgency.level_at(69, False, 35, 70), "Medium")
        self.assertEqual(validate_urgency.level_at(70, False, 35, 70), "High")

    def test_binary_metrics_recall_specificity_and_long_only_sweep(self):
        records = [
            self._rec(expected="elevated", score=60, capped=False, windows=5),
            self._rec(expected="elevated", score=70, capped=True, windows=2),   # short -> Medium
            self._rec(expected="low", score=20, capped=False, windows=5),
            self._rec(expected="low", score=60, capped=False, windows=5),       # false High
            self._rec(expected="mixed", score=90, windows=9),
        ]
        met = validate_urgency.binary_metrics(records, medium=30, high=55)
        self.assertEqual((met["n"], met["tp"], met["fp"], met["tn"], met["fn"]), (4, 2, 1, 1, 0))
        self.assertAlmostEqual(met["sensitivity"], 1.0)
        self.assertAlmostEqual(met["specificity"], 0.5)
        self.assertAlmostEqual(met["precision"], 2 / 3)
        self.assertAlmostEqual(met["balancedAccuracy"], 0.75)
        long_only = validate_urgency.binary_metrics(records, medium=30, high=55,
                                                    need_long_for_high=True)
        self.assertEqual(long_only["n"], 3)          # short clip excluded
        self.assertEqual(long_only["highTp"], 1)
        self.assertEqual(long_only["highFn"], 0)
        self.assertEqual(long_only["highFp"], 1)
        self.assertAlmostEqual(long_only["highRecall"], 1.0)
        self.assertAlmostEqual(long_only["falseHighRate"], 1 / 3)

    def test_emotion_metrics_top1_confusion_and_uncertainty(self):
        records = [
            self._rec(label="angry", top="ang", uncertain=False),
            self._rec(label="angry", top="fea", uncertain=True),
            self._rec(label="happy", top="hap", uncertain=False),
            self._rec(label="neutral", quality="read_neutral", top="neu"),  # ignored
        ]
        em = validate_urgency.emotion_metrics(records)
        self.assertEqual(em["n"], 3)
        self.assertEqual(em["correct"], 2)
        self.assertAlmostEqual(em["accuracy"], 2 / 3)
        self.assertEqual(em["uncertain"], 1)
        self.assertEqual(em["nonUncertain"], 2)
        self.assertAlmostEqual(em["nonUncertainAccuracy"], 1.0)
        self.assertEqual(em["confusion"]["angry"]["angry"], 1)
        self.assertEqual(em["confusion"]["angry"]["fearful"], 1)
        self.assertAlmostEqual(em["balancedAccuracy"], (0.5 + 1.0) / 2)  # only labels present

    def test_recommend_medium_picks_best_balanced_accuracy_on_acted_only(self):
        records = [
            self._rec(expected="elevated", score=40),
            self._rec(expected="elevated", score=40),
            self._rec(expected="low", score=32, label="happy", top="hap", urgency="Medium"),
            self._rec(expected="low", score=32, label="happy", top="hap", urgency="Medium"),
            # Weak/non-acted records must not influence the recommendation.
            self._rec(dataset="Vaani", quality="audiobook", expected="low", score=99),
        ]
        best, met = validate_urgency.recommend_medium(records, [30, 35, 40])
        self.assertEqual(best, 35)
        self.assertAlmostEqual(met["balancedAccuracy"], 1.0)

    def test_refresh_levels_recomputes_urgency_and_timeline_at_current_thresholds(self):
        rec = self._rec(score=40, capped=False, windows=5, urgency="High")
        rec["timeline"] = [
            {"start": 0.0, "end": 4.0, "skipped": False, "sustained": 70.0, "level": "High"},
            {"start": 2.0, "end": 6.0, "skipped": False, "sustained": 70.0, "level": "High"},
        ]
        with mock.patch.object(config, "MEDIUM_THRESHOLD", 50), \
             mock.patch.object(config, "HIGH_THRESHOLD", 70):
            validate_urgency.refresh_levels([rec])
        self.assertEqual(rec["urgency"], "Low")
        self.assertEqual([w["level"] for w in rec["timeline"]],
                         [config.SHORT_CLIP_MAX_LEVEL, config.SHORT_CLIP_MAX_LEVEL])

    def test_report_renders_sections(self):
        records = [self._rec(), self._rec(expected="low", label="happy", top="hap",
                                          score=10, urgency="Low")]
        records[1]["uncertain"] = True
        records[1]["confidence"] = 20
        report = validate_urgency.build_report(records, [], "evaluation/data/manifest.csv",
                                               "2026-01-02")
        self.assertIn("# Validation on Hindi / Marathi / Indian English speech", report)
        self.assertIn("No real cybercrime calls were used", report)
        self.assertIn("Threshold sensitivity", report)
        self.assertIn("Limitations", report)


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


class TranscriptionKeywordCue(unittest.TestCase):
    def test_normalise_and_match_hindi_marathi_romanised(self):
        self.assertEqual(transcription.normalise_text("  \u092e\u0926\u0926, \u0915\u0930\u094b!  "), "\u092e\u0926\u0926 \u0915\u0930\u094b")
        self.assertTrue(transcription.match_keywords("\u092e\u0926\u0926 \u0915\u0930\u094b, \u092e\u0941\u091d\u0947 \u092c\u091a\u093e\u0913"))
        self.assertTrue(transcription.match_keywords("\u0915\u0943\u092a\u092f\u093e \u092e\u0926\u0924 \u0915\u0930\u093e, \u092e\u0932\u093e \u0935\u093e\u091a\u0935\u093e"))
        self.assertTrue(transcription.match_keywords("Please help me, police ko bulao"))
        self.assertEqual(transcription.match_keywords(""), [])
        self.assertEqual(transcription.match_keywords("the weather is nice today"), [])

    def test_word_boundaries_prevent_partial_false_matches(self):
        # "help" must not fire inside "helpful"; "dar" not inside "dard".
        self.assertEqual(transcription.match_keywords("a helpful and wonderful day"), [])
        self.assertEqual(transcription.match_keywords("dard ho raha hai"), [])

    def test_cue_is_separate_yes_no_with_categories(self):
        yes = transcription.cue_from_text("\u092e\u0941\u091d\u0947 \u092e\u0926\u0926 \u091a\u093e\u0939\u093f\u090f, \u0916\u0924\u0930\u093e \u0939\u0948")
        self.assertTrue(yes["available"])
        self.assertTrue(yes["concern"])
        self.assertEqual(yes["label"], "Yes")
        self.assertIn("help_pleading", yes["categories"])
        self.assertIn("fear_panic", yes["categories"])
        no = transcription.cue_from_text("weather report for tomorrow")
        self.assertFalse(no["concern"])
        self.assertEqual(no["label"], "No")
        self.assertTrue(no["note"])

    def test_disabled_transcriber_returns_unavailable_without_loading(self):
        tr = transcription.Transcriber(enabled=False)
        cue = tr.transcribe(np.ones(8000, dtype=np.float32))
        self.assertFalse(cue["enabled"])
        self.assertFalse(cue["available"])
        self.assertEqual(cue["label"], "Not assessed")
        self.assertEqual(cue["reason"], "disabled")
        self.assertFalse(tr.loaded)

    def test_transcription_failure_is_contained(self):
        class Boom:
            enabled = True
            def transcribe(self, samples):
                raise RuntimeError("model exploded")
        cue = transcription.transcribe_window(np.ones(8000, dtype=np.float32), Boom())
        self.assertFalse(cue["available"])
        self.assertIn("RuntimeError", cue["error"])

    def test_model_unavailable_is_graceful(self):
        tr = transcription.Transcriber(enabled=True, model_name="not/a-real-model")
        with mock.patch("transformers.WhisperProcessor.from_pretrained",
                        side_effect=OSError("not cached")) as loader, \
             mock.patch("transformers.WhisperForConditionalGeneration.from_pretrained",
                        side_effect=OSError("not cached")):
            cue = tr.transcribe(np.ones(16000, dtype=np.float32))
        self.assertTrue(loader.called)
        self.assertFalse(cue["available"])
        self.assertEqual(cue["reason"], "model_unavailable")
        self.assertIn("unavailable", cue["error"].lower())

    def test_live_queue_bounds_pending_and_delivers_cue(self):
        import threading
        done = threading.Event()
        seen = []

        class Fake:
            enabled = True
            def transcribe(self, samples):
                if len(seen) >= 0:
                    return transcription.cue_from_text("help me")
                return transcription.unavailable_cue("error")

        def callback(sid, seq, cue):
            seen.append((sid, seq, cue))
            done.set()

        q = transcription.LiveTranscriptionQueue(callback, max_pending=1, transcriber=Fake())
        for seq in range(5):
            q.submit("sid", seq, np.ones(160, dtype=np.float32))
        self.assertTrue(done.wait(2.0))
        self.assertTrue(seen)
        self.assertLessEqual(q.max_pending, 1)
        self.assertLessEqual(q.submitted, 5)
        self.assertGreaterEqual(q.dropped + q.completed, 1)
        self.assertTrue(all(cue["concern"] for _, _, cue in seen))

    def test_pipeline_exposes_keyword_cue_without_changing_urgency(self):
        high = probs(fearful=0.9, neutral=0.1)
        fake_features = {"pitchVariationSemitones": None, "speakingRateProxy": None,
                         "pauseCount": None, "pauseRatio": None, "voicedSeconds": 0.0,
                         "validated": False}
        audio = np.zeros(config.SAMPLE_RATE * 8, dtype=np.float32)
        cue = transcription.cue_from_text("please help me")
        with mock.patch.object(pipeline, "analyse_window", return_value=(high, None)), \
             mock.patch.object(audio_utils, "measure_features", return_value=fake_features), \
             mock.patch.object(pipeline, "keyword_cue_for_clip", return_value=cue):
            with_cue = pipeline.analyse_samples(mock.Mock(), audio)
        with mock.patch.object(pipeline, "analyse_window", return_value=(high, None)), \
             mock.patch.object(audio_utils, "measure_features", return_value=fake_features), \
             mock.patch.object(pipeline, "keyword_cue_for_clip",
                               return_value=transcription.unavailable_cue("disabled", enabled=False)):
            without_cue = pipeline.analyse_samples(mock.Mock(), audio)
        self.assertEqual(with_cue["keywordCue"]["concern"], True)
        self.assertEqual(without_cue["keywordCue"]["available"], False)
        # The separate cue must never alter the acoustic urgency decision/score.
        self.assertEqual(with_cue["urgency"], without_cue["urgency"])
        self.assertEqual(with_cue["urgencyScore"], without_cue["urgencyScore"])
        self.assertTrue(any("Keyword-based concern" in line for line in with_cue["indicators"]))
        # Disabled/no-voice path still returns a schema-complete keywordCue.
        self.assertIn("keywordCue", pipeline._empty_result(
            "Uploaded", 0.1, [], urgency.assess([])))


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

    def test_account_management_helpers_and_audit(self):
        with self.assertRaises(ValueError):
            database.create_user("newuser", "longenough", role="root")

        # Self-service password change verifies the current password and audits both outcomes.
        with self.assertRaises(PermissionError):
            database.change_password(self.officer_id, "wrongpass", "newsecret123")
        self.assertEqual(database.list_audit(5)[0]["action"], "password_change_failed")
        with self.assertRaises(ValueError):
            database.change_password(self.officer_id, "secretpass1", "short")
        database.change_password(self.officer_id, "secretpass1", "newsecret123")
        event = database.list_audit(5)[0]
        self.assertEqual((event["action"], event["userId"]), ("password_changed", self.officer_id))
        self.assertEqual(event["detail"], {"self": True})
        self.assertIsNone(database.authenticate("officer1", "secretpass1"))
        self.assertIsNotNone(database.authenticate("officer1", "newsecret123"))

        # Admin reset attributes the audit event to the acting supervisor/admin.
        database.set_password("officer1", "adminset123", actor_id=self.supervisor_id,
                              action="password_reset")
        event = database.list_audit(5)[0]
        self.assertEqual((event["action"], event["userId"]), ("password_reset", self.supervisor_id))
        self.assertEqual(event["detail"]["username"], "officer1")
        self.assertEqual(event["detail"]["targetUserId"], self.officer_id)
        self.assertIsNone(database.authenticate("officer1", "newsecret123"))
        self.assertIsNotNone(database.authenticate("officer1", "adminset123"))

        # Creating a user for an actor records who created it.
        uid = database.create_user("newbie", "longenough", display_name="New Bie",
                                   role="officer", actor_id=self.supervisor_id)
        event = database.list_audit(5)[0]
        self.assertEqual((event["action"], event["userId"]), ("user_created", self.supervisor_id))
        self.assertEqual(event["detail"], {"username": "newbie", "role": "officer"})
        self.assertEqual(uid, database.get_user_by_id(uid)["id"])

    def test_deactivate_and_reactivate_user(self):
        res = database.set_user_active("officer1", False, actor_id=self.supervisor_id)
        self.assertEqual((res["isActive"], res["changed"]), (False, True))
        event = database.list_audit(5)[0]
        self.assertEqual((event["action"], event["userId"]),
                         ("user_deactivated", self.supervisor_id))
        self.assertEqual(event["detail"]["username"], "officer1")
        self.assertIsNone(database.get_user_by_id(self.officer_id))
        self.assertIsNone(database.authenticate("officer1", "secretpass1"))

        # Case-insensitive lookup; reactivating makes the account usable again.
        res = database.set_user_active("OFFICER1", True, actor_id=self.supervisor_id)
        self.assertEqual((res["isActive"], res["changed"]), (True, True))
        self.assertEqual(database.list_audit(5)[0]["action"], "user_reactivated")
        self.assertIsNotNone(database.authenticate("officer1", "secretpass1"))

        # No duplicate audit event when the state is already unchanged.
        before = len(database.list_audit(100))
        res = database.set_user_active("officer1", True, actor_id=self.supervisor_id)
        self.assertEqual((res["isActive"], res["changed"]), (True, False))
        self.assertEqual(len(database.list_audit(100)), before)
        with self.assertRaises(ValueError):
            database.set_user_active("missing-user", False)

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

    def test_audit_filters_by_user_action_and_date(self):
        database.audit_event(self.officer_id, "case_saved", case_id="SERA-2026-A1B2C3",
                             detail={"source": "Uploaded"})
        database.audit_event(self.supervisor_id, "review_override", case_id="SERA-2026-A1B2C3",
                             detail={"from": "Medium", "to": "High", "note": "priority"})
        with database.db_conn() as conn:
            conn.execute("UPDATE audit_log SET ts = ?", ("2020-01-01T00:00:00+00:00",))
            conn.execute("UPDATE audit_log SET ts = ? WHERE action = ?",
                         ("2022-05-15T23:59:59+00:00", "case_saved"))
            conn.execute("UPDATE audit_log SET ts = ? WHERE action = ?",
                         ("2022-06-01T00:00:00+00:00", "review_override"))

        officer_events = database.list_audit(100, username="OFFICER1")
        self.assertEqual(officer_events[0]["action"], "case_saved")
        self.assertTrue(all(e["username"] == "officer1" for e in officer_events))
        self.assertEqual(database.count_audit(username="officer1"), len(officer_events))

        saved = database.list_audit(100, action="case_saved")
        self.assertEqual([e["action"] for e in saved], ["case_saved"])
        self.assertEqual(saved[0]["caseId"], "SERA-2026-A1B2C3")
        self.assertEqual(database.count_audit(action="case_saved"), 1)

        # Dates are inclusive whole UTC days.
        day = database.list_audit(100, date_from="2022-05-15", date_to="2022-05-15")
        self.assertEqual([e["action"] for e in day], ["case_saved"])
        self.assertEqual(database.count_audit(date_from="2022-05-15", date_to="2022-05-15"), 1)
        june = database.list_audit(100, date_from="2022-05-16")
        self.assertEqual([e["action"] for e in june], ["review_override"])
        combined = database.list_audit(100, username="officer1", action="case_saved",
                                       date_from="2022-05-15", date_to="2022-05-15")
        self.assertEqual(len(combined), 1)

        options = database.audit_filter_options()
        self.assertIn("officer1", options["users"])
        self.assertIn("case_saved", options["actions"])
        self.assertIn("review_override", options["actions"])

        with self.assertRaises(ValueError):
            database.list_audit(10, date_from="2022/05/15")
        with self.assertRaises(ValueError):
            database.list_audit(10, date_from="2022-02-30")
        with self.assertRaises(ValueError):
            database.count_audit(date_from="2022-06-01", date_to="2022-05-01")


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
        self._old_limiter = backend_app.LOGIN_LIMITER
        config.DB_PATH = os.path.join(self._tmp.name, "sera-api.sqlite3")
        backend_app.LOGIN_LIMITER = rate_limit.LoginRateLimiter(
            max_failures=3, window_seconds=60, lockout_seconds=120, max_ip_failures=50)
        database.init_db()
        database.create_user("admin1", "secretpass1", role="admin")
        database.create_user("off1", "secretpass2", role="officer")
        self.client = backend_app.app.test_client()

    def tearDown(self):
        backend_app.LOGIN_LIMITER = self._old_limiter
        config.DB_PATH = self._old_db
        self._tmp.cleanup()

    def _login(self, username, password):
        res = self.client.post("/api/login", json={"username": username, "password": password})
        self.assertEqual(res.status_code, 200)
        return res.get_json()["csrf"]

    def test_public_config_and_health_expose_transcription_toggle(self):
        cfg = self.client.get("/config").get_json()
        self.assertIn("transcriptionEnabled", cfg)
        health = self.client.get("/health").get_json()
        self.assertIn("transcription", health)
        self.assertIn("enabled", health["transcription"])
        self.assertIn("available", health["transcription"])

    def test_socketio_handlers_do_not_spawn_a_thread_per_event(self):
        # Regression guard for the live-performance memory growth: each event should
        # run on its connection's reader thread, not a new thread per audio window.
        self.assertIs(backend_app.socketio.server.async_handlers, False)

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

    def test_login_rate_limit_blocks_and_audits(self):
        for _ in range(3):
            res = self.client.post("/api/login", json={"username": "off1", "password": "wrong"})
            self.assertEqual(res.status_code, 401)
        # Even the correct password is refused while locked out.
        locked = self.client.post("/api/login", json={"username": "off1", "password": "secretpass2"})
        self.assertEqual(locked.status_code, 429)
        self.assertEqual(locked.headers.get("Retry-After"), "120")
        body = locked.get_json()
        self.assertEqual(body["retryAfter"], 120)
        self.assertIn("Too many failed sign-in attempts", body["error"])
        # A different username from the same IP is still allowed (separate username bucket).
        self.assertEqual(self.client.post("/api/login",
                                         json={"username": "admin1", "password": "wrong"}).status_code, 401)
        csrf = self._login("admin1", "secretpass1")
        events = self.client.get("/api/audit", headers={"X-CSRF-Token": csrf}).get_json()["events"]
        self.assertTrue(any(e["action"] == "login_blocked" and e["detail"].get("retryAfter") == 120
                            for e in events))
        self.assertEqual(self.client.post("/api/logout", headers={"X-CSRF-Token": csrf}).status_code, 200)

    def test_successful_login_resets_username_failures(self):
        for _ in range(2):
            self.assertEqual(self.client.post("/api/login",
                                              json={"username": "off1", "password": "wrong"}).status_code, 401)
        self._login("off1", "secretpass2")
        for _ in range(2):
            self.assertEqual(self.client.post("/api/login",
                                              json={"username": "off1", "password": "wrong"}).status_code, 401)
        # Two post-success failures must not trigger a 3-failure lockout.
        self.assertEqual(self.client.post("/api/login",
                                          json={"username": "off1", "password": "secretpass2"}).status_code, 200)

    def test_export_csv_report_and_audit(self):
        self.assertEqual(self.client.get("/api/cases/export.csv").status_code, 401)
        csrf = self._login("off1", "secretpass2")
        h = {"X-CSRF-Token": csrf}
        payload = sample_case(case_id="SERA-2026-A1B2C3", urgency="High")
        self.assertEqual(self.client.post("/api/cases", json=payload, headers=h).status_code, 201)
        review = self.client.post(
            "/api/cases/%s/review" % payload["caseId"],
            json={"decision": "override", "urgency": "Low",
                  "note": "=cmd|' /C calc'!A0\nReviewed by phone"}, headers=h)
        self.assertEqual(review.status_code, 201)

        res = self.client.get("/api/cases/export.csv")
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.content_type.startswith("text/csv"))
        self.assertIn("attachment", res.headers.get("Content-Disposition", ""))
        self.assertIn("sera-cases-", res.headers.get("Content-Disposition", ""))
        text = res.get_data().decode("utf-8")
        self.assertTrue(text.startswith("\ufeff"))
        import csv as _csv
        rows = list(_csv.reader(io.StringIO(text.lstrip("\ufeff"))))
        self.assertEqual(rows[0], exporting.CSV_COLUMNS)
        row = dict(zip(rows[0], rows[1]))
        self.assertEqual(row["caseId"], payload["caseId"])
        self.assertEqual(row["modelUrgency"], "High")
        self.assertEqual(row["effectiveUrgency"], "Low")
        self.assertEqual(row["reviewDecision"], "override")
        self.assertEqual(row["reviewedBy"], "off1")
        self.assertTrue(row["reviewNote"].startswith("'=cmd"))
        self.assertIn("Reviewed by phone", row["reviewNote"])
        self.assertEqual(row["uncertain"], "false")

        report = self.client.get("/api/cases/%s/report.md" % payload["caseId"])
        self.assertEqual(report.status_code, 200)
        self.assertTrue(report.content_type.startswith("text/markdown"))
        self.assertIn("SERA-2026-A1B2C3-report.md", report.headers.get("Content-Disposition", ""))
        md = report.get_data().decode("utf-8")
        self.assertIn("SERA-2026-A1B2C3", md)
        self.assertIn("Low (human override)", md)
        self.assertIn("=cmd|' /C calc'!A0", md)
        self.assertIn("not evidence", md.lower())
        self.assertEqual(self.client.get("/api/cases/SERA-2026-NOPE00/report.md").status_code, 404)

        self._login("admin1", "secretpass1")
        actions = [e["action"] for e in self.client.get("/api/audit").get_json()["events"]]
        self.assertIn("cases_exported", actions)
        self.assertIn("case_exported", actions)

    def test_change_own_password_requires_current_password(self):
        csrf = self._login("off1", "secretpass2")
        h = {"X-CSRF-Token": csrf}
        self.assertEqual(self.client.post("/api/me/password",
                                          json={"currentPassword": "secretpass2",
                                                "newPassword": "newsecret123"}).status_code, 403)
        self.assertEqual(self.client.post("/api/me/password",
                                          json={"currentPassword": "wrong", "newPassword": "newsecret123"},
                                          headers=h).status_code, 400)
        # A wrong current password must not end the session.
        self.assertEqual(self.client.get("/api/me").status_code, 200)
        self.assertEqual(self.client.post("/api/me/password",
                                          json={"currentPassword": "secretpass2", "newPassword": "short"},
                                          headers=h).status_code, 400)
        res = self.client.post("/api/me/password",
                               json={"currentPassword": "secretpass2", "newPassword": "newsecret123"},
                               headers=h)
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.get_json()["ok"])
        self.assertEqual(self.client.get("/api/me").status_code, 200)

        # Old password no longer works; the new one does.
        other = backend_app.app.test_client()
        self.assertEqual(other.post("/api/login",
                                    json={"username": "off1", "password": "secretpass2"}).status_code, 401)
        self.assertEqual(other.post("/api/login",
                                    json={"username": "off1", "password": "newsecret123"}).status_code, 200)

        self._login("admin1", "secretpass1")
        events = self.client.get("/api/audit").get_json()["events"]
        actions = [e["action"] for e in events]
        self.assertIn("password_change_failed", actions)
        self.assertIn("password_changed", actions)
        changed = next(e for e in events if e["action"] == "password_changed")
        self.assertEqual(changed["username"], "off1")
        self.assertEqual(changed["detail"], {"self": True})

    def test_user_management_permissions_and_actions(self):
        self.assertEqual(self.client.get("/api/users").status_code, 401)
        csrf_off = self._login("off1", "secretpass2")
        h_off = {"X-CSRF-Token": csrf_off}
        self.assertEqual(self.client.get("/api/users").status_code, 403)
        self.assertEqual(self.client.post("/api/users",
                                          json={"username": "blocked", "displayName": "Blocked",
                                                "role": "officer", "password": "longenough"},
                                          headers=h_off).status_code, 403)
        self.assertEqual(self.client.post("/api/users/admin1/status", json={"active": False},
                                          headers=h_off).status_code, 403)
        self.assertEqual(self.client.post("/api/users/admin1/password",
                                          json={"newPassword": "longenough"},
                                          headers=h_off).status_code, 403)

        csrf = self._login("admin1", "secretpass1")
        h = {"X-CSRF-Token": csrf}
        users = self.client.get("/api/users").get_json()["users"]
        self.assertEqual({u["username"] for u in users}, {"admin1", "off1"})
        self.assertTrue(all("password_hash" not in u for u in users))
        self.assertTrue(all("display_name" in u and "is_active" in u for u in users))

        # Validation errors reuse the same database rules as manage.py.
        for bad in (
            {"username": "x", "displayName": "X", "role": "officer", "password": "longenough"},
            {"username": "validname", "displayName": "Valid", "role": "superuser", "password": "longenough"},
            {"username": "validname", "displayName": "Valid", "role": "officer", "password": "short"},
            {"username": "off1", "displayName": "Dup", "role": "officer", "password": "longenough"},
        ):
            self.assertEqual(self.client.post("/api/users", json=bad, headers=h).status_code, 400)

        created = self.client.post("/api/users", json={
            "username": "new_officer", "displayName": "New Officer",
            "role": "officer", "password": "newpass123"}, headers=h)
        self.assertEqual(created.status_code, 201)
        new_id = created.get_json()["id"]
        created_sup = self.client.post("/api/users", json={
            "username": "sup2", "displayName": "Supervisor Two",
            "role": "supervisor", "password": "suppass123"}, headers=h)
        self.assertEqual(created_sup.status_code, 201)

        # New accounts can sign in immediately; supervisors can view user management
        # but cannot escalate privileges or alter admin accounts.
        sup_client = backend_app.app.test_client()
        sup_csrf = sup_client.post("/api/login", json={
            "username": "sup2", "password": "suppass123"}).get_json()["csrf"]
        sup_h = {"X-CSRF-Token": sup_csrf}
        self.assertEqual(sup_client.get("/api/users").status_code, 200)
        self.assertEqual(sup_client.post("/api/users", json={
            "username": "supmadeadmin", "displayName": "Nope",
            "role": "admin", "password": "longenough"}, headers=sup_h).status_code, 403)
        self.assertEqual(sup_client.post("/api/users/admin1/status",
                                          json={"active": False}, headers=sup_h).status_code, 403)
        self.assertEqual(sup_client.post("/api/users/admin1/password",
                                          json={"newPassword": "hijacked123"},
                                          headers=sup_h).status_code, 403)
        self.assertEqual(sup_client.post("/api/users", json={
            "username": "sup_made_officer", "displayName": "Officer Made",
            "role": "officer", "password": "longenough"}, headers=sup_h).status_code, 201)
        worker = backend_app.app.test_client()
        self.assertEqual(worker.post("/api/login", json={
            "username": "new_officer", "password": "newpass123"}).status_code, 200)

        # Deactivate locks out login and existing sessions; reactivate restores access.
        self.assertEqual(self.client.post("/api/users/new_officer/status",
                                          json={"active": "no"}, headers=h).status_code, 400)
        res = self.client.post("/api/users/new_officer/status",
                               json={"active": False}, headers=h)
        self.assertEqual(res.status_code, 200)
        self.assertFalse(res.get_json()["user"]["isActive"])
        self.assertEqual(worker.get("/api/me").status_code, 401)
        self.assertEqual(backend_app.app.test_client().post("/api/login", json={
            "username": "new_officer", "password": "newpass123"}).status_code, 401)
        res = self.client.post("/api/users/new_officer/status",
                               json={"active": True}, headers=h)
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.get_json()["user"]["isActive"])
        self.assertEqual(backend_app.app.test_client().post("/api/login", json={
            "username": "new_officer", "password": "newpass123"}).status_code, 200)

        # Self-deactivation is refused; own password reset uses the self-service endpoint.
        self.assertEqual(self.client.post("/api/users/admin1/status",
                                          json={"active": False}, headers=h).status_code, 400)
        self.assertEqual(self.client.post("/api/users/admin1/password",
                                          json={"newPassword": "resetpass123"},
                                          headers=h).status_code, 400)
        self.assertEqual(self.client.post("/api/users/new_officer/password",
                                          json={"newPassword": "short"}, headers=h).status_code, 400)
        self.assertEqual(self.client.post("/api/users/missing-user/password",
                                          json={"newPassword": "resetpass123"},
                                          headers=h).status_code, 400)

        reset = self.client.post("/api/users/new_officer/password",
                                 json={"newPassword": "resetpass123"}, headers=h)
        self.assertEqual(reset.status_code, 200)
        self.assertEqual(backend_app.app.test_client().post("/api/login", json={
            "username": "new_officer", "password": "newpass123"}).status_code, 401)
        self.assertEqual(backend_app.app.test_client().post("/api/login", json={
            "username": "new_officer", "password": "resetpass123"}).status_code, 200)

        self._login("admin1", "secretpass1")
        events = self.client.get("/api/audit").get_json()["events"]
        actions = [e["action"] for e in events]
        for action in ("user_created", "user_deactivated", "user_reactivated", "password_reset"):
            self.assertIn(action, actions)
        reset_event = next(e for e in events if e["action"] == "password_reset")
        self.assertEqual(reset_event["username"], "admin1")
        self.assertEqual(reset_event["detail"]["username"], "new_officer")
        self.assertEqual(reset_event["detail"]["targetUserId"], new_id)
        created_event = next(e for e in events
                             if e["action"] == "user_created"
                             and e["detail"].get("username") == "new_officer")
        self.assertEqual(created_event["username"], "admin1")
        deactivated = next(e for e in events if e["action"] == "user_deactivated")
        self.assertEqual(deactivated["username"], "admin1")
        self.assertEqual(deactivated["detail"]["username"], "new_officer")

    def test_safe_session_cookie_settings(self):
        self.assertTrue(backend_app.app.config["SESSION_COOKIE_HTTPONLY"])
        self.assertEqual(backend_app.app.config["SESSION_COOKIE_SAMESITE"], "Lax")
        self.assertEqual(backend_app.app.config["SESSION_COOKIE_SECURE"], config.COOKIE_SECURE)
        old = backend_app.app.config["SESSION_COOKIE_SECURE"]
        backend_app.app.config["SESSION_COOKIE_SECURE"] = True
        try:
            res = self.client.post("/api/login", json={"username": "off1", "password": "secretpass2"})
            self.assertEqual(res.status_code, 200)
            cookie = res.headers.get("Set-Cookie", "")
            self.assertIn("HttpOnly", cookie)
            self.assertIn("Secure", cookie)
            self.assertIn("SameSite=Lax", cookie)
        finally:
            backend_app.app.config["SESSION_COOKIE_SECURE"] = old

    def test_audit_log_filters_and_validation(self):
        self._login("admin1", "secretpass1")
        off = database.get_user_by_username("off1")
        adm = database.get_user_by_username("admin1")
        database.audit_event(off["id"], "case_saved", case_id="SERA-2026-A1B2C3",
                             detail={"source": "Uploaded"})
        database.audit_event(adm["id"], "review_override", case_id="SERA-2026-A1B2C3",
                             detail={"from": "Medium", "to": "High", "note": "checked"})
        with database.db_conn() as conn:
            conn.execute("UPDATE audit_log SET ts = ?", ("2020-01-01T00:00:00+00:00",))
            conn.execute("UPDATE audit_log SET ts = ? WHERE action = ?",
                         ("2022-05-15T12:00:00+00:00", "case_saved"))
            conn.execute("UPDATE audit_log SET ts = ? WHERE action = ?",
                         ("2022-06-01T08:00:00+00:00", "review_override"))

        res = self.client.get("/api/audit?user=off1")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["events"])
        self.assertTrue(all(e["username"] == "off1" for e in data["events"]))
        self.assertEqual(data["total"], len(data["events"]))
        self.assertEqual(data["filters"]["user"], "off1")
        self.assertIn("off1", data["options"]["users"])
        self.assertIn("case_saved", data["options"]["actions"])

        data = self.client.get(
            "/api/audit?action=case_saved&from=2022-05-15&to=2022-05-15").get_json()
        self.assertEqual([e["action"] for e in data["events"]], ["case_saved"])
        self.assertEqual(data["total"], 1)
        self.assertEqual(data["filters"], {"user": "", "action": "case_saved",
                                           "from": "2022-05-15", "to": "2022-05-15"})

        data = self.client.get(
            "/api/audit?user=admin1&action=review_override&from=2022-06-01&to=2022-06-02"
        ).get_json()
        self.assertEqual([e["action"] for e in data["events"]], ["review_override"])

        data = self.client.get("/api/audit?limit=1").get_json()
        self.assertEqual(len(data["events"]), 1)
        self.assertGreater(data["total"], 1)
        self.assertEqual(data["limit"], 1)

        self.assertEqual(self.client.get("/api/audit?from=2022/05/15").status_code, 400)
        self.assertEqual(self.client.get("/api/audit?to=not-a-date").status_code, 400)
        self.assertEqual(self.client.get("/api/audit?from=2022-06-02&to=2022-06-01").status_code, 400)

    def test_trusted_proxy_headers_when_enabled(self):
        import subprocess
        backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
        env = os.environ.copy()
        env.update({
            "SERA_TRUST_PROXY": "1",
            "SERA_SECRET_KEY": "test-secret",
            "SERA_DATA_DIR": self._tmp.name,
            "SERA_DB": os.path.join(self._tmp.name, "proxy-test.sqlite3"),
        })
        code = (
            "import json; import app; from flask import request; "
            "app.app.add_url_rule('/_probe', 'probe', lambda: json.dumps({"
            "'remote': request.remote_addr, 'secure': request.is_secure, 'host': request.host})); "
            "c = app.app.test_client(); "
            "r = c.get('/_probe', headers={'X-Forwarded-For': '203.0.113.9', "
            "'X-Forwarded-Proto': 'https', 'X-Forwarded-Host': 'sera.example.org'}); "
            "print(r.get_data(as_text=True))"
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=backend_dir, env=env,
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        probe = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(probe["remote"], "203.0.113.9")
        self.assertTrue(probe["secure"])
        self.assertEqual(probe["host"], "sera.example.org")


class BackupTools(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_db = config.DB_PATH
        config.DB_PATH = os.path.join(self._tmp.name, "sera-backup.sqlite3")
        database.init_db()
        self.user_id = database.create_user("officer1", "secretpass1")
        self.case1 = sample_case(case_id="SERA-2026-AAAAAA", urgency="Low",
                                 dominant="neu", label="Neutral")
        database.save_case(self.user_id, self.case1)

    def tearDown(self):
        config.DB_PATH = self._old_db
        self._tmp.cleanup()

    def test_backup_and_restore_roundtrip(self):
        old_data_dir = config.DATA_DIR
        config.DATA_DIR = os.path.join(self._tmp.name, "data")
        try:
            made = backup_tool.backup_database()
        finally:
            config.DATA_DIR = old_data_dir
        backup_path = made["path"]
        self.assertTrue(os.path.isfile(backup_path))
        self.assertEqual(os.path.dirname(backup_path),
                         os.path.join(self._tmp.name, "data", "backups"))
        self.assertGreater(made["bytes"], 0)
        backup_tool.verify_database(backup_path)
        with self.assertRaises(FileExistsError):
            backup_tool.backup_database(out_path=backup_path)

        case2 = sample_case(case_id="SERA-2026-CCCCCC", urgency="Low",
                            dominant="neu", label="Neutral")
        database.save_case(self.user_id, case2)
        self.assertIsNotNone(database.get_case(case2["caseId"]))

        with self.assertRaises(PermissionError):
            backup_tool.restore_database(backup_path, config.DB_PATH)
        self.assertIsNotNone(database.get_case(case2["caseId"]))

        restored = backup_tool.restore_database(backup_path, config.DB_PATH, yes=True)
        self.assertEqual(restored["path"], os.path.abspath(config.DB_PATH))
        self.assertTrue(restored["safetyBackup"] and os.path.isfile(restored["safetyBackup"]))
        self.assertIsNotNone(database.get_case(self.case1["caseId"]))
        self.assertIsNone(database.get_case(case2["caseId"]))
        conn = sqlite3.connect(restored["safetyBackup"])
        try:
            row = conn.execute("SELECT 1 FROM cases WHERE id = ?", (case2["caseId"],)).fetchone()
            self.assertIsNotNone(row)
        finally:
            conn.close()

    def test_backup_validation_and_cli(self):
        missing = os.path.join(self._tmp.name, "missing.sqlite3")
        with self.assertRaises(FileNotFoundError):
            backup_tool.backup_database(missing)

        bad = os.path.join(self._tmp.name, "not-a-db.sqlite3")
        with open(bad, "w", encoding="utf-8") as f:
            f.write("not a database")
        with self.assertRaises(ValueError):
            backup_tool.verify_database(bad)
        with self.assertRaises(ValueError):
            backup_tool.restore_database(bad, config.DB_PATH, yes=True)

        empty = os.path.join(self._tmp.name, "empty.sqlite3")
        conn = sqlite3.connect(empty)
        try:
            conn.execute("CREATE TABLE unrelated (id INTEGER)")
            conn.commit()
        finally:
            conn.close()
        with self.assertRaises(ValueError):
            backup_tool.restore_database(empty, config.DB_PATH, yes=True)
        with self.assertRaises(ValueError):
            backup_tool.restore_database(config.DB_PATH, config.DB_PATH, yes=True)

        out = os.path.join(self._tmp.name, "cli-backup.sqlite3")
        with mock.patch("sys.stdout", new=io.StringIO()):
            self.assertEqual(backup_tool.main(["backup", "--db", config.DB_PATH, "--out", out]), 0)
        self.assertTrue(os.path.isfile(out))
        target = os.path.join(self._tmp.name, "restored.sqlite3")
        with mock.patch("sys.stdout", new=io.StringIO()):
            self.assertEqual(
                backup_tool.main(["restore", out, "--db", target, "--yes"]), 0)
        backup_tool.verify_database(target)
        with mock.patch("sys.stderr", new=io.StringIO()):
            self.assertEqual(backup_tool.main(["restore", out, "--db", target]), 1)
        with mock.patch("sys.stderr", new=io.StringIO()):
            self.assertEqual(
                backup_tool.main(["backup", "--db", missing, "--out", out + "-2"]), 1)


if __name__ == "__main__":
    unittest.main()
