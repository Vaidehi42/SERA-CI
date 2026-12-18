"""
Unit tests for the parts that do NOT need the model or ffmpeg:
label mapping, windowing, silence gating, WAV parsing, urgency scoring.

Run:  python -m unittest test_core -v
Model/ffmpeg end-to-end check:  python smoke_test.py  (needs the server running)
"""
import io
import unittest
import wave

import numpy as np

import audio_utils
import config
import emotion_model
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


if __name__ == "__main__":
    unittest.main()
