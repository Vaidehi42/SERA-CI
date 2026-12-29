"""
Analysis pipeline: samples -> windows -> emotion probabilities -> urgency -> result dict.

Used by both the upload endpoint (/analyse) and the live WebSocket stream, so
the two paths give consistent results.
"""
import datetime
import secrets

import numpy as np

import audio_utils
import config
import transcription
import urgency
from emotion_model import CANONICAL, SHORT

# Emotions shown as bars/radar in the UI (other/unknown are returned but not charted).
DISPLAY = ["angry", "fearful", "sad", "disgusted", "surprised", "happy", "neutral"]
NAMES = {k: k.capitalize() for k in CANONICAL}


def pct_scores(probs):
    """{canonical: prob} -> {short_code: integer percent}."""
    return {SHORT[k]: int(round(probs.get(k, 0.0) * 100)) for k in CANONICAL}


def distress_score(probs):
    """Combined score 0-100. The model has no 'distress' class; this is fear + sadness probability."""
    return int(round(100 * sum(probs.get(k, 0.0) for k in config.DISTRESS_COMPONENTS)))


def top_of(probs):
    k = max(probs, key=probs.get)
    return k, probs[k]


def analyse_window(model, window_samples):
    """Return (probs, None) or (None, 'silent')."""
    if audio_utils.is_silent(window_samples):
        return None, "silent"
    # pad very short last windows to MIN so the model always gets enough context
    return model.predict(window_samples), None


def keyword_cue_for_clip(samples, voiced):
    """Supplementary ASR keyword cue for an uploaded/recorded clip (never raises)."""
    if not config.TRANSCRIPTION_ENABLED:
        return transcription.unavailable_cue("disabled", enabled=False)
    if not voiced or samples is None or len(samples) == 0:
        return transcription.unavailable_cue("no_speech", enabled=True)
    if audio_utils.is_silent(samples):
        return transcription.unavailable_cue("no_speech", enabled=True)
    return transcription.transcribe_window(samples)


def analyse_samples(model, samples, source="Uploaded"):
    """Full-call analysis in sliding windows. `samples` is float32 mono 16 kHz."""
    sr = config.SAMPLE_RATE
    duration = len(samples) / sr
    windows = audio_utils.make_windows(len(samples))

    timeline = []
    voiced_probs = []        # probs of analysed windows, in order
    voiced_positions = []    # index into timeline for each analysed window
    for i, (s, e) in enumerate(windows):
        probs, skip = analyse_window(model, samples[s:e])
        entry = {"index": i, "start": round(s / sr, 2), "end": round(e / sr, 2)}
        if skip:
            entry.update({"skipped": True, "reason": "silence"})
        else:
            top, conf = top_of(probs)
            entry.update({
                "skipped": False,
                "top": SHORT[top],
                "topLabel": NAMES[top],
                "topConfidence": int(round(conf * 100)),
                "uncertain": conf < config.UNCERTAIN_CONFIDENCE,
                "scores": pct_scores(probs),
                "distress": distress_score(probs),
                "risk": round(urgency.window_risk(probs), 1),
            })
            voiced_probs.append(probs)
            voiced_positions.append(len(timeline))
        timeline.append(entry)

    assessment = urgency.assess(voiced_probs)
    for k, pos in enumerate(voiced_positions):
        sus = assessment["sustained"][k]
        timeline[pos]["sustained"] = sus
        timeline[pos]["level"] = urgency.capped_level(sus, k + 1)

    if not voiced_probs:
        return _empty_result(source, duration, timeline, assessment)

    # Independent, supplementary signal: transcription + keyword cue. This is
    # not combined into urgencyScore and failures never affect the acoustic result.
    keyword_cue = keyword_cue_for_clip(samples, voiced=True)

    # Representative span: the windows that drove the urgency score (or the whole call if Low).
    if assessment["level"] != "Low":
        hi = assessment["peakIndex"]
        lo = max(0, hi - config.SUSTAIN_WINDOWS + 1)
        span = voiced_probs[lo: max(hi + 1, config.SUSTAIN_WINDOWS)]
        span_note = "the highest-urgency part of the call"
    else:
        span = voiced_probs
        span_note = "the whole call"
    mean_probs = {k: float(np.mean([p[k] for p in span])) for k in CANONICAL}
    top, conf = top_of(mean_probs)
    uncertain = conf < config.UNCERTAIN_CONFIDENCE

    peak_timeline_pos = voiced_positions[assessment["peakIndex"]]
    features = audio_utils.measure_features(samples)

    return {
        "caseId": new_case_id(),
        "createdAt": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source": source,
        "duration": round(duration, 1),
        "dominant": "unc" if uncertain else SHORT[top],
        "dominantLabel": "Uncertain" if uncertain else NAMES[top],
        "topGuess": SHORT[top],
        "uncertain": uncertain,
        "confidence": int(round(conf * 100)),
        "scores": pct_scores(mean_probs),
        "basis": span_note,
        "urgency": assessment["level"],
        "urgencyScore": assessment["score"],
        "urgencyExplanation": assessment["explanation"],
        "action": config.ACTIONS[assessment["level"]],
        "peakWindow": peak_timeline_pos,
        "timeline": timeline,
        "windowsAnalysed": len(voiced_probs),
        "windowsSkippedSilent": len(windows) - len(voiced_probs),
        "distress": {
            "score": distress_score(mean_probs),
            "label": "Combined distress score (fear + sadness probability)",
            "note": "The model has no 'distress' class. This is a derived score, not a detected state.",
        },
        "features": features,
        "indicators": build_indicators(mean_probs, features, uncertain, keyword_cue),
        "keywordCue": keyword_cue,
        "model": config.MODEL_ID,
        "limitations": LIMITATIONS,
    }


def _empty_result(source, duration, timeline, assessment):
    no_speech_cue = transcription.unavailable_cue(
        "no_speech", enabled=config.TRANSCRIPTION_ENABLED)
    return {
        "caseId": new_case_id(),
        "createdAt": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source": source, "duration": round(duration, 1),
        "dominant": "unc", "dominantLabel": "No speech detected", "topGuess": None,
        "uncertain": True, "confidence": 0,
        "scores": {SHORT[k]: 0 for k in CANONICAL},
        "basis": "no speech", "urgency": "Low", "urgencyScore": 0,
        "urgencyExplanation": assessment["explanation"], "action": config.ACTIONS["Low"],
        "peakWindow": None, "timeline": timeline, "windowsAnalysed": 0,
        "windowsSkippedSilent": len(timeline),
        "distress": {"score": 0, "label": "Combined distress score (fear + sadness probability)",
                     "note": "No speech detected."},
        "features": audio_utils.measure_features(np.zeros(1, dtype=np.float32)),
        "indicators": ["No speech was detected, so nothing could be analysed."],
        "keywordCue": no_speech_cue,
        "model": config.MODEL_ID, "limitations": LIMITATIONS,
    }


LIMITATIONS = ("Indicative signals only; not evidence of intent, honesty or guilt. "
               "Validated only on small public acted/read speech sets (English and small "
               "Hindi/Urdu/Marathi/Indian-English checks), not on real calls: accuracy on "
               "Hindi, Marathi, Indian accents and phone-quality audio is unknown, and some "
               "neutral Marathi read clips produced false alarms. The optional keyword cue "
               "is experimental and unvalidated and comes from automatic speech recognition "
               "and a word list (separate from the acoustic urgency score); ASR can "
               "mis-transcribe Hindi/Marathi or choose the wrong language/script, and a word "
               "list cannot understand context, so a 'No' keyword cue does not mean the call "
               "is safe. The cue is not proven ineffective either; a real test needs clips "
               "labelled for actual distress language present.")


def keyword_indicator(cue):
    """One plain-language line describing the separate keyword cue (for persistence)."""
    if not cue or not cue.get("enabled"):
        return ("Keyword-based concern (separate from acoustic urgency): not assessed "
                "(transcription disabled).")
    if not cue.get("available"):
        return ("Keyword-based concern (separate from acoustic urgency): not assessed "
                "(%s)." % (cue.get("error") or "transcription unavailable"))
    if cue.get("concern"):
        terms = ", ".join(cue.get("matches") or [])[:160]
        return ("Keyword-based concern (separate from acoustic urgency): Yes - matched: %s. "
                "ASR transcript may contain errors; supplementary signal only." % terms)
    return ("Keyword-based concern (separate from acoustic urgency): No distress keywords "
            "matched in the ASR transcript. A 'No' result does not mean the call is safe.")


def build_indicators(mean_probs, features, uncertain, keyword_cue=None):
    """Plain-language lines. Everything here is either a model probability or a measured value."""
    out = []
    if uncertain:
        out.append("Model confidence is low: the emotion estimate is uncertain.")
    out.append("Combined distress score (fear + sadness model probability, not a model class): %d / 100"
               % distress_score(mean_probs))
    if features.get("pitchVariationSemitones") is not None:
        out.append("Measured pitch variation: %.2f semitones (std-dev). Not validated as a nervousness indicator."
                   % features["pitchVariationSemitones"])
        out.append("Measured speaking-rate proxy: %.1f energy peaks per second of speech. Not validated."
                   % features["speakingRateProxy"])
        out.append("Measured pauses: %d pause(s) of 0.4 s or longer, %d%% of the speech span. Not validated."
                   % (features["pauseCount"], round(100 * features["pauseRatio"])))
    else:
        out.append("Not enough clear speech to measure pitch variation, speaking rate or pauses.")
    if keyword_cue is not None:
        out.append(keyword_indicator(keyword_cue))
    return out


def new_case_id():
    return "SERA-%d-%s" % (datetime.date.today().year, secrets.token_hex(3).upper())
