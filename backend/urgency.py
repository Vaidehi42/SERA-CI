"""
Urgency scoring (0-100). Pure Python, no model needed, so it is unit-testable.

How it works
1. Per window: risk = 100 * sum(weight[emotion] * probability[emotion]).
2. Sustained: for each window, take the MEDIAN risk of the last SUSTAIN_WINDOWS
   windows ending at that window (causal: never uses future windows).
3. Level: High / Medium / Low from the thresholds in config.py. Until
   SUSTAIN_WINDOWS windows exist, a High level is capped at SHORT_CLIP_MAX_LEVEL.
All weights and thresholds are in config.py. They are NOT tuned on real call data.
"""
import statistics

import config

LEVELS = ["Low", "Medium", "High"]


def window_risk(probs):
    return 100.0 * sum(config.URGENCY_WEIGHTS.get(k, 0.0) * v for k, v in probs.items())


def level_for(score):
    if score >= config.HIGH_THRESHOLD:
        return "High"
    if score >= config.MEDIUM_THRESHOLD:
        return "Medium"
    return "Low"


def sustained_series(risks):
    """Causal rolling median of the last SUSTAIN_WINDOWS risks for each position."""
    out = []
    n = config.SUSTAIN_WINDOWS
    for i in range(len(risks)):
        chunk = risks[max(0, i - n + 1): i + 1]
        out.append(statistics.median(chunk))
    return out


def capped_level(score, windows_observed):
    """Urgency level for a sustained score, capped until enough windows confirm it."""
    level = level_for(score)
    if windows_observed < config.SUSTAIN_WINDOWS and LEVELS.index(level) > LEVELS.index(config.SHORT_CLIP_MAX_LEVEL):
        return config.SHORT_CLIP_MAX_LEVEL
    return level


def _top_contributors(window_probs_list):
    """Average weighted contribution per emotion across the given windows."""
    if not window_probs_list:
        return []
    totals = {}
    for probs in window_probs_list:
        for k, v in probs.items():
            w = config.URGENCY_WEIGHTS.get(k, 0.0)
            if w > 0:
                totals[k] = totals.get(k, 0.0) + w * v
    n = len(window_probs_list)
    ranked = sorted(((k, 100.0 * v / n) for k, v in totals.items()), key=lambda t: t[1], reverse=True)
    return [(k, round(v)) for k, v in ranked if v >= 5]


def assess(window_probs_list):
    """
    window_probs_list: list of {emotion: probability} for the analysed (non-silent) windows, in time order.
    Returns dict: score, level, sustained (list), peakIndex, explanation.
    """
    if not window_probs_list:
        return {"score": 0, "level": "Low", "sustained": [], "peakIndex": None,
                "explanation": "No speech was detected in the audio, so no urgency could be estimated."}

    risks = [window_risk(p) for p in window_probs_list]
    sustained = sustained_series(risks)
    n = config.SUSTAIN_WINDOWS
    # Once n windows exist, score from confirmed (non-warm-up) positions only, so a
    # single spike in the first windows cannot set the call's level.
    candidates = range(n - 1, len(sustained)) if len(risks) >= n else range(len(sustained))
    peak_idx = max(candidates, key=lambda i: sustained[i])
    score = round(sustained[peak_idx])
    level = capped_level(score, peak_idx + 1)

    capped = level != level_for(score)
    lo = max(0, peak_idx - n + 1)
    contrib = _top_contributors(window_probs_list[lo: peak_idx + 1])
    if contrib:
        names = ", ".join("%s (~%d%%)" % (k, v) for k, v in contrib[:3])
        driver = "Signals of %s around the highest-scoring part of the audio." % names
    else:
        driver = "Fear, anger and sadness signals were low throughout."

    if capped:
        why = ("Very short audio (%d window%s), so a sustained pattern cannot be confirmed. Level limited to %s."
               % (len(risks), "" if len(risks) == 1 else "s", config.SHORT_CLIP_MAX_LEVEL))
    elif level == "High":
        why = ("The rolling median over the last %d windows reached High, so this is not a single moment."
               % n)
    elif level == "Medium":
        why = "A moderate fear/anger/sadness signal was present over several windows."
    else:
        why = "No sustained fear, anger or sadness pattern was found."

    return {
        "score": int(score),
        "level": level,
        "sustained": [round(s, 1) for s in sustained],
        "peakIndex": peak_idx,
        "explanation": "%s %s This is an indicative triage signal, not evidence of intent, honesty or guilt." % (why, driver),
    }
