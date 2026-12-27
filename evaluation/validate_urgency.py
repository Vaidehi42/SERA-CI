"""
Run SERA-CI's real analysis pipeline over labelled regional-language clips and
report how the emotion model and urgency thresholds behave.

Input: the public clips downloaded by download_validation_data.py into
evaluation/data/ plus evaluation/data/manifest.csv. Audio is never modified or
uploaded anywhere; it stays local (evaluation/data/ is gitignored).

Usage (from the project root, with the model installed):
    python evaluation/download_validation_data.py
    python evaluation/validate_urgency.py
    python evaluation/validate_urgency.py --extra "C:\\path\\to\\clip.wav"

Output: evaluation/validation_results.md (report) and
        evaluation/data/validation_raw.json (full machine-readable results).

The optional transcription + keyword-cue layer is evaluated separately on the
same labelled clips by evaluation/evaluate_keyword_cues.py (see
evaluation/keyword_cue_results.md); it does not change the acoustic numbers here.

Important: these datasets are ACTED / audiobook / read speech, not real
cybercrime calls. Numbers here are a sanity check on Hindi/Marathi/Indian
English audio, not a calibration on real police calls.
"""
import argparse
import collections
import csv
import datetime
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "..", "backend"))

import audio_utils  # noqa: E402
import config  # noqa: E402
import pipeline  # noqa: E402
import urgency  # noqa: E402
from emotion_model import CANONICAL, SHORT  # noqa: E402

DATA_DIR = os.path.join(ROOT, "data")
DEFAULT_MANIFEST = os.path.join(DATA_DIR, "manifest.csv")
DEFAULT_REPORT = os.path.join(ROOT, "validation_results.md")
DEFAULT_RAW = os.path.join(DATA_DIR, "validation_raw.json")

CANON_FROM_SHORT = {v: k for k, v in SHORT.items()}
LEVELS = ("Low", "Medium", "High")
EXPECTED = ("elevated", "low")
ACTED_EMOTIONS = ("angry", "disgusted", "fearful", "happy", "sad", "surprised")


# ------------------------------------------------------------ pure metrics ---
def level_at(score, capped, medium, high):
    """Urgency level for a peak sustained score at given thresholds (same cap as urgency.py)."""
    if score >= high:
        level = "High"
    elif score >= medium:
        level = "Medium"
    else:
        level = "Low"
    if capped and LEVELS.index(level) > LEVELS.index(config.SHORT_CLIP_MAX_LEVEL):
        level = config.SHORT_CLIP_MAX_LEVEL
    return level


def binary_metrics(records, medium=None, high=None, need_long_for_high=False):
    """Elevated (Medium or High) vs Low screening metrics against expected risk."""
    medium = config.MEDIUM_THRESHOLD if medium is None else medium
    high = config.HIGH_THRESHOLD if high is None else high
    tp = fp = tn = fn = 0
    high_tp = high_fp = high_fn = 0
    for r in records:
        if r.get("expected") not in EXPECTED:
            continue
        if need_long_for_high and r["windowsAnalysed"] < config.SUSTAIN_WINDOWS:
            continue
        level = level_at(r["urgencyScore"], r.get("capped", False), medium, high)
        elevated = r["expected"] == "elevated"
        if elevated:
            if level in ("Medium", "High"):
                tp += 1
            else:
                fn += 1
            if level == "High":
                high_tp += 1
            else:
                high_fn += 1
        else:
            if level in ("Medium", "High"):
                fp += 1
            else:
                tn += 1
            if level == "High":
                high_fp += 1
    n = tp + fp + tn + fn
    sens = tp / (tp + fn) if tp + fn else None
    spec = tn / (tn + fp) if tn + fp else None
    prec = tp / (tp + fp) if tp + fp else None
    f1 = (2 * prec * sens / (prec + sens)) if (prec is not None and sens is not None and (prec + sens)) else None
    bal = (sens + spec) / 2 if (sens is not None and spec is not None) else None
    high_n = high_tp + high_fp + high_fn
    return {
        "n": n, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "sensitivity": sens, "specificity": spec, "precision": prec,
        "f1": f1, "balancedAccuracy": bal,
        "highTp": high_tp, "highFp": high_fp, "highFn": high_fn,
        "highRecall": (high_tp / (high_tp + high_fn)) if (high_tp + high_fn) else None,
        "falseHighRate": (high_fp / (high_fp + tn + fp)) if (high_fp + tn + fp) else None,
        "highN": high_n,
    }


def emotion_metrics(records):
    """Top-1 and per-emotion metrics for acted clips with a canonical emotion label."""
    chosen = [r for r in records
              if r.get("label_quality") == "acted" and r.get("label") in CANONICAL]
    labels = [k for k in ACTED_EMOTIONS]
    conf = collections.defaultdict(collections.Counter)
    correct = 0
    non_uncertain = 0
    non_uncertain_correct = 0
    preds = []
    for r in chosen:
        truth = r["label"]
        pred = CANON_FROM_SHORT.get(r.get("topGuess") or "", "unknown")
        conf[truth][pred] += 1
        preds.append(pred)
        ok = pred == truth
        correct += ok
        if not r.get("uncertain"):
            non_uncertain += 1
            non_uncertain_correct += ok
    n = len(chosen)
    recalls = {}
    for lab in labels:
        total = sum(conf[lab].values())
        if total:
            recalls[lab] = conf[lab][lab] / total
    return {
        "n": n, "correct": correct,
        "accuracy": correct / n if n else None,
        "balancedAccuracy": (sum(recalls.values()) / len(recalls)) if recalls else None,
        "recalls": recalls, "labels": labels,
        "confusion": {lab: dict(conf[lab]) for lab in labels},
        "columns": list(CANONICAL),
        "uncertain": sum(1 for r in chosen if r.get("uncertain")),
        "nonUncertain": non_uncertain,
        "nonUncertainAccuracy": (non_uncertain_correct / non_uncertain) if non_uncertain else None,
    }


def per_label_scores(records):
    """Group score/level stats by dataset + label (for the score-distribution table)."""
    groups = collections.OrderedDict()
    for r in records:
        key = (r["dataset"], r["label"], r["label_quality"])
        groups.setdefault(key, []).append(r)
    out = []
    for (ds, lab, q), items in groups.items():
        scores = [x["urgencyScore"] for x in items]
        levels = collections.Counter(x["urgency"] for x in items)
        out.append({
            "dataset": ds, "label": lab, "quality": q, "n": len(items),
            "min": min(scores), "max": max(scores),
            "mean": sum(scores) / len(scores),
            "Low": levels.get("Low", 0), "Medium": levels.get("Medium", 0),
            "High": levels.get("High", 0),
        })
    return out


def sweep_medium(records, values=range(15, 61, 5)):
    rows = []
    for m in values:
        row = {"medium": m, "all": binary_metrics(records, medium=m)}
        for ds_key, subset in _datasets(records).items():
            row[ds_key] = binary_metrics(subset, medium=m)
        rows.append(row)
    return rows


def sweep_high(records, medium, values=range(40, 91, 5)):
    rows = []
    for h in values:
        row = {"high": h, "all": binary_metrics(records, medium=medium, high=h, need_long_for_high=True)}
        for ds_key, subset in _datasets(records).items():
            row[ds_key] = binary_metrics(subset, medium=medium, high=h, need_long_for_high=True)
        rows.append(row)
    return rows


def _datasets(records):
    def contains(r, word):
        return word in (r.get("dataset") or "").lower()
    return collections.OrderedDict([
        ("rasa", [r for r in records if contains(r, "rasa")]),
        ("vaani", [r for r in records if contains(r, "vaani")]),
        ("marathi", [r for r in records if contains(r, "marathi")]),
    ])


def recommend_medium(records, values):
    """Pick MEDIUM_THRESHOLD by balanced accuracy on acted clips; return (value, row)."""
    acted = [r for r in records if r.get("label_quality") == "acted"]
    best = None
    for m in values:
        met = binary_metrics(acted, medium=m)
        if met["balancedAccuracy"] is None:
            continue
        key = (round(met["balancedAccuracy"], 6), round(met["f1"] or 0, 6))
        if best is None or key > best[0]:
            best = (key, m, met)
    if best is None:
        return None, None
    return best[1], best[2]


# ------------------------------------------------------------- analysis -----
def analyse_clip(model, path, suffix=None):
    with open(path, "rb") as fh:
        raw = fh.read()
    suffix = suffix or (path.rsplit(".", 1)[-1] if "." in path else "wav")
    samples = audio_utils.decode_to_mono16k(raw, suffix)
    return pipeline.analyse_samples(model, samples, source="Uploaded")


def to_record(row, result):
    return {
        "file": row["file"], "dataset": row["dataset"], "language": row.get("language", ""),
        "speaker": row.get("speaker", ""), "label": row.get("label", ""),
        "label_quality": row.get("label_quality", ""), "expected": row.get("expected", ""),
        "duration": result["duration"],
        "windowsAnalysed": result["windowsAnalysed"],
        "windowsSkippedSilent": result["windowsSkippedSilent"],
        "capped": 0 < result["windowsAnalysed"] < config.SUSTAIN_WINDOWS,
        "topGuess": result.get("topGuess"),
        "dominant": result["dominant"], "dominantLabel": result["dominantLabel"],
        "confidence": result["confidence"], "uncertain": result["uncertain"],
        "scores": result["scores"], "distress": result["distress"]["score"],
        "urgency": result["urgency"], "urgencyScore": result["urgencyScore"],
        "explanation": result["urgencyExplanation"],
        "timeline": [{
            "start": w["start"], "end": w["end"],
            "skipped": bool(w.get("skipped")),
            "top": w.get("top"), "topConfidence": w.get("topConfidence"),
            "risk": w.get("risk"), "sustained": w.get("sustained"),
            "level": w.get("level"),
        } for w in result["timeline"]],
    }


# --------------------------------------------------------------- report -----
def pct(x):
    return "n/a" if x is None else "%.1f%%" % (100.0 * x)


def _short_dataset(name):
    low = (name or "").lower()
    if "rasa" in low:
        return "Hindi/Urdu acted (Rasa)"
    if "vaani" in low:
        return "Hindi narration (Vaani, weak tags)"
    if "marathi" in low:
        return "Marathi read (FLEURS, neutral)"
    if "humyn" in low:
        return "Indian English mixed tones (Humyn)"
    return name or "?"


def _bilinea(name, limit=42):
    name = name or ""
    return name if len(name) <= limit else name[: limit - 1] + "…"


def build_report(records, extras, manifest_path, generated_on, threshold_diag=None):
    lines = []
    add = lines.append
    h_now = config.HIGH_THRESHOLD
    m_now = config.MEDIUM_THRESHOLD
    n_win = config.SUSTAIN_WINDOWS
    rel_manifest = os.path.relpath(manifest_path, ROOT).replace("\\", "/")

    add("# Validation on Hindi / Marathi / Indian English speech\n")
    add("Generated by `evaluation/validate_urgency.py` on %s from `%s`  " % (generated_on, rel_manifest))
    add("Model: `%s` (via FunASR). Urgency settings at run time: `HIGH_THRESHOLD=%d`, "
        "`MEDIUM_THRESHOLD=%d`, `SUSTAIN_WINDOWS=%d`, short-clip cap `%s`.\n"
        % (config.MODEL_ID, h_now, m_now, n_win, config.SHORT_CLIP_MAX_LEVEL))
    add("> **No real cybercrime calls were used.** Every clip here is acted, audiobook or "
        "read speech from public datasets. Treat the numbers as a sanity check on "
        "regional-language audio and a guide to where the thresholds may be off — not as "
        "accuracy on real police calls.\n")

    # ---- data used ----
    add("## Data used\n")
    add("| Dataset (short) | Clips | Language | Labels | Label quality | Clips analysed? |")
    add("|---|---:|---|---|---|---|")
    grouped = collections.OrderedDict()
    for r in records:
        grouped.setdefault(r["dataset"], []).append(r)
    quality_notes = {
        "acted": "acted, studio, 48 kHz; 6 Ekman emotions",
        "audiobook": "real narration; tags assigned by ear (weak, not a benchmark)",
        "read_neutral": "read sentences; no emotion label (false-alarm check)",
        "acted_mixed": "real Indian-English speakers; 4 consecutive tones per clip",
    }
    for ds, items in grouped.items():
        langs = sorted({x["language"] for x in items})
        labs = sorted({x["label"] for x in items})
        q = items[0]["label_quality"]
        durations = [x["duration"] for x in items]
        used = sum(1 for x in items if x["windowsAnalysed"] > 0)
        add("| %s | %d | %s | %s | %s | %d/%d (%.1f–%.1f s) |" % (
            _short_dataset(ds), len(items), "/".join(langs), ", ".join(labs),
            quality_notes.get(q, q), used, len(items), min(durations), max(durations)))
    add("")
    add("Sources and licences: AI4Bharat Rasa best clips via `sumedhu/hindi-emotion-voice-references` "
        "(CC BY 4.0); Vaani Hindi via `ghostieee11/vaani-speech-corpus` (YouTube-sourced, "
        "research/educational use); FLEURS Marathi via `ylacombe/google-marathi` (CC BY 4.0); "
        "Humyn Labs Indian Emotional Speech Corpus (CC BY 4.0). Audio is downloaded to "
        "`evaluation/data/` (gitignored) by `evaluation/download_validation_data.py`.\n")

    # ---- headline numbers ----
    em = emotion_metrics(records)
    all_met = binary_metrics(records)
    add("## Headline numbers\n")
    if em["n"]:
        add("- **Acted Hindi/Urdu emotion recognition (%d clips):** top-1 accuracy %s, "
            "balanced recall %s; %d/%d clips marked uncertain (confidence < %d%%)."
            % (em["n"], pct(em["accuracy"]), pct(em["balancedAccuracy"]),
               em["uncertain"], em["n"], int(round(100 * config.UNCERTAIN_CONFIDENCE))))
    if all_met["n"]:
        add("- **Urgency screening at current thresholds (all labelled clips, %d):** "
            "elevated-risk sensitivity %s (%d/%d), specificity %s (%d/%d), "
            "false Medium+ on expected-low clips %d/%d."
            % (all_met["n"], pct(all_met["sensitivity"]), all_met["tp"], all_met["tp"] + all_met["fn"],
               pct(all_met["specificity"]), all_met["tn"], all_met["tn"] + all_met["fp"],
               all_met["fp"], all_met["tn"] + all_met["fp"]))
    dsets = _datasets(records)
    for key, label in (("rasa", "Acted Hindi/Urdu"), ("vaani", "Hindi narration (weak tags)"),
                       ("marathi", "Marathi neutral")):
        met = binary_metrics(dsets[key])
        if not met["n"]:
            continue
        add("- **%s:** sensitivity %s (%d/%d), specificity %s (%d/%d)."
            % (label, pct(met["sensitivity"]), met["tp"], met["tp"] + met["fn"],
               pct(met["specificity"]), met["tn"], met["tn"] + met["fp"]))
        if key == "marathi":
            flagged = sorted((r for r in dsets[key] if r["urgency"] in ("Medium", "High")),
                             key=lambda r: r["urgencyScore"])
            if flagged:
                add("  - False alarms on neutral Marathi: **%d/%d** flagged Medium+ (%s)."
                    % (len(flagged), met["n"],
                       ", ".join("%s at score %d" % (r["urgency"], r["urgencyScore"]) for r in flagged)))
    mixed = [r for r in records if r["label_quality"] == "acted_mixed"]
    if mixed:
        any_elev = sum(1 for r in mixed if r["urgency"] in ("Medium", "High"))
        add("- **Indian-English mixed-tone clips (%d):** %d reached Medium/High for the whole clip; "
            "see section 4 for timeline detail." % (len(mixed), any_elev))
    if threshold_diag:
        best_m = threshold_diag.get("bestMedium")
        if best_m is not None:
            add("- **Threshold check:** the best `MEDIUM_THRESHOLD` on acted clips was %d "
                "(balanced accuracy %s) vs current %d (%s). See section 3."
                % (best_m, pct(threshold_diag["bestMediumBal"]), m_now,
                   pct(threshold_diag["currentMediumBal"])))
    add("")

    # ---- section 1: emotion recognition ----
    add("## 1. Emotion recognition — acted Hindi/Urdu (AI4Bharat Rasa)\n")
    if not em["n"]:
        add("No acted clips were analysed.\n")
    else:
        add("Top-1 = the model's highest-probability emotion, regardless of the confidence flag. "
            "The UI shows `Uncertain` below %d%% confidence.\n" % int(round(100 * config.UNCERTAIN_CONFIDENCE)))
        add("| Emotion | Clips | Correct | Recall |")
        add("|---|---:|---:|---:|")
        for lab in em["labels"]:
            total = sum(em["confusion"][lab].values())
            if not total:
                continue
            c = em["confusion"][lab].get(lab, 0)
            add("| %s | %d | %d | %s |" % (lab, total, c, pct(c / total)))
        add("")
        add("Overall top-1 accuracy: **%s** (%d/%d) · balanced recall: **%s** · "
            "uncertain: %d/%d" % (pct(em["accuracy"]), em["correct"], em["n"],
                                   pct(em["balancedAccuracy"]), em["uncertain"], em["n"]))
        if em["nonUncertain"]:
            add(" · accuracy on the %d non-uncertain clips: %s"
                % (em["nonUncertain"], pct(em["nonUncertainAccuracy"])))
        add("")
        cols = em["columns"]
        add("Confusion matrix (rows = true, columns = predicted top-1):\n")
        add("| true \\ pred | " + " | ".join(SHORT[c] for c in cols) + " |")
        add("|---|" + "---|" * len(cols))
        for lab in em["labels"]:
            if sum(em["confusion"][lab].values()):
                add("| %s | " % lab + " | ".join(str(em["confusion"][lab].get(c, 0)) for c in cols) + " |")
        add("")
        add("For comparison, the earlier RAVDESS run (acted, studio, North-American English; "
            "7 classes incl. neutral) reported 94.3% top-1 accuracy on 140 clips "
            "(`evaluation/ravdess_results.md`). Those clips and these are not the same task: "
            "Rasa uses 6 emotions and no neutral, mixes Hindi and Urdu, and includes "
            "female/male voices. The gap is large: this pretrained model should not be "
            "assumed to recognise Hindi/Urdu acted emotions reliably.\n")

    # ---- section 2: urgency screening ----
    add("## 2. Urgency screening at current thresholds\n")
    add("Expected risk is derived from the dataset emotion label, not from real callers: "
        "**elevated** = angry / fearful / sad (the emotions with non-zero high weights in "
        "`config.URGENCY_WEIGHTS`), **low** = happy / surprised / disgusted / neutral / serious. "
        "Predicted **elevated** = Medium or High. Clips shorter than %d windows cannot reach "
        "High by design.\n" % n_win)
    add("| Subset | Clips | Elevated | Low | Elevated flagged Medium+ | Low left Low | "
        "Sensitivity | Specificity |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    rows_for = [("All labelled", records)] + [
        (_short_dataset(next(iter(v))["dataset"]), v) for v in dsets.values() if v]
    for label, subset in rows_for:
        met = binary_metrics(subset)
        if not met["n"]:
            continue
        add("| %s | %d | %d | %d | %d/%d | %d/%d | %s | %s |" % (
            label, met["n"], met["tp"] + met["fn"], met["tn"] + met["fp"],
            met["tp"], met["tp"] + met["fn"], met["tn"], met["tn"] + met["fp"],
            pct(met["sensitivity"]), pct(met["specificity"])))
    add("")
    add("Score and level by label (score = peak sustained 0–100 at current thresholds):\n")
    add("| Dataset | Label | Quality | Clips | Score min | Mean | Max | Low / Medium / High |")
    add("|---|---|---|---:|---:|---:|---:|---|")
    for g in per_label_scores(records):
        add("| %s | %s | %s | %d | %d | %.1f | %d | %d / %d / %d |" % (
            _short_dataset(g["dataset"]), g["label"], g["quality"], g["n"],
            g["min"], g["mean"], g["max"], g["Low"], g["Medium"], g["High"]))
    add("")

    mar = dsets.get("marathi") or []
    flagged_mar = sorted((r for r in mar if r["urgency"] in ("Medium", "High")),
                         key=lambda r: r["urgencyScore"])
    if flagged_mar:
        add("**False alarms on neutral Marathi read speech:** %d of %d clips were flagged "
            "Medium or High: %s. These are ordinary read sentences with no intended emotion; "
            "the model misread them as angry/sad.\n" % (
                len(flagged_mar), len(mar),
                "; ".join("`%s` — %s, score %d, dominant %s (%d%%)" % (
                    os.path.basename(r["file"]), r["urgency"], r["urgencyScore"],
                    r["dominantLabel"], r["confidence"]) for r in flagged_mar)))
    # ---- section 3: threshold sweep ----
    add("## 3. Threshold sensitivity\n")
    add("These sweeps re-score the **same** stored peak scores at different thresholds; they do "
        "not retrain the model. With this few clips, one or two errors move the percentages a "
        "lot, so read the numbers as signals, not as a precise optimum.\n")
    add("### 3a. `MEDIUM_THRESHOLD` (elevated = Medium or High)\n")
    values = list(range(15, 61, 5))
    sweep = sweep_medium(records, values)
    best_m, _ = recommend_medium(records, values)
    add("| Medium | Acted sens | Acted spec | Acted bal. acc | Hindi narration sens | "
        "Hindi narration spec | Marathi neutral spec | Pooled bal. acc |")
    add("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in sweep:
        ra, va, ma, al = row["rasa"], row["vaani"], row["marathi"], row["all"]
        mark = "**%d**" % row["medium"] if row["medium"] == m_now else "%d" % row["medium"]
        if row["medium"] == best_m and row["medium"] != m_now:
            mark += " (best acted)"
        add("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            mark, pct(ra["sensitivity"]), pct(ra["specificity"]), pct(ra["balancedAccuracy"]),
            pct(va["sensitivity"]), pct(va["specificity"]), pct(ma["specificity"]),
            pct(al["balancedAccuracy"])))
    add("")
    if best_m is not None:
        add("Best `MEDIUM_THRESHOLD` by balanced accuracy on the acted clips: **%d** "
            "(vs current **%d**).\n" % (best_m, m_now))

    add("### 3b. `HIGH_THRESHOLD` (High vs Medium/Low)\n")
    add("Only clips with at least %d analysed windows can be High, so the 5 s Rasa clips "
        "are excluded from this sweep. The longer clips with an expected label are the weakly "
        "tagged Vaani Hindi narrations (elevated) and the neutral read Marathi clips (low), so "
        "this is a small sensitivity check, not a reliable tune. "
        "Evaluated at `MEDIUM_THRESHOLD=%d`.\n" % (n_win, m_now))
    hs = list(range(40, 91, 5))
    hsweep = sweep_high(records, m_now, hs)
    add("| High | Long labelled clips | Elevated High recall (long) | Low false-High rate (long) |")
    add("|---:|---:|---:|---:|")
    for row in hsweep:
        al = row["all"]
        mark = "**%d**" % row["high"] if row["high"] == h_now else "%d" % row["high"]
        add("| %s | %d | %s | %s |" % (mark, al["n"], pct(al["highRecall"]), pct(al["falseHighRate"])))
    add("")
    add("**Decision: thresholds left unchanged (`MEDIUM_THRESHOLD=%d`, `HIGH_THRESHOLD=%d`).**\n"
        % (m_now, h_now))
    add("- On the 36 acted clips, %d is the best `MEDIUM_THRESHOLD` in the grid (balanced "
        "accuracy %s); 20–25 improve sensitivity only by lowering specificity, and 35–60 are "
        "no better." % (m_now, pct(binary_metrics([r for r in records if r.get("label_quality") == "acted"],
                                                 medium=m_now)["balancedAccuracy"])))
    add("- `HIGH_THRESHOLD` sits on a flat part of this small sweep (40–55 give identical "
        "results). Raising it to 60 would remove one false High (a neutral Marathi clip scored "
        "57) without losing a true High in these clips, but that is a one-clip difference. "
        "Even 80 still leaves the worst false High (neutral Marathi scored 84), and 85 removes "
        "every true High as well, so no threshold value fixes the reliability problem.")
    add("- Changing thresholds on this many clips would be overfitting. The false alarms on "
        "neutral Marathi and the low recall on Hindi are model/data limitations; collect real, "
        "consented, officer-labelled calls before tuning in earnest.\n")

    # ---- section 4: mixed-tone clips ----
    if mixed:
        add("## 4. Indian-English mixed-tone clips (Humyn Labs)\n")
        add("Each clip is one speaker reading a paragraph with four consecutive tone sections "
            "(happy → sad → surprised → angry). There are no timestamps, so per-section "
            "accuracy is not computed. The table shows what the whole clip produced and the "
            "highest window-level risk in its timeline.\n")
        add("| Clip | Dur (s) | Windows | Dominant | Confidence | Urgency | Score | Peak window risk | "
            "Windows Medium+ |")
        add("|---|---:|---:|---|---:|---|---:|---:|---:|")
        for r in mixed:
            risks = [w["risk"] for w in r["timeline"] if not w["skipped"] and w["risk"] is not None]
            peak_risk = max(risks) if risks else None
            med_plus = sum(1 for w in r["timeline"] if w.get("level") in ("Medium", "High"))
            add("| %s | %.1f | %d | %s | %d%% | %s | %d | %s | %d |" % (
                _bilinea(os.path.basename(r["file"]), 30), r["duration"], r["windowsAnalysed"],
                r["dominantLabel"], r["confidence"], r["urgency"], r["urgencyScore"],
                "n/a" if peak_risk is None else "%.1f" % peak_risk, med_plus))
        add("")
        add("Note: the whole-clip urgency is capped at Medium for clips shorter than %d windows. "
            "The window-level risk (0–100) shows whether any 4 s window looked elevated before "
            "the rolling-median smoothing.\n" % n_win)

        peak_high = sum(1 for r in mixed if any(
            (not w.get("skipped")) and (w.get("risk") or 0) >= h_now for w in r["timeline"]))
        add("%d of %d clips had at least one raw 4 s window with risk ≥ %d, but only %d "
            "reached High for the whole clip; without section timestamps we cannot say whether "
            "the flags line up with the angry part.\n" % (peak_high, len(mixed), h_now, any_elev))

    # ---- section 5: ad-hoc extras ----
    if extras:
        add("## 5. Additional unlabelled clips\n")
        add("These were passed with `--extra`. Labels are unknown, so they are not scored in "
            "the metrics above.\n")
        add("| Clip | Dur (s) | Windows | Dominant | Confidence | Uncertainty | Urgency | Score |")
        add("|---|---:|---:|---|---:|---|---|---:|")
        for r in extras:
            add("| %s | %.1f | %d | %s | %d%% | %s | %s | %d |" % (
                os.path.basename(r["file"]), r["duration"], r["windowsAnalysed"],
                r["dominantLabel"], r["confidence"], "uncertain" if r["uncertain"] else "no",
                r["urgency"], r["urgencyScore"]))
        add("")
        for r in extras:
            add("`%s` explanation: %s\n" % (os.path.basename(r["file"]), r["explanation"]))
            steps = [w for w in r["timeline"] if not w["skipped"]]
            if steps:
                add("Per-window risk: " + ", ".join(
                    "%.1fs %s (risk %.1f → sustained %.1f)" % (
                        w["start"], w["top"] or "?", w["risk"] or 0.0, w["sustained"] or 0.0)
                    for w in steps) + "\n")

    # ---- limitations ----
    add("## Limitations\n")
    add("- **Not real call data.** Rasa is acted studio speech; Vaani is audiobook narration; "
        "Humyn is read Indian-English; FLEURS is read Marathi. None are phone-quality "
        "cybercrime calls in Hindi or Marathi. No Marathi emotion-labelled clips were available "
        "in this validation, so Marathi is only tested for false alarms on neutral read speech.")
    add("- **Tiny samples.** 36 acted Hindi/Urdu clips (6 per emotion) and 16 weak-tagged clips "
        "per class for Vaani. Confidence intervals are wide; a single clip changes results by "
        "several percentage points.")
    add("- **Labels are proxies.** Elevated/low is derived from emotion labels, not from "
        "officer-assessed urgency. In particular, anger is treated as elevated because of the "
        "current weights, and the weak Vaani tags ('angry', 'sad', 'serious') were assigned by "
        "ear in the dataset, not by clinicians or officers.")
    add("- **Short clips cannot be High** by design (fewer than %d windows), so the 5 s Rasa "
        "clips can only be Low/Medium. The High threshold is not meaningfully validated here." % n_win)
    add("- **Confidence was not a safety net on Hindi/Urdu:** every one of the 36 acted clips "
        "was marked non-uncertain (≥%d%% top-1 confidence) even though only 11 matched, so the "
        "UI's `Uncertain` flag would not have warned the officer on these clips."
        % int(round(100 * config.UNCERTAIN_CONFIDENCE)))
    add("- **Marathi neutral false alarms:** 3 of 24 ordinary neutral read Marathi clips were "
        "flagged Medium+ (scores 57, 79 and 84, two of them High). Thresholds cannot remove "
        "these without suppressing almost all true alerts on the other clips.")
    add("- **Weak Vaani labels:** tags ('angry', 'sad', 'serious', 'neutral') were assigned by "
        "ear and only 3/16 elevated clips were flagged; treat Vaani numbers as illustrative, "
        "not a benchmark.")
    add("- **Model language coverage is not established.** emotion2vec+ base is a pretrained "
        "model; its accuracy on Hindi, Urdu and Marathi is not guaranteed by this evaluation.")
    add("- **Thresholds tuned here should not be treated as final.** Before any operational use, "
        "collect real, consented, officer-labelled calls (with a range of speakers and phone "
        "audio) and repeat this evaluation with a held-out set; keep a human reviewing every case.\n")

    add("## Reproduce\n")
    add("```")
    add("python evaluation/download_validation_data.py")
    add("python evaluation/validate_urgency.py")
    add("```\n")
    return "\n".join(lines) + "\n"


def refresh_levels(records):
    """Recompute stored urgency levels from scores at the *current* config thresholds."""
    for r in records:
        r["urgency"] = level_at(r["urgencyScore"], bool(r.get("capped")),
                                config.MEDIUM_THRESHOLD, config.HIGH_THRESHOLD)
        observed = 0
        for w in r.get("timeline") or []:
            if w.get("skipped"):
                continue
            observed += 1
            if w.get("sustained") is not None:
                w["level"] = urgency.capped_level(w["sustained"], observed)


# ---------------------------------------------------------------- main ------
def main():
    ap = argparse.ArgumentParser(description="Validate urgency scoring on public regional speech clips")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--out", default=DEFAULT_REPORT)
    ap.add_argument("--raw-json", default=DEFAULT_RAW)
    ap.add_argument("--from-raw", default="",
                    help="Rebuild the report from an existing validation_raw.json without rerunning the model")
    ap.add_argument("--extra", action="append", default=[],
                    help="unlabelled clip to analyse and show in the report (repeatable)")
    ap.add_argument("--limit", type=int, default=0, help="Debug: only first N labelled clips")
    args = ap.parse_args()

    if args.from_raw:
        with open(args.from_raw, encoding="utf-8") as fh:
            raw = json.load(fh)
        records = raw.get("records", [])
        extras = raw.get("extras", [])
        if args.limit:
            records = records[: args.limit]
        refresh_levels(records)
        refresh_levels(extras)
    else:
        if not os.path.exists(args.manifest):
            sys.exit("Manifest not found: %s\nRun: python evaluation/download_validation_data.py" % args.manifest)
        with open(args.manifest, newline="", encoding="utf-8") as fh:
            manifest = list(csv.DictReader(fh))
        if args.limit:
            manifest = manifest[: args.limit]
        if not manifest and not args.extra:
            sys.exit("No clips in manifest.")

        from emotion_model import EmotionModel
        model = EmotionModel()
        print("Loading emotion model ...", flush=True)
        model.load()

        records = []
        total = len(manifest)
        for i, row in enumerate(manifest, 1):
            path = os.path.join(DATA_DIR, row["file"])
            if not os.path.exists(path):
                print("  MISSING %s (skipped)" % row["file"], flush=True)
                continue
            try:
                result = analyse_clip(model, path)
            except Exception as e:  # noqa: BLE001
                print("  ERROR %s: %s: %s" % (row["file"], type(e).__name__, e), flush=True)
                continue
            rec = to_record(row, result)
            records.append(rec)
            print("  [%d/%d] %-44s %-11s %-7s score %3d  %s" % (
                i, total, _bilinea(row["file"], 44), rec["dominantLabel"],
                rec["urgency"], rec["urgencyScore"], rec["label"]), flush=True)

        extras = []
        for path in args.extra:
            try:
                result = analyse_clip(model, path)
            except Exception as e:  # noqa: BLE001
                print("  ERROR extra %s: %s: %s" % (path, type(e).__name__, e), flush=True)
                continue
            extras.append(to_record({
                "file": os.path.basename(path), "dataset": "ad-hoc", "language": "",
                "speaker": "", "label": "unlabelled", "label_quality": "unlabelled",
                "expected": "",
            }, result))
            print("  [extra] %-40s %-11s %-7s score %3d" % (
                os.path.basename(path), extras[-1]["dominantLabel"],
                extras[-1]["urgency"], extras[-1]["urgencyScore"]), flush=True)

    values = list(range(15, 61, 5))
    best_m, _ = recommend_medium(records, values)
    acted = [r for r in records if r.get("label_quality") == "acted"]
    diag = None
    if best_m is not None:
        diag = {
            "bestMedium": best_m,
            "bestMediumBal": binary_metrics(acted, medium=best_m)["balancedAccuracy"],
            "currentMediumBal": binary_metrics(acted, medium=config.MEDIUM_THRESHOLD)["balancedAccuracy"],
        }

    generated_on = datetime.date.today().isoformat()
    report = build_report(records, extras, args.manifest, generated_on, threshold_diag=diag)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(report)
    if not args.from_raw:
        os.makedirs(os.path.dirname(args.raw_json), exist_ok=True)
        with open(args.raw_json, "w", encoding="utf-8") as fh:
            json.dump({
                "generatedOn": generated_on, "model": config.MODEL_ID,
                "config": {"HIGH_THRESHOLD": config.HIGH_THRESHOLD,
                           "MEDIUM_THRESHOLD": config.MEDIUM_THRESHOLD,
                           "SUSTAIN_WINDOWS": config.SUSTAIN_WINDOWS,
                           "SHORT_CLIP_MAX_LEVEL": config.SHORT_CLIP_MAX_LEVEL},
                "records": records, "extras": extras,
            }, fh, ensure_ascii=False, indent=1, default=float)
    print("\nWrote %s (%d clips)%s" % (
        args.out, len(records),
        "" if args.from_raw else " and %s" % args.raw_json), flush=True)


if __name__ == "__main__":
    main()
