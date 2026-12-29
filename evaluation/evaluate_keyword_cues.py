"""
Evaluate the optional transcription + keyword-cue layer against the same
public validation clips used by validate_urgency.py.

It reuses the stored acoustic results (evaluation/data/validation_raw.json) so the
comparison is paired, transcribes the 92 labelled clips (expected = elevated/low)
with the configured Whisper model, and compares:

  * acoustic urgency only (existing Medium/High = elevated screening);
  * keyword cue only (any matched distress keyword/phrase);
  * combined OR (either signal flags elevated) and combined AND (both flag it).

It does NOT modify audio or upload it anywhere. The clips are public acted,
audiobook and read speech, not real police calls, and the expected labels are
derived from dataset emotion tags, not officer-assessed urgency. Read the
limitations in the generated report.

Usage (from the project root):
    python evaluation/evaluate_keyword_cues.py
    python evaluation/evaluate_keyword_cues.py --refresh-cache

Outputs:
    evaluation/keyword_cue_results.md
    evaluation/keyword_cue_results.json
    evaluation/data/keyword_eval_raw.json  (gitignored ASR cache, resumable)
"""
import argparse
import collections
import csv
import datetime
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "..", "backend"))

import audio_utils  # noqa: E402
import config  # noqa: E402
import transcription  # noqa: E402
import validate_urgency  # noqa: E402
from emotion_model import CANONICAL, SHORT  # noqa: E402

DATA_DIR = os.path.join(ROOT, "data")
DEFAULT_RAW = os.path.join(DATA_DIR, "validation_raw.json")
DEFAULT_CACHE = os.path.join(DATA_DIR, "keyword_eval_raw.json")
DEFAULT_REPORT = os.path.join(ROOT, "keyword_cue_results.md")
DEFAULT_OUT = os.path.join(ROOT, "keyword_cue_results.json")
EXPECTED = ("elevated", "low")


def _dataset_key(name):
    low = (name or "").lower()
    if "rasa" in low:
        return "rasa"
    if "vaani" in low:
        return "vaani"
    if "marathi" in low:
        return "marathi"
    if "humyn" in low:
        return "humyn"
    return "other"


def _dataset_label(key):
    return {
        "rasa": "Hindi/Urdu acted (Rasa)",
        "vaani": "Hindi narration (Vaani, weak tags)",
        "marathi": "Marathi read (FLEURS, neutral)",
        "humyn": "Indian English mixed (Humyn)",
    }.get(key, key)


def _pct(x):
    return "n/a" if x is None else "%.1f%%" % (100.0 * x)


def screening_metrics(records, pred_fn):
    tp = fp = tn = fn = 0
    for r in records:
        if r.get("expected") not in EXPECTED:
            continue
        pred = bool(pred_fn(r))
        if r["expected"] == "elevated":
            if pred:
                tp += 1
            else:
                fn += 1
        else:
            if pred:
                fp += 1
            else:
                tn += 1
    n = tp + fp + tn + fn
    sens = tp / (tp + fn) if tp + fn else None
    spec = tn / (tn + fp) if tn + fp else None
    prec = tp / (tp + fp) if tp + fp else None
    f1 = 2 * prec * sens / (prec + sens) if prec is not None and sens is not None and prec + sens else None
    bal = (sens + spec) / 2 if sens is not None and spec is not None else None
    return {"n": n, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "sensitivity": sens, "specificity": spec, "precision": prec,
            "f1": f1, "balancedAccuracy": bal}


def _acoustic_elevated(r):
    capped = 0 < r.get("windowsAnalysed", 0) < config.SUSTAIN_WINDOWS
    level = validate_urgency.level_at(
        r["urgencyScore"], capped, config.MEDIUM_THRESHOLD, config.HIGH_THRESHOLD)
    return level in ("Medium", "High")


def _keyword(r):
    return bool((r.get("keywordCue") or {}).get("concern"))


def _combined_or(r):
    return _acoustic_elevated(r) or _keyword(r)


def _combined_and(r):
    return _acoustic_elevated(r) and _keyword(r)


def load_labelled(raw_path):
    raw = json.load(open(raw_path, encoding="utf-8"))
    return [r for r in raw["records"] if r.get("expected") in EXPECTED]


def transcribe_missing(records, cache_path, refresh=False, limit=0):
    cache = {}
    if not refresh and os.path.exists(cache_path):
        try:
            cache = json.load(open(cache_path, encoding="utf-8")).get("clips", {})
        except (ValueError, OSError):
            cache = {}
    selected = records[:limit] if limit else records
    todo = [r for r in selected if refresh or r["file"] not in cache
            or not (cache[r["file"]].get("cue") or {}).get("available")]
    if todo:
        tr = transcription.Transcriber(enabled=True)
        for i, r in enumerate(todo, 1):
            path = os.path.join(DATA_DIR, r["file"])
            started = time.perf_counter()
            if not os.path.exists(path):
                cache[r["file"]] = {"error": "audio file missing"}
            else:
                try:
                    with open(path, "rb") as fh:
                        samples = audio_utils.decode_to_mono16k(fh.read(), path.rsplit(".", 1)[-1])
                    cue = tr.transcribe(samples)
                    elapsed = time.perf_counter() - started
                    cache[r["file"]] = {"cue": cue, "wallSeconds": round(elapsed, 3),
                                        "durationSeconds": round(len(samples) / config.SAMPLE_RATE, 2)}
                except Exception as e:  # noqa: BLE001
                    cache[r["file"]] = {"error": "%s: %s" % (type(e).__name__, e)}
            # Save after every clip so a long run is resumable.
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, "w", encoding="utf-8") as fh:
                json.dump({"model": config.TRANSCRIPTION_MODEL, "clips": cache}, fh,
                          ensure_ascii=False, indent=2)
            print("[%d/%d] %s  %.1fs  %s" % (
                i, len(todo), r["file"], cache[r["file"]].get("wallSeconds", 0),
                "error" if cache[r["file"]].get("error") else
                ("YES" if (cache[r["file"]].get("cue") or {}).get("concern") else "no")),
                flush=True)
    return cache


def attach_keyword(records, cache):
    out = []
    for r in records:
        item = dict(r)
        cached = cache.get(r["file"], {})
        cue = dict(cached.get("cue") or {})
        if cue:
            # Recompute keyword matching from the cached transcript so lexicon
            # changes can be re-evaluated without re-running ASR.
            if cue.get("available"):
                cue = transcription.cue_from_text(
                    cue.get("text"), language=cue.get("language"),
                    model=cue.get("model"), latency_ms=cue.get("latencyMs"),
                    enabled=True)
        else:
            cue = transcription.unavailable_cue("error", enabled=True)
            if cached.get("error"):
                cue["error"] = cached["error"]
        item["keywordCue"] = cue
        item["asrWallSeconds"] = cached.get("wallSeconds")
        out.append(item)
    return out


def build_report(records, cache, generated_on):
    labelled = [r for r in records if r.get("expected") in EXPECTED]
    lines = []
    add = lines.append
    add("# Transcription + keyword-cue evaluation on the validation clips")
    add("")
    add("Generated on %s by `evaluation/evaluate_keyword_cues.py` from "
        "`evaluation/data/validation_raw.json` and the ASR cache.  " % generated_on)
    add("ASR model: `%s` (Hugging Face Transformers, CPU, lazy-loaded).  " % config.TRANSCRIPTION_MODEL)
    add("Same 92 labelled clips as `validate_urgency.py` (`expected` = elevated or low; "
        "the 16 mixed-tone Indian-English clips are excluded, exactly as in the acoustic screening metrics).")
    add("")
    add("> **Read this first.** These are public **acted, audiobook and read** clips, not real "
        "cybercrime calls. The `expected` label is derived from each dataset's emotion tag "
        "(angry/fearful/sad = elevated; others = low), **not** from officer-assessed urgency or "
        "distress vocabulary. Only 34 clips are expected elevated and 58 low, so one or two clips "
        "move the percentages a lot. ASR transcription is imperfect (including language/script "
        "misdetection) and the keyword list cannot understand context, negation or paraphrased "
        "distress. **This 0/92 result is not evidence that keyword cues are ineffective: the cue is "
        "unvalidated, not disproven.** A meaningful test needs clips labelled for actual distress "
        "language present; see the root-cause summary in the README (Step 6) and Limitations below.")
    add("")
    add("## Summary metrics")
    add("")
    add("Predicted **elevated** = acoustic urgency Medium/High, or keyword cue Yes, depending on the row. "
        "The acoustic-only row reproduces the existing validation (sensitivity 41.2%, specificity 84.5%).")
    add("")
    header = ("| Subset | n (elev/low) | Acoustic only sens / spec | Keyword only sens / spec | "
              "Combined OR sens / spec | Combined AND sens / spec | Keyword positive |")
    add(header)
    add("|---|---:|---:|---:|---:|---:|---:|")
    subsets = [("All labelled clips", labelled)]
    for key in ("rasa", "vaani", "marathi"):
        subset = [r for r in labelled if _dataset_key(r.get("dataset")) == key]
        if subset:
            subsets.append((_dataset_label(key), subset))
    metrics_by_subset = {}
    for name, subset in subsets:
        n_elev = sum(1 for r in subset if r["expected"] == "elevated")
        n_low = sum(1 for r in subset if r["expected"] == "low")
        a = screening_metrics(subset, _acoustic_elevated)
        k = screening_metrics(subset, _keyword)
        o = screening_metrics(subset, _combined_or)
        d = screening_metrics(subset, _combined_and)
        kpos = sum(1 for r in subset if _keyword(r))
        metrics_by_subset[name] = {"n": len(subset), "elevated": n_elev, "low": n_low,
                                   "acoustic": a, "keyword": k, "or": o, "and": d,
                                   "keywordPositive": kpos}
        add("| %s | %d (%d/%d) | %s / %s | %s / %s | %s / %s | %s / %s | %d/%d |" % (
            name, len(subset), n_elev, n_low,
            _pct(a["sensitivity"]), _pct(a["specificity"]),
            _pct(k["sensitivity"]), _pct(k["specificity"]),
            _pct(o["sensitivity"]), _pct(o["specificity"]),
            _pct(d["sensitivity"]), _pct(d["specificity"]),
            kpos, len(subset)))
    add("")
    all_m = metrics_by_subset["All labelled clips"]
    delta_sens = None
    if all_m["or"]["sensitivity"] is not None and all_m["acoustic"]["sensitivity"] is not None:
        delta_sens = all_m["or"]["sensitivity"] - all_m["acoustic"]["sensitivity"]
    delta_spec = None
    if all_m["or"]["specificity"] is not None and all_m["acoustic"]["specificity"] is not None:
        delta_spec = all_m["or"]["specificity"] - all_m["acoustic"]["specificity"]
    add("Pooled change from adding keyword detection (combined OR vs acoustic-only): "
        "sensitivity %s (absolute), specificity %s (absolute)." % (
            ("n/a" if delta_sens is None else "%+.1f pp" % (100 * delta_sens)),
            ("n/a" if delta_spec is None else "%+.1f pp" % (100 * delta_spec))))
    add("")
    add("Detailed pooled counts (TP/FP/TN/FN):")
    add("")
    for label, key in (("Acoustic only", "acoustic"), ("Keyword only", "keyword"),
                       ("Combined OR", "or"), ("Combined AND", "and")):
        m = all_m[key]
        add("- **%s:** %d/%d/%d/%d (sensitivity %s, specificity %s, precision %s, F1 %s)" % (
            label, m["tp"], m["fp"], m["tn"], m["fn"], _pct(m["sensitivity"]),
            _pct(m["specificity"]), _pct(m["precision"]), _pct(m["f1"])))
    add("")
    add("## What happened")
    add("")
    # ASR stats
    covered = [r for r in labelled if (r.get("keywordCue") or {}).get("available")]
    errors = [r for r in labelled if not (r.get("keywordCue") or {}).get("available")]
    empty = [r for r in covered if not (r.get("keywordCue") or {}).get("text")]
    walls = [r["asrWallSeconds"] for r in labelled if r.get("asrWallSeconds") is not None]
    durs = [r.get("duration", 0) for r in labelled]
    add("- **ASR coverage:** %d/%d labelled clips transcribed; %d empty transcript(s); %d error(s). "
        "ASR wall time median %.1f s/clip (range %.1f-%.1f s) for clip durations %.1f-%.1f s on this CPU." % (
            len(covered), len(labelled), len(empty), len(errors),
            statistics.median(walls) if walls else 0,
            min(walls) if walls else 0, max(walls) if walls else 0,
            min(durs) if durs else 0, max(durs) if durs else 0))
    add("- **Keyword positives:** %d/%d labelled clips (%d/%d elevated, %d/%d low expected). "
        "Acoustic-only flagged %d/%d elevated and %d/%d low." % (
            all_m["keywordPositive"], len(labelled),
            sum(1 for r in labelled if r["expected"] == "elevated" and _keyword(r)),
            all_m["elevated"],
            sum(1 for r in labelled if r["expected"] == "low" and _keyword(r)),
            all_m["low"],
            all_m["acoustic"]["tp"], all_m["elevated"],
            all_m["acoustic"]["fp"], all_m["low"]))
    # Categories are on matchDetails (matches is the display list of terms).
    cats = collections.Counter()
    for r in labelled:
        for m in (r.get("keywordCue") or {}).get("matchDetails") or []:
            cats[m.get("category")] += 1
    add("- **Matched categories (clip counts):** " + (
        ", ".join("%s %d" % (k, v) for k, v in sorted(cats.items(), key=lambda kv: -kv[1])) or "none"))
    add("")
    add("### Keyword matches / combined-OR differences")
    add("")
    showed = 0
    for r in labelled:
        cue = r.get("keywordCue") or {}
        if cue.get("concern") and (r["expected"] == "low" or not _acoustic_elevated(r)):
            add("- `%s` (%s, expected **%s**, acoustic score %s/%s, keywords %s): %s" % (
                r["file"], _dataset_label(_dataset_key(r.get("dataset"))), r["expected"],
                r.get("urgencyScore"), r.get("urgency"),
                ", ".join(cue.get("matches") or []), (cue.get("text") or "")[:220]))
            showed += 1
    if not showed:
        add("- No keyword-positive clip changed the elevation decision.")
    add("")
    add("## Reference: keyword terms")
    add("")
    add("Keyword matching is pure-string, boundary-safe and covers Hindi, Marathi, common "
        "Hinglish/Marathi romanisation and English loanwords. Categories: %s." %
        ", ".join(sorted(transcription.KEYWORD_GROUPS)))
    add("")
    add("## Limitations")
    add("")
    add("- **Unvalidated, not disproven:** the 0/92 result on these 92 clips is not a clean test "
        "of keyword-cue viability. The `expected` label is an emotion/prosody tag, not a label "
        "for whether distress language is present; many elevated clips are acted/audiobook sad "
        "or angry speech with ordinary wording. The cue remains experimental and unvalidated.")
    add("- **ASR language misdetection (correctness bug):** `SERA_ASR_LANGUAGE` defaults to auto. "
        "Measured on the 92 clips, 11/32 Vaani Hindi clips were detected as Urdu and came out "
        "fully in Urdu script (6 more had stray Arabic-script characters mixed into Devanagari); "
        "2/24 FLEURS Marathi clips were detected as Hindi; all 34 Rasa `ur` clips were detected "
        "as Hindi. The Devanagari/romanised lexicon cannot match Urdu-script output. Forcing "
        "`hi` on sample Vaani clips restored Devanagari but left many word errors; forcing `mr` "
        "on the misdetected FLEURS clips did not fix their garbled text. A small language-hint / "
        "per-clip language-selection fix is worth doing for correctness, independently of "
        "keyword-cue viability; it has not been applied to this recorded evaluation.")
    add("- **ASR errors and performance outlier:** Whisper can mis-transcribe Hindi/Marathi, "
        "Urdu/Hinglish, names, dialects and noisy phone audio. Observed failures included merged "
        "words (`मत मारो` -> `मत्मारो`), spelling substitutions (`डर` -> `दर`, `बेचैन` -> "
        "`भे चैं`, `मदत` -> `मडत`), a 15.3 s clip truncated to five words, and mixed scripts. "
        "One clip (`fleurs_mr_00298.wav`) took **741.5 s** on this CPU (other 91 clips: 3.8-19.9 s; "
        "median 6.4 s/clip) with no error reported - a known latency/performance issue for a "
        "live/optional layer. A missed keyword or hallucinated phrase changes the cue; a `No` "
        "cue does not mean the call is safe.")
    add("- **Lexicon coverage/context:** only literal cues in the list are detected; paraphrase, "
        "sarcasm, negation, implied threats and code-mixed slang are missed. On the 55 Vaani/"
        "FLEURS clips with official reference text, running the matcher on the **reference "
        "transcript** (bypassing ASR) yielded only 1/16 elevated hits and 4/39 low false "
        "positives: `बदनाम` in the sense 'I am being defamed', `डर`/`भय` in ordinary narrative/"
        "rhetorical sentences, and `मदत` ('help') in neutral 'can I help you?' Marathi sentences.")
    add("- **Small non-operational sample:** 92 clips, 34 expected elevated, labels derived from "
        "emotion tags, not officer-assessed urgency; no real cybercrime calls; no Marathi "
        "emotion-labelled distress clips. A meaningful test needs a dataset labelled for actual "
        "distress language present (pleas, threats, fear/panic wording, with context and negation).")
    add("- **Not a replacement for human judgment:** the keyword cue is shown separately from "
        "the acoustic urgency score and is never merged into the numeric score. Keep human review.")
    add("")
    add("## Reproduce")
    add("")
    add("```powershell")
    add("python -m pip install transformers torch   # already present in the model environment")
    add("python evaluation/evaluate_keyword_cues.py")
    add("```")
    add("")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Evaluate transcription keyword cues on validation clips")
    ap.add_argument("--raw", default=DEFAULT_RAW)
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--report", default=DEFAULT_REPORT)
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N clips (do not write report)")
    args = ap.parse_args()

    records = load_labelled(args.raw)
    cache = transcribe_missing(records, args.cache, refresh=args.refresh_cache, limit=args.limit)
    if args.limit:
        return
    enriched = attach_keyword(records, cache)
    generated_on = datetime.date.today().isoformat()
    report = build_report(enriched, cache, generated_on)
    with open(args.report, "w", encoding="utf-8") as fh:
        fh.write(report)
    out = {
        "generatedOn": generated_on,
        "model": config.TRANSCRIPTION_MODEL,
        "note": "Labels are derived from dataset emotion tags, not real cybercrime calls.",
        "records": [{
            "file": r["file"], "dataset": r.get("dataset"), "language": r.get("language"),
            "label": r.get("label"), "label_quality": r.get("label_quality"),
            "expected": r.get("expected"), "duration": r.get("duration"),
            "windowsAnalysed": r.get("windowsAnalysed"),
            "acousticUrgency": r.get("urgency"), "acousticScore": r.get("urgencyScore"),
            "keywordCue": r.get("keywordCue"), "asrWallSeconds": r.get("asrWallSeconds"),
        } for r in enriched],
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print("Wrote", args.report)
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
