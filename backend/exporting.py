"""
Case export helpers (no Flask or model imports, so they are easy to unit test).

Audio is never stored by SERA-CI, so exports contain only metadata, model output
and human review history.
"""
import csv
import datetime
import io

CSV_COLUMNS = [
    "caseId", "createdAt", "createdBy", "createdByName", "source", "durationSeconds",
    "dominant", "dominantLabel", "confidence", "uncertain", "model",
    "modelUrgency", "urgencyScore", "effectiveUrgency", "action",
    "reviewDecision", "reviewedBy", "reviewedAt", "reviewNote",
]
REPORT_EMOTIONS = {
    "ang": "Angry", "fea": "Fearful", "sad": "Sad", "dis": "Disgusted",
    "sur": "Surprised", "hap": "Happy", "neu": "Neutral", "oth": "Other",
    "unk": "Unknown", "unc": "Uncertain",
}
FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def csv_safe(value):
    """Neutralise spreadsheet formula injection in text cells; leave numbers/bools typed."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return value
    text = str(value)
    if text.lstrip(" ").startswith(FORMULA_PREFIXES):
        text = "'" + text
    return text


def cases_csv(rows):
    """UTF-8 (with BOM) CSV text for spreadsheet tools."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")
    writer.writerow(CSV_COLUMNS)
    for row in rows:
        writer.writerow([csv_safe(row.get(col)) for col in CSV_COLUMNS])
    return "\ufeff" + buf.getvalue()


def fmt_duration(seconds):
    try:
        s = max(0, int(round(float(seconds or 0))))
    except (TypeError, ValueError):
        return "0:00"
    return "%d:%02d" % (s // 60, s % 60)


def case_report_markdown(case, generated_at=None):
    """Human-readable Markdown report for one saved case (no audio is included)."""
    if generated_at is None:
        generated_at = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    u = case.get("effectiveUrgency") or case.get("urgency") or "Low"
    created_by = case.get("createdBy") or {}
    lines = [
        "# SERA·CI case report — %s" % case.get("caseId", ""),
        "",
        "Generated: %s  " % generated_at,
        "Saved: %s · Officer: %s" % (
            case.get("createdAt", ""),
            created_by.get("displayName") or created_by.get("username") or "—"),
        "",
        "## Summary",
        "",
        "| Field | Value |",
        "|---|---|",
        "| Case ID | `%s` |" % case.get("caseId", ""),
        "| Source | %s |" % (case.get("source") or ""),
        "| Duration | %s |" % fmt_duration(case.get("duration")),
        "| Dominant emotion | %s (%s%%)%s |" % (
            case.get("dominantLabel") or case.get("dominant") or "—",
            case.get("confidence", 0),
            " — uncertain" if case.get("uncertain") else ""),
        "| Model urgency | %s (score %s) |" % (
            case.get("urgency", "—"), case.get("urgencyScore", "—")),
        "| Effective urgency | %s%s |" % (
            u, " (human override)" if u != case.get("urgency") else ""),
        "| Recommended action | %s |" % (case.get("action") or "—"),
        "| Basis | %s |" % (case.get("basis") or "—"),
        "| Model | %s |" % (case.get("model") or "—"),
        "| Windows analysed | %s (silent: %s) |" % (
            case.get("windowsAnalysed", "—"), case.get("windowsSkippedSilent", 0)),
        "",
        "## Urgency explanation",
        "",
        case.get("urgencyExplanation") or "_No explanation stored._",
        "",
        "## Confidence by emotion (model output)",
        "",
        "| Emotion | Score |",
        "|---|---:|",
    ]
    scores = case.get("scores") or {}
    for key in ("ang", "fea", "sad", "dis", "sur", "hap", "neu", "oth", "unk"):
        if key in scores:
            lines.append("| %s | %s%% |" % (REPORT_EMOTIONS.get(key, key), scores[key]))
    distress = case.get("distress") or {}
    if distress:
        lines += [
            "",
            "## Distress score (derived, not a model class)",
            "",
            "%s / 100 — %s" % (distress.get("score", "—"),
                               distress.get("label") or "Combined fear + sadness probability"),
        ]
        if distress.get("note"):
            lines += ["", distress["note"]]
    indicators = case.get("indicators") or []
    if indicators:
        lines += ["", "## Indicators and notes", ""]
        lines += ["- %s" % item for item in indicators]
    reviews = case.get("reviews") or []
    lines += ["", "## Human review history", ""]
    if not reviews:
        lines.append("_No human review recorded yet._")
    for r in reviews:
        user = r.get("user") or {}
        who = user.get("displayName") or user.get("username") or "officer"
        verb = "Override" if r.get("decision") == "override" else "Confirm"
        if r.get("urgencyFrom") != r.get("urgencyTo"):
            change = " (%s → %s)" % (r.get("urgencyFrom"), r.get("urgencyTo"))
        else:
            change = " (%s)" % r.get("urgencyFrom")
        lines.append("- **%s** · %s · %s%s" % (
            who, r.get("createdAt", ""), verb, change))
        if r.get("note"):
            for note_line in str(r["note"]).splitlines() or [""]:
                lines.append("  > %s" % note_line)
    lines += [
        "",
        "## Limitations",
        "",
        "Indicative signals only; not evidence of intent, honesty or guilt. "
        "Validated only on small public acted/read speech sets (English and small "
        "Hindi/Urdu/Marathi/Indian-English checks), not on real calls; accuracy on "
        "Hindi, Marathi, Indian accents and phone-quality audio is unknown, and some "
        "neutral Marathi read clips produced false alarms. "
        "Audio is not stored in this database or this report.",
        "",
    ]
    return "\n".join(lines)
