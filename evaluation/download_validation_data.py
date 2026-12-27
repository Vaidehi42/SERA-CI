"""
Download the public validation clips used by validate_urgency.py.

Everything is written under evaluation/data/ (gitignored; no third-party audio is
committed). Sources (all downloaded directly from Hugging Face):

1. hindi_rasa          36 x ~5 s, acted Hindi/Urdu, 6 emotions, male + female
                       AI4Bharat Rasa (CC BY 4.0) via sumedhu/hindi-emotion-voice-references
                       "hindi_best_clips" (3 clips per emotion per gender).
2. vaani_hindi         real Hindi narration (one narrator, audiobook, 24 kHz), emotion tags
                       assigned by ear in the dataset; 8 clips each for neutral, serious,
                       angry, sad. ghostieee11/vaani-speech-corpus (research/educational use,
                       YouTube-sourced). Weak labels - NOT an acted benchmark.
3. marathi_neutral     read Marathi speech (FLEURS, CC BY 4.0) via ylacombe/google-marathi,
                       up to 24 clips from different speakers. No emotion labels: used to check
                       false "elevated" urgency on ordinary Marathi speech.
4. humyn_indian_eng    16 real Indian-English speakers (4 regions x 2 genders x 2 age bands),
                       each reads one paragraph with four consecutive tones
                       (happy -> sad -> surprised -> angry). humyn-labs/Indian-Emotional-Speech-Corpus
                       (CC BY 4.0). Mixed-tone clips: used for timeline inspection only.

Run:  python evaluation/download_validation_data.py
      python evaluation/download_validation_data.py --skip-humyn   (saves ~80 MB)
"""
import argparse
import csv
import json
import os
import random
import sys
import time
import urllib.parse
import urllib.request

try:  # requests is already installed with the FunASR stack; urllib is the fallback
    import requests
except ImportError:  # pragma: no cover
    requests = None

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
MANIFEST = os.path.join(DATA_DIR, "manifest.csv")
USER_AGENT = "SERA-CI-validation/1.0 (local research)"

HF = "https://huggingface.co/datasets/%s/resolve/main/%s"
ROWS_API = "https://datasets-server.huggingface.co/rows"

RASA_REPO = "sumedhu/hindi-emotion-voice-references"
VAANI_REPO = "ghostieee11/vaani-speech-corpus"
MARATHI_REPO = "ylacombe/google-marathi"
HUMYN_REPO = "humyn-labs/Indian-Emotional-Speech-Corpus"

RASA_LABELS = {
    "anger": "angry", "disgust": "disgusted", "fear": "fearful",
    "happy": "happy", "sad": "sad", "surprise": "surprised",
}
ELEVATED = {"angry", "fearful", "sad"}


def _get(url, timeout=60):
    if requests is not None:
        resp = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
        resp.raise_for_status()
        return resp.content
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _get_json(url, timeout=60):
    return json.loads(_get(url, timeout=timeout).decode("utf-8"))


def download(url, dest, timeout=180):
    """Stream url to dest. Returns dest. Skips when a non-empty file already exists."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    last = None
    for attempt in range(3):
        try:
            if requests is not None:
                with requests.get(url, timeout=timeout, stream=True,
                                  headers={"User-Agent": USER_AGENT}) as resp:
                    resp.raise_for_status()
                    with open(tmp, "wb") as fh:
                        for chunk in resp.iter_content(1 << 16):
                            if chunk:
                                fh.write(chunk)
            else:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as fh:
                    while True:
                        chunk = resp.read(1 << 16)
                        if not chunk:
                            break
                        fh.write(chunk)
            os.replace(tmp, dest)
            return dest
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1 + attempt)
    raise RuntimeError("Download failed for %s: %s" % (url, last))


def _audio_src(row):
    audio = row.get("audio")
    if isinstance(audio, list) and audio:
        audio = audio[0]
    if isinstance(audio, dict):
        return audio.get("src")
    return None


def _rows(dataset, config, split, offset, length):
    q = urllib.parse.urlencode({"dataset": dataset, "config": config,
                                "split": split, "offset": offset, "length": length})
    return _get_json(ROWS_API + "?" + q).get("rows", [])


# ------------------------------------------------------------- datasets ----
def fetch_hindi_rasa(rows):
    for gender in ("male", "female"):
        rel = "hindi_best_clips/%s/best_clips.json" % gender
        meta = json.loads(_get(HF % (RASA_REPO, rel)).decode("utf-8"))
        for folder, label in RASA_LABELS.items():
            for item in meta.get(folder, []):
                name = item["filename"]
                src_rel = "hindi_best_clips/%s/%s/%s" % (gender, folder, name)
                dest = os.path.join(DATA_DIR, "hindi_rasa", gender, folder, name)
                download(HF % (RASA_REPO, src_rel), dest)
                lang = "hi" if name.startswith("HIN_") else "ur"
                rows.append({
                    "file": os.path.relpath(dest, DATA_DIR).replace("\\", "/"),
                    "dataset": "AI4Bharat Rasa expressive speech (best clips)",
                    "language": lang, "speaker": gender,
                    "label": label, "label_quality": "acted",
                    "expected": "elevated" if label in ELEVATED else "low",
                    "notes": "acted, studio 48 kHz, %.1fs; CC BY 4.0" % item.get("duration", 0),
                })
        print("  hindi_rasa %s done" % gender, flush=True)


def fetch_vaani_hindi(rows, per_emotion=8, seed=0):
    all_rows = []
    offset = 0
    while True:
        batch = _rows(VAANI_REPO, "default", "train", offset, 100)
        if not batch:
            break
        all_rows += batch
        offset += len(batch)
        if len(batch) < 100:
            break
    buckets = {"neutral": [], "serious": [], "angry": [], "sad": []}
    for x in all_rows:
        r = x["row"]
        if r.get("language") != "hi":
            continue
        emo = r.get("emotion")
        dur = float(r.get("duration_sec") or 0)
        if emo in buckets and 5.0 <= dur <= 25.0:
            buckets[emo].append(x)
    rnd = random.Random(seed)
    picked = []
    for emo in ("neutral", "serious", "angry", "sad"):
        items = sorted(buckets[emo], key=lambda x: x["row_idx"])
        rnd.shuffle(items)
        picked += [(emo, x) for x in items[:per_emotion]]
    picked.sort(key=lambda t: t[1]["row_idx"])
    for emo, x in picked:
        r = x["row"]
        src = _audio_src(r)
        if not src:
            continue
        dest = os.path.join(DATA_DIR, "vaani_hindi",
                            "vaani_%03d_%s.wav" % (x["row_idx"], emo))
        download(src, dest)
        rows.append({
            "file": os.path.relpath(dest, DATA_DIR).replace("\\", "/"),
            "dataset": "Vaani Hindi narration (ghostieee11/vaani-speech-corpus)",
            "language": "hi", "speaker": str(r.get("speaker_id") or "hi"),
            "label": emo, "label_quality": "audiobook",
            "expected": "elevated" if emo in ELEVATED else "low",
            "notes": "real Hindi narration, tag by ear in dataset (weak label), "
                     "%.1fs, 24 kHz, YouTube-sourced; research/educational use" % float(r.get("duration_sec") or 0),
        })
    print("  vaani_hindi %d clips done" % len(picked), flush=True)


def fetch_marathi_neutral(rows, max_clips=24, seed=0):
    all_rows = []
    offset = 0
    while len(all_rows) < 300:
        batch = _rows(MARATHI_REPO, "female", "train", offset, 100)
        if not batch:
            break
        all_rows += batch
        offset += len(batch)
        if len(batch) < 100:
            break
    by_speaker = {}
    for x in all_rows:
        r = x["row"]
        sid = r.get("speaker_id")
        if sid is None or not _audio_src(r):
            continue
        by_speaker.setdefault(sid, []).append(x)
    rnd = random.Random(seed)
    speakers = sorted(by_speaker, key=str)
    rnd.shuffle(speakers)
    picked = []
    while len(picked) < max_clips:
        added = False
        for sid in speakers:
            items = by_speaker[sid]
            if items and len(picked) < max_clips:
                picked.append(items.pop())
                added = True
        if not added:
            break
    picked.sort(key=lambda x: x["row_idx"])
    for x in picked:
        r = x["row"]
        dest = os.path.join(DATA_DIR, "marathi_neutral",
                            "fleurs_mr_%05d.wav" % x["row_idx"])
        download(_audio_src(r), dest)
        rows.append({
            "file": os.path.relpath(dest, DATA_DIR).replace("\\", "/"),
            "dataset": "FLEURS Marathi read speech (ylacombe/google-marathi)",
            "language": "mr", "speaker": "speaker_%s" % r.get("speaker_id"),
            "label": "neutral", "label_quality": "read_neutral", "expected": "low",
            "notes": "read/neutral sentence, no emotion label; CC BY 4.0; "
                     "used for false-alarm check",
        })
    print("  marathi_neutral %d clips from %d speakers done"
          % (len(picked), len({x["row"]["speaker_id"] for x in picked})), flush=True)


def fetch_humyn(rows):
    meta = _get(HF % (HUMYN_REPO, "Indian%20Corpus/metadata.csv")).decode("utf-8-sig")
    before = len(rows)
    for rec in csv.DictReader(meta.splitlines()):
        name = (rec.get("file_name") or "").strip()
        if not name:
            continue
        src_rel = urllib.parse.quote("Indian Corpus/" + name, safe="/")
        dest = os.path.join(DATA_DIR, "humyn_indian_english", name)
        download(HF % (HUMYN_REPO, src_rel), dest, timeout=300)
        rows.append({
            "file": os.path.relpath(dest, DATA_DIR).replace("\\", "/"),
            "dataset": "Humyn Labs Indian Emotional Speech Corpus",
            "language": "en-IN",
            "speaker": "%s %s" % (rec.get("gender", ""), rec.get("age_group", "")),
            "label": "mixed_tones", "label_quality": "acted_mixed",
            "expected": "mixed",
            "notes": "real Indian English speaker, %s; one paragraph with consecutive "
                     "tones: %s; CC BY 4.0"
                     % (rec.get("region", ""), rec.get("emotional_tones", "")),
        })
    print("  humyn_indian_english %d clips done" % (len(rows) - before), flush=True)


def write_manifest(rows, append=False):
    fields = ["file", "dataset", "language", "speaker", "label", "label_quality",
              "expected", "notes"]
    os.makedirs(DATA_DIR, exist_ok=True)
    existing = []
    if append and os.path.exists(MANIFEST):
        with open(MANIFEST, newline="", encoding="utf-8") as fh:
            existing = list(csv.DictReader(fh))
    seen = {r["file"] for r in rows}
    merged = rows + [r for r in existing if r["file"] not in seen]
    with open(MANIFEST, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(merged)
    return len(merged)


def main():
    ap = argparse.ArgumentParser(description="Download public validation clips into evaluation/data/")
    ap.add_argument("--skip-humyn", action="store_true", help="skip the 16 large Indian-English clips")
    ap.add_argument("--per-emotion", type=int, default=8, help="Vaani clips per emotion")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    os.makedirs(DATA_DIR, exist_ok=True)
    rows = []
    print("Downloading Hindi Rasa (acted) ...", flush=True)
    fetch_hindi_rasa(rows)
    print("Downloading Vaani Hindi narration ...", flush=True)
    fetch_vaani_hindi(rows, per_emotion=args.per_emotion, seed=args.seed)
    print("Downloading Marathi FLEURS neutral ...", flush=True)
    fetch_marathi_neutral(rows, seed=args.seed)
    if not args.skip_humyn:
        print("Downloading Humyn Indian English (large, ~80 MB) ...", flush=True)
        fetch_humyn(rows)
    total = write_manifest(rows, append=True)
    print("Wrote %s (%d clips)." % (MANIFEST, total))
    print("Audio stays local under evaluation/data/ (gitignored).")


if __name__ == "__main__":
    main()
