"""
Evaluate the model on RAVDESS (public, acted, North-American English speech).

Download "Audio_Speech_Actors_01-24.zip" from https://zenodo.org/records/1188976 ,
unzip it, then run:

    python evaluate_ravdess.py --data "C:\\path\\to\\Audio_Speech_Actors_01-24" --limit 0

--limit N evaluates N files per emotion (0 = all, 192 each; slower). Output is
printed and written to evaluation/ravdess_results.md. Numbers are produced ONLY
by running this script; none are pre-filled.

RAVDESS filename: 03-01-EMOTION-INTENSITY-STATEMENT-REPETITION-ACTOR.wav
EMOTION: 01 neutral, 02 calm, 03 happy, 04 sad, 05 angry, 06 fearful, 07 disgust, 08 surprised.
'calm' is treated as 'neutral'. Each clip is ~3 s, so it is scored as one window.

CAVEATS written into the report: acted emotion, studio audio, North-American
English. This says nothing about Hindi/Marathi, Indian accents or phone calls.
"""
import argparse
import collections
import datetime
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))

import audio_utils
import config
from emotion_model import EmotionModel, SHORT, CANONICAL

CODE = {"01": "neutral", "02": "neutral", "03": "happy", "04": "sad",
        "05": "angry", "06": "fearful", "07": "disgusted", "08": "surprised"}
ORDER = ["neutral", "happy", "sad", "angry", "fearful", "disgusted", "surprised"]


def collect(root):
    files = []
    for dirpath, _d, names in os.walk(root):
        for n in names:
            if n.lower().endswith(".wav"):
                parts = n.split("-")
                if len(parts) >= 3 and parts[2] in CODE:
                    files.append((os.path.join(dirpath, n), CODE[parts[2]]))
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--limit", type=int, default=40, help="files per emotion (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    files = collect(args.data)
    if not files:
        sys.exit("No RAVDESS .wav files found under %s" % args.data)
    by = collections.defaultdict(list)
    for p, lab in files:
        by[lab].append(p)
    rnd = random.Random(args.seed)
    chosen = []
    for lab in ORDER:
        paths = sorted(by[lab])
        rnd.shuffle(paths)
        chosen += [(p, lab) for p in (paths if args.limit == 0 else paths[:args.limit])]

    model = EmotionModel()
    model.load()
    conf = collections.defaultdict(collections.Counter)
    total = 0
    for i, (path, truth) in enumerate(chosen, 1):
        with open(path, "rb") as fh:
            x = audio_utils.decode_to_mono16k(fh.read(), "wav")
        probs = model.predict(x)
        pred = max(probs, key=probs.get)
        conf[truth][pred] += 1
        total += 1
        if i % 20 == 0:
            print("  %d / %d" % (i, len(chosen)), flush=True)

    lines = []
    lines.append("# RAVDESS evaluation of %s\n" % config.MODEL_ID)
    lines.append("Run on %s. Files evaluated: %d (limit per emotion: %s, seed %d).\n"
                 % (datetime.date.today().isoformat(), total, args.limit or "all", args.seed))
    lines.append("Caveat: acted emotion, studio recordings, North-American English. "
                 "Not representative of Hindi/Marathi, Indian accents or phone-quality calls.\n")
    lines.append("## Per-emotion recall (true emotion -> how often predicted correctly)\n")
    lines.append("| Emotion | Files | Correct | Recall |\n|---|---|---|---|")
    correct_all = 0
    recalls = []
    for lab in ORDER:
        n = sum(conf[lab].values())
        c = conf[lab][lab]
        correct_all += c
        if n:
            recalls.append(c / n)
            lines.append("| %s | %d | %d | %.1f%% |" % (lab, n, c, 100.0 * c / n))
    lines.append("\nOverall accuracy: %.1f%% | Balanced accuracy (mean recall): %.1f%%\n"
                 % (100.0 * correct_all / total, 100.0 * sum(recalls) / len(recalls)))
    lines.append("## Confusion matrix (rows = true, columns = predicted)\n")
    cols = CANONICAL
    lines.append("| true \\ pred | " + " | ".join(SHORT[c] for c in cols) + " |")
    lines.append("|---|" + "---|" * len(cols))
    for lab in ORDER:
        lines.append("| %s | " % lab + " | ".join(str(conf[lab][c]) for c in cols) + " |")
    report = "\n".join(lines)
    print("\n" + report)
    out_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(out_dir, "ravdess_results.md"), "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print("\nSaved to %s" % os.path.join(out_dir, "ravdess_results.md"))


if __name__ == "__main__":
    main()
