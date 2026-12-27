# Transcription + keyword-cue evaluation on the validation clips

Generated on 2026-12-28 by `evaluation/evaluate_keyword_cues.py` from `evaluation/data/validation_raw.json` and the ASR cache.  
ASR model: `openai/whisper-small` (Hugging Face Transformers, CPU, lazy-loaded).  
Same 92 labelled clips as `validate_urgency.py` (`expected` = elevated or low; the 16 mixed-tone Indian-English clips are excluded, exactly as in the acoustic screening metrics).

> **Read this first.** These are public **acted, audiobook and read** clips, not real cybercrime calls. The `expected` label is derived from each dataset's emotion tag (angry/fearful/sad = elevated; others = low), **not** from officer-assessed urgency. Only 34 clips are expected elevated and 58 low, so one or two clips move the percentages a lot. ASR transcription is imperfect and the keyword list cannot understand context, negation or paraphrased distress. This evaluates whether a supplementary keyword cue adds value; it does not validate it on real calls.

## Summary metrics

Predicted **elevated** = acoustic urgency Medium/High, or keyword cue Yes, depending on the row. The acoustic-only row reproduces the existing validation (sensitivity 41.2%, specificity 84.5%).

| Subset | n (elev/low) | Acoustic only sens / spec | Keyword only sens / spec | Combined OR sens / spec | Combined AND sens / spec | Keyword positive |
|---|---:|---:|---:|---:|---:|---:|
| All labelled clips | 92 (34/58) | 41.2% / 84.5% | 0.0% / 100.0% | 41.2% / 84.5% | 0.0% / 100.0% | 0/92 |
| Hindi/Urdu acted (Rasa) | 36 (18/18) | 61.1% / 77.8% | 0.0% / 100.0% | 61.1% / 77.8% | 0.0% / 100.0% | 0/36 |
| Hindi narration (Vaani, weak tags) | 32 (16/16) | 18.8% / 87.5% | 0.0% / 100.0% | 18.8% / 87.5% | 0.0% / 100.0% | 0/32 |
| Marathi read (FLEURS, neutral) | 24 (0/24) | n/a / 87.5% | n/a / 100.0% | n/a / 87.5% | n/a / 100.0% | 0/24 |

Pooled change from adding keyword detection (combined OR vs acoustic-only): sensitivity +0.0 pp (absolute), specificity +0.0 pp (absolute).

Detailed pooled counts (TP/FP/TN/FN):

- **Acoustic only:** 14/9/49/20 (sensitivity 41.2%, specificity 84.5%, precision 60.9%, F1 49.1%)
- **Keyword only:** 0/0/58/34 (sensitivity 0.0%, specificity 100.0%, precision n/a, F1 n/a)
- **Combined OR:** 14/9/49/20 (sensitivity 41.2%, specificity 84.5%, precision 60.9%, F1 49.1%)
- **Combined AND:** 0/0/58/34 (sensitivity 0.0%, specificity 100.0%, precision n/a, F1 n/a)

## What happened

- **ASR coverage:** 92/92 labelled clips transcribed; 0 empty transcript(s); 0 error(s). ASR wall time median 6.4 s/clip (range 3.8-741.5 s) for clip durations 2.9-15.3 s on this CPU.
- **Keyword positives:** 0/92 labelled clips (0/34 elevated, 0/58 low expected). Acoustic-only flagged 14/34 elevated and 9/58 low.
- **Matched categories (clip counts):** none

### Keyword matches / combined-OR differences

- No keyword-positive clip changed the elevation decision.

## Reference: keyword terms

Keyword matching is pure-string, boundary-safe and covers Hindi, Marathi, common Hinglish/Marathi romanisation and English loanwords. Categories: cyber_fraud, danger_emergency, fear_panic, help_pleading, police_legal, threat_violence.

## Limitations

- **ASR errors:** Whisper can mis-transcribe Hindi/Marathi, Urdu/Hinglish, names, dialects and noisy phone audio. A missed keyword or a hallucinated phrase changes the cue. A `No` cue does not mean the call is safe. Tested here on studio/read/audiobook clips, not phone-quality calls.
- **Lexicon coverage/context:** only literal cues in the list are detected; paraphrase, sarcasm, negation, implied threats and code-mixed slang are missed. Keyword false positives are possible (e.g. quoting or negating a word).
- **Small non-operational sample:** 92 clips, 34 expected elevated, labels derived from emotion tags, not officer-assessed urgency; no real cybercrime calls; no Marathi emotion-labelled distress clips.
- **Not a replacement for human judgment:** the keyword cue is shown separately from the acoustic urgency score and is never merged into the numeric score. Keep human review.

## Reproduce

```powershell
python -m pip install transformers torch   # already present in the model environment
python evaluation/evaluate_keyword_cues.py
```

