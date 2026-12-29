# Transcription + keyword-cue evaluation on the validation clips

Generated on 2026-12-29 by `evaluation/evaluate_keyword_cues.py` from `evaluation/data/validation_raw.json` and the ASR cache.  
ASR model: `openai/whisper-small` (Hugging Face Transformers, CPU, lazy-loaded).  
Same 92 labelled clips as `validate_urgency.py` (`expected` = elevated or low; the 16 mixed-tone Indian-English clips are excluded, exactly as in the acoustic screening metrics).

> **Read this first.** These are public **acted, audiobook and read** clips, not real cybercrime calls. The `expected` label is derived from each dataset's emotion tag (angry/fearful/sad = elevated; others = low), **not** from officer-assessed urgency or distress vocabulary. Only 34 clips are expected elevated and 58 low, so one or two clips move the percentages a lot. ASR transcription is imperfect (including language/script misdetection) and the keyword list cannot understand context, negation or paraphrased distress. **This 0/92 result is not evidence that keyword cues are ineffective: the cue is unvalidated, not disproven.** A meaningful test needs clips labelled for actual distress language present; see the root-cause summary in the README (Step 6) and Limitations below.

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

- **Unvalidated, not disproven:** the 0/92 result on these 92 clips is not a clean test of keyword-cue viability. The `expected` label is an emotion/prosody tag, not a label for whether distress language is present; many elevated clips are acted/audiobook sad or angry speech with ordinary wording. The cue remains experimental and unvalidated.
- **ASR language misdetection (correctness bug):** `SERA_ASR_LANGUAGE` defaults to auto. Measured on the 92 clips, 11/32 Vaani Hindi clips were detected as Urdu and came out fully in Urdu script (6 more had stray Arabic-script characters mixed into Devanagari); 2/24 FLEURS Marathi clips were detected as Hindi; all 34 Rasa `ur` clips were detected as Hindi. The Devanagari/romanised lexicon cannot match Urdu-script output. Forcing `hi` on sample Vaani clips restored Devanagari but left many word errors; forcing `mr` on the misdetected FLEURS clips did not fix their garbled text. A small language-hint / per-clip language-selection fix is worth doing for correctness, independently of keyword-cue viability; it has not been applied to this recorded evaluation.
- **ASR errors and performance outlier:** Whisper can mis-transcribe Hindi/Marathi, Urdu/Hinglish, names, dialects and noisy phone audio. Observed failures included merged words (`मत मारो` -> `मत्मारो`), spelling substitutions (`डर` -> `दर`, `बेचैन` -> `भे चैं`, `मदत` -> `मडत`), a 15.3 s clip truncated to five words, and mixed scripts. One clip (`fleurs_mr_00298.wav`) took **741.5 s** on this CPU (other 91 clips: 3.8-19.9 s; median 6.4 s/clip) with no error reported - a known latency/performance issue for a live/optional layer. A missed keyword or hallucinated phrase changes the cue; a `No` cue does not mean the call is safe.
- **Lexicon coverage/context:** only literal cues in the list are detected; paraphrase, sarcasm, negation, implied threats and code-mixed slang are missed. On the 55 Vaani/FLEURS clips with official reference text, running the matcher on the **reference transcript** (bypassing ASR) yielded only 1/16 elevated hits and 4/39 low false positives: `बदनाम` in the sense 'I am being defamed', `डर`/`भय` in ordinary narrative/rhetorical sentences, and `मदत` ('help') in neutral 'can I help you?' Marathi sentences.
- **Small non-operational sample:** 92 clips, 34 expected elevated, labels derived from emotion tags, not officer-assessed urgency; no real cybercrime calls; no Marathi emotion-labelled distress clips. A meaningful test needs a dataset labelled for actual distress language present (pleas, threats, fear/panic wording, with context and negation).
- **Not a replacement for human judgment:** the keyword cue is shown separately from the acoustic urgency score and is never merged into the numeric score. Keep human review.

## Reproduce

```powershell
python -m pip install transformers torch   # already present in the model environment
python evaluation/evaluate_keyword_cues.py
```

