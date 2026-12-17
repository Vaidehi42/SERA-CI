# Sera-CI

**Real-time speech emotion analysis to help prioritise cybercrime calls.**

A college engineering prototype. It analyses live or recorded speech, estimates emotional signals and gives an urgency level so a human officer can decide which call to hear first.

> Predictions are indicative signals only. They are not evidence of intention, honesty or guilt. A human always makes the decision.

## Features

- Live microphone analysis (4-second windows, updated every 2 seconds)
- WAV / MP3 upload with a clickable call timeline
- Emotion labels from the pretrained [emotion2vec+ base](https://huggingface.co/emotion2vec/emotion2vec_plus_base) model, run locally on CPU
- Urgency score (0–100) based on sustained fear, anger and sadness
- Combined distress score, plus measured pitch variation, speaking rate and pauses (not validated)
- Dashboard and history stored in the browser (analysis details only)

## How it works

Browser → Flask + Socket.IO → ffmpeg decode → 4-second windows → emotion2vec+ → urgency rules → results

Weights and thresholds are in `config.py`. High is 55 or more, Medium 30–54. They are chosen by hand, not tuned on real call data. Clips too short to show a sustained pattern are limited to Medium.

## Setup (Windows)

Needs Python 3.11 and ffmpeg.

```powershell
winget install Python.Python.3.11
winget install Gyan.FFmpeg
```

Reopen PowerShell in the project folder:

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\activate
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000. Do not open `index.html` directly. The first start downloads the model.

## Evaluation

140 clips from [RAVDESS](https://zenodo.org/records/1188976) (20 per emotion):

| Emotion | Correct | Recall |
|---|---|---|
| Angry | 20/20 | 100% |
| Sad | 20/20 | 100% |
| Disgusted | 20/20 | 100% |
| Neutral | 19/20 | 95% |
| Surprised | 19/20 | 95% |
| Happy | 18/20 | 90% |
| Fearful | 16/20 | 80% |
| **Total** | **132/140** | **94.3%** |

Reproduce with `python evaluate_ravdess.py --data <RAVDESS folder> --limit 20`.

## Limitations

- RAVDESS is acted, studio-recorded North American English. Real calls are likely to be harder.
- Not validated on Hindi, Marathi, Indian accents or phone-quality audio.
- The evaluation covers emotion labels only, not the urgency score.
- The model has no "nervousness" or "distress" class.
- No login or access control yet. Run it locally only.

## Planned

- Officer login with hashed passwords
- Database history
- Officer override of urgency, with an audit log

## Credits

Built with AI assistance (Gen Spark and Claude). Uses emotion2vec+ through FunASR; see the model page for its terms. RAVDESS audio is not included in this repository.
