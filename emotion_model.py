"""
Speech emotion model wrapper: emotion2vec+ base through FunASR.

emotion2vec+ returns 9 classes. FunASR labels can look like "生气/angry"
(Chinese/English), so we keep only the English part and map it to a fixed set
of canonical names. FunASR is imported lazily so that the label-mapping and
urgency logic can be tested without installing the model.
"""
import logging
import os
import tempfile
import threading

import numpy as np

import config

log = logging.getLogger("sera.model")

CANONICAL = ["angry", "disgusted", "fearful", "happy", "neutral", "other", "sad", "surprised", "unknown"]

# canonical name -> short code used by the frontend
SHORT = {
    "angry": "ang", "disgusted": "dis", "fearful": "fea", "happy": "hap",
    "neutral": "neu", "other": "oth", "sad": "sad", "surprised": "sur", "unknown": "unk",
}

_ALIASES = {
    "angry": "angry", "anger": "angry",
    "disgusted": "disgusted", "disgust": "disgusted",
    "fearful": "fearful", "fear": "fearful", "afraid": "fearful",
    "happy": "happy", "happiness": "happy",
    "neutral": "neutral",
    "other": "other", "others": "other",
    "sad": "sad", "sadness": "sad",
    "surprised": "surprised", "surprise": "surprised",
    "unknown": "unknown", "<unk>": "unknown", "unk": "unknown",
}


def normalise_label(raw):
    """'生气/angry' -> 'angry'; '<unk>' -> 'unknown'; anything unexpected -> 'unknown'."""
    text = str(raw).strip().lower()
    english = text.split("/")[-1].strip()
    return _ALIASES.get(english, "unknown")


def map_scores(labels, scores):
    """Turn FunASR labels+scores into {canonical_name: probability}. Always returns every canonical key."""
    out = {name: 0.0 for name in CANONICAL}
    for lab, sc in zip(labels, scores):
        out[normalise_label(lab)] += float(sc)
    total = sum(out.values())
    if total > 0:
        out = {k: v / total for k, v in out.items()}
    return out


class EmotionModel:
    def __init__(self):
        self._model = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()   # one inference at a time (CPU prototype)

    @property
    def loaded(self):
        return self._model is not None

    def load(self):
        with self._load_lock:
            if self._model is not None:
                return
            from funasr import AutoModel  # imported here on purpose (heavy)
            log.info("Loading model %s (hub=%s) ...", config.MODEL_ID, config.MODEL_HUB)
            self._model = AutoModel(model=config.MODEL_ID, hub=config.MODEL_HUB, disable_update=True)
            log.info("Model loaded.")

    def predict(self, samples):
        """samples: float32 mono 16 kHz array. Returns {canonical_name: probability}."""
        if self._model is None:
            self.load()
        x = np.asarray(samples, dtype=np.float32)
        with self._infer_lock:
            try:
                rec = self._model.generate(x, granularity="utterance", extract_embedding=False, disable_pbar=True)
            except Exception as first_error:  # fall back to a short-lived temp WAV
                log.warning("Array input failed (%s); retrying with a temporary WAV.", first_error)
                rec = self._generate_via_tempfile(x)
        item = rec[0]
        return map_scores(item["labels"], item["scores"])

    def _generate_via_tempfile(self, x):
        import wave
        tmpdir = tempfile.mkdtemp(prefix="sera_win_")
        path = os.path.join(tmpdir, "w.wav")
        try:
            pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(config.SAMPLE_RATE)
                w.writeframes(pcm)
            return self._model.generate(path, granularity="utterance", extract_embedding=False, disable_pbar=True)
        finally:
            try:
                os.remove(path)
                os.rmdir(tmpdir)
            except OSError:
                pass
