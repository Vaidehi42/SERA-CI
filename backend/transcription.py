"""
Optional transcription + keyword-cue layer (supplementary signal).

This module is deliberately separate from the acoustic emotion pipeline:
  * it lazy-loads a multilingual Whisper model through Hugging Face
    Transformers only when transcription is enabled and first used;
  * it never raises into the emotion/urgency code path;
  * keyword matching is pure Python and unit-testable without a model.

The keyword cue is NOT added to the acoustic urgency score. It is returned
separately so officers can see the two signals come from different sources.

Evaluation status: EXPERIMENTAL AND UNVALIDATED on real distress language.
On the 92-clip public acted/read validation set this produced 0 keyword hits;
root-cause review found Whisper auto-language misdetection (including Hindi
audio emitted in Urdu script), ASR word/spacing/truncation errors, one 741.5 s
outlier, and that the validation labels are emotion-prosody tags rather than
distress-vocabulary labels. That result is not treated as proof keyword cues
are ineffective; a meaningful test needs clips labelled for actual distress
language present.

Accuracy caveat: automatic speech recognition for Hindi/Marathi (and
Urdu/Hinglish or noisy phone audio) makes mistakes, including choosing the
wrong language/script, and a fixed word list cannot understand context,
negation or paraphrased distress. A "No" keyword cue does not mean a call is
safe. This is a supplementary cue only, never a replacement for human judgment.
"""
import logging
import queue
import re
import threading
import time
import unicodedata

import numpy as np

import config

log = logging.getLogger("sera.transcription")

NOTE = ("Experimental, unvalidated supplementary signal from automatic speech recognition "
        "(ASR). ASR can mis-transcribe Hindi/Marathi or choose the wrong language/script, and "
        "a keyword list cannot understand context or paraphrasing. A 'No' cue does not mean "
        "the call is safe. This is separate from the acoustic urgency score and is not a "
        "replacement for human judgment.")

MODEL_NOTE = ("Experimental, unvalidated keyword cue from an ASR transcript. Hindi/Marathi "
              "transcription can contain errors; treat this as a supplementary cue, not "
              "evidence or a replacement for human judgment.")

# ---------------------------------------------------------------- keywords ---
# Conservative word/phrase lists for Hindi, Marathi, common Hinglish/Marathi
# romanisation and English loanwords. Exact word/phrase boundaries are used so
# short words do not match inside longer ones. Terms are intentionally limited
# to explicit help/pleading, fear/panic, threat/violence, danger/emergency,
# police/legal and cyber-fraud cues to keep false positives down.
KEYWORD_GROUPS = {
    "help_pleading": [
        # Hindi (Devanagari)
        "मदद", "मदद करो", "मदद कीजिए", "मदद करें", "मदद चाहिए", "सहायता",
        "बचाओ", "बचाओ मुझे", "मुझे बचाओ", "रहम", "दया", "कृपया", "प्लीज़", "प्लीज",
        "गुहार", "फरियाद", "छोड़ दो", "छोड़ो", "मुझे छोड़ दो", "मुझे छोड़ो",
        "जाने दो", "मुझे जाने दो", "मत मारो", "मुझे मत मारो", "नहीं मारो",
        # Marathi (Devanagari)
        "मदत", "मदत करा", "मदतीसाठी", "मला मदत", "वाचवा", "वाचवा मला",
        "मला वाचवा", "सोडा", "मला सोडा", "सोड मला", "गुहार", "तक्रार",
        # Romanised Hindi / Hinglish
        "help", "help me", "please help", "please", "save me", "bachao",
        "bachaao", "mujhe bachao", "bachao mujhe", "madad", "madad karo",
        "madad kijiye", "sahayata", "raham", "daya", "kripya", "chhodo",
        "chodo", "mujhe chhodo", "mujhe chodo", "jane do", "mat maro",
        "mujhe mat maro",
        # Romanised Marathi
        "madat", "madat kara", "vachva", "vachva mala", "mala vachva",
        "mala soda", "soda",
    ],
    "fear_panic": [
        "डर", "डर लग", "डर लग रहा", "डरा हुआ", "डरी हुई", "घबरा", "घबराहट",
        "घबराया", "घबराई", "बेचैन", "सहमा", "सहमी", "खौफ", "भय", "आतंक",
        "दहशत", "कांप", "मरने", "मर जाऊंगा", "मर जाऊँगा", "जान बचाओ",
        "जान का खतरा", "खतरा", "खतरे में", "मुसीबत", "आपदा", "संकट",
        "भीती", "घाबर", "घाबरले", "घाबरली", "घाबरा", "धास्ती", "धोका",
        "धोक्यात", "धोका आहे", "अडचणीत", "अडकले", "काळजी वाटते", "थरथर",
        "कापत",
        "dar", "darr", "dar lag", "dar lag raha", "dara hua", "ghabra",
        "ghabrahat", "ghabraya", "khatra", "khatre mein", "khatre me",
        "musibat", "sankat", "i am scared", "i'm scared", "scared", "afraid",
        "bhiti", "bhay", "ghabar", "ghabarle", "ghabarli", "dhasti", "dhoka",
        "dhokyat", "sankat", "tharthar",
    ],
    "threat_violence": [
        "धमकी", "धमकी दे", "धमकाया", "मार दूंगा", "मार डालूंगा", "मार डालेंगे",
        "जान से मार", "जान ले लूंगा", "खत्म कर दूंगा", "खून", "खून कर",
        "कत्ल", "हत्या", "चाकू", "बंदूक", "हथियार", "पिस्तौल", "गोली",
        "हमला", "हमलावर", "बम", "धमाका", "विस्फोट", "जहर", "ज़हर",
        "आत्महत्या", "फिरौती", "फ़िरौती", "बदला", "ब्लैकमेल", "बदनाम",
        "वायरल कर", "तोड़ दूंगा", "जला दूंगा", "घर जला",
        "धमकावले", "धमकावत", "मारून टाकेन", "मारून टाकतो", "ठार मारेन",
        "संपवून टाकेन", "जिवाला मार", "खून करेन", "सुरा", "पिस्तूल",
        "हत्यार", "शस्त्र", "गोळी", "हल्ला", "हल्ला केला", "बॉम्ब", "स्फोट",
        "विष", "जहर", "आत्महत्या", "खंडणी", "फिरौती", "बदला", "ब्लॅकमेल",
        "बदनाम", "व्हायरल", "घर जाळेन", "जाळून टाकेन",
        "dhamki", "dhamaki", "dhamki di", "maar dunga", "mar dunga",
        "maar dalunga", "mar dalunga", "jaan se maar", "khoon", "khun",
        "katal", "hatya", "chaku", "bandook", "banduk", "hathiyar",
        "pistool", "goli", "hamla", "hamlawar", "bomb", "dhamaka",
        "visphot", "zeher", "zahar", "aatmaghatya", "atmahatya", "firauti",
        "firouti", "badla", "blackmail", "badnam", "viral", "kill",
        "kill you", "i will kill", "murder", "threat", "threatened",
        "dhamkavle", "marun taken", "thar marun", "khun", "hatya", "sura",
        "hathiyar", "shastra", "halla", "halla kela", "sphot", "vish",
        "jahar", "khandani", "firauti", "badnam", "viral",
    ],
    "danger_emergency": [
        "आग", "आग लगी", "दुर्घटना", "हादसा", "एक्सीडेंट", "बचाव",
        "बचाव दल", "एम्बुलेंस", "अस्पताल", "खून निकल", "बेहोश", "सांस नहीं",
        "दम घुट", "आपातकाल", "इमरजेंसी", "मदद चाहिए",
        "आग लागली", "अपघात", "रुग्णालय", "दवाखाना", "रक्त", "बेशुद्ध",
        "श्वास", "आपत्काल", "मदत हवी",
        "aag", "aag lagi", "durghatna", "hadsa", "accident", "bachav",
        "ambulance", "aspatal", "behosh", "saans", "emergency", "police",
        "call police", "fire", "apaghat", "rughnalay", "davakhana", "rakt",
        "beshudh", "shwas", "apatkal", "aag lagli",
    ],
    "police_legal": [
        "पुलिस", "पुलिस को बुलाओ", "पुलिस बुलाओ", "पुलिस को बताओ",
        "पुलिस को कॉल", "एफआईआर", "एफ़आईआर", "शिकायत", "तहरीर",
        "वकील", "कोर्ट", "अदालत", "मुकदमा", "केस दर्ज", "गिरफ्तार", "हिरासत",
        "इंसाफ", "न्याय",
        "पोलीस", "पोलिस", "पोलिसांना बोलवा", "पोलीस बोलवा", "पोलिसांना कळवा",
        "न्यायालय", "खटला", "अटक", "तक्रार",
        "pulis", "police", "police ko bulao", "police bulao", "fir",
        "shikayat", "vakil", "court", "adalat", "mukadma",
        "giraftar", "insaaf", "nyay", "polis", "polisanna bolva",
        "police bolva", "nyayalay", "khatla", "atak", "takrar", "lawyer",
        "complaint",
    ],
    "cyber_fraud": [
        "ठगी", "धोखाधड़ी", "फ्रॉड", "ठग लिया", "पैसे काट", "खाते से पैसे",
        "ओटीपी", "ओटीपी बताओ", "बैंक खाता", "सिम बंद", "फोटो वायरल",
        "वीडियो वायरल", "मेरी फोटो", "मेरा वीडियो", "बदनाम करूंगा",
        "तस्वीरें वायरल", "पैसे भेजो", "पैसे दो",
        "फसवणूक", "फसवले", "फसवणूक झाली", "पैसे काढले", "खात्यातून पैसे",
        "बँक खाते", "फोटो व्हायरल", "व्हिडिओ व्हायरल", "बदनाम करेन",
        "पैसे पाठवा", "पैसे द्या",
        "thagi", "dhokhadhadi", "fraud", "otp", "bank account",
        "paise bhejo", "paise do", "photo viral", "video viral",
        "mere photo", "mera video", "fasavnuk", "fasavle", "paise kadhle",
        "khate madhun paise", "bank khate", "paise pathva", "paise dya",
    ],
}

_WORD_CHARS = r"\w\u0900-\u097F"
_BOUNDARY_BEFORE = r"(?<![" + _WORD_CHARS + r"])"
_BOUNDARY_AFTER = r"(?![" + _WORD_CHARS + r"])"
_PUNCT_RE = re.compile(r"[^\w\u0900-\u097F]+", re.UNICODE)


def normalise_text(text):
    """NFC normalise, lowercase, remove nukta/ZWJ variants and collapse punctuation."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text)).lower()
    # Common nukta / zero-width variations would otherwise split exact matches.
    for ch in ("\u093c", "\u200c", "\u200d", "\ufeff"):
        s = s.replace(ch, "")
    s = s.replace("।", " ").replace("॥", " ")
    s = _PUNCT_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def _build_rules():
    rules = []
    seen = set()
    for category, terms in KEYWORD_GROUPS.items():
        for term in terms:
            norm = normalise_text(term)
            if not norm or norm in seen:
                continue
            seen.add(norm)
            pattern = re.compile(_BOUNDARY_BEFORE + re.escape(norm) + _BOUNDARY_AFTER)
            rules.append((term, norm, category, pattern))
    # Longer phrases first so a phrase is not reported only as its first word.
    rules.sort(key=lambda item: len(item[1]), reverse=True)
    return rules


_RULES = _build_rules()


def match_keywords(text):
    """Return a de-duplicated list of {term, category} matched in the transcript."""
    norm = normalise_text(text)
    if not norm:
        return []
    matches = []
    seen_terms = set()
    for original, norm_term, category, pattern in _RULES:
        if norm_term in seen_terms:
            continue
        if pattern.search(norm):
            seen_terms.add(norm_term)
            matches.append({"term": original, "category": category})
    # Stable category-then-term order for display/tests.
    matches.sort(key=lambda m: (m["category"], m["term"]))
    return matches


def cue_from_text(text, language=None, model=None, latency_ms=None, enabled=True):
    """Build the top-level keywordCue object from a transcript."""
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    matches = match_keywords(clean)
    categories = sorted({m["category"] for m in matches})
    cue = {
        "enabled": bool(enabled),
        "available": True,
        "pending": False,
        "concern": bool(matches),
        "label": "Yes" if matches else "No",
        "categories": categories,
        "matches": [m["term"] for m in matches],
        "matchDetails": matches,
        "text": clean,
        "language": language or "auto",
        "model": model or config.TRANSCRIPTION_MODEL,
        "note": MODEL_NOTE,
    }
    if latency_ms is not None:
        cue["latencyMs"] = int(latency_ms)
    return cue


def unavailable_cue(reason="disabled", error=None, enabled=None, pending=False):
    en = config.TRANSCRIPTION_ENABLED if enabled is None else bool(enabled)
    label = "Processing" if pending else "Not assessed"
    cue = {
        "enabled": en,
        "available": False,
        "pending": bool(pending),
        "concern": None,
        "label": label,
        "categories": [],
        "matches": [],
        "matchDetails": [],
        "text": "",
        "language": None,
        "model": config.TRANSCRIPTION_MODEL if en else None,
        "reason": reason,
        "note": NOTE,
    }
    if error:
        cue["error"] = error
    return cue


class Transcriber:
    """Lazy, thread-safe wrapper around a Hugging Face Whisper model."""

    def __init__(self, enabled=None, model_name=None, language=None):
        self.enabled = config.TRANSCRIPTION_ENABLED if enabled is None else bool(enabled)
        self.model_name = model_name or config.TRANSCRIPTION_MODEL
        self.language = (config.TRANSCRIPTION_LANGUAGE if language is None else language) or None
        self._lock = threading.Lock()
        self._loaded = False
        self._load_error = None
        self._model = None
        self._processor = None
        self._torch = None

    @property
    def loaded(self):
        return self._loaded and self._model is not None

    @property
    def error(self):
        return self._load_error

    def status(self):
        return {
            "enabled": self.enabled,
            "available": self.loaded,
            "model": self.model_name if self.enabled else None,
            "language": self.language or "auto",
            "error": self._load_error,
        }

    def _load_locked(self):
        if self.loaded:
            return True
        if self._load_error is not None:
            return False
        try:
            import torch
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
            self._processor = WhisperProcessor.from_pretrained(self.model_name)
            self._model = WhisperForConditionalGeneration.from_pretrained(self.model_name)
            self._model.eval()
            self._torch = torch
            self._loaded = True
            self._load_error = None
            return True
        except Exception as e:  # noqa: BLE001 - optional feature must not crash the app
            self._load_error = "%s: %s" % (type(e).__name__, e)
            log.exception("Transcription model could not be loaded (%s)", self.model_name)
            self._loaded = False
            self._model = None
            self._processor = None
            return False

    def transcribe(self, samples):
        """Transcribe float32 mono 16 kHz samples -> keywordCue dict. Never raises."""
        if not self.enabled:
            return unavailable_cue("disabled", enabled=False)
        if samples is None or len(samples) == 0:
            return unavailable_cue("no_audio", enabled=True)
        cue = unavailable_cue("unavailable", enabled=True)
        started = time.perf_counter()
        with self._lock:
            if not self._load_locked():
                cue["error"] = "Transcription model unavailable. Check the server log."
                cue["reason"] = "model_unavailable"
                return cue
            try:
                audio = np.asarray(samples, dtype=np.float32)
                sr = config.SAMPLE_RATE
                chunk_len = int(28 * sr)        # Whisper's input window is 30 s
                texts = []
                for start in range(0, len(audio), chunk_len):
                    chunk = audio[start:start + chunk_len]
                    if len(chunk) == 0:
                        continue
                    inputs = self._processor(chunk, sampling_rate=sr, return_tensors="pt")
                    features = inputs.input_features
                    gen_kwargs = {"max_new_tokens": 160, "num_beams": 1,
                                  "repetition_penalty": 1.2}
                    if self.language:
                        gen_kwargs["language"] = self.language
                        gen_kwargs["task"] = "transcribe"
                    with self._torch.inference_mode():
                        ids = self._model.generate(features, **gen_kwargs)
                    text = self._processor.batch_decode(
                        ids, skip_special_tokens=True,
                        clean_up_tokenization_spaces=False)[0].strip()
                    if text:
                        texts.append(text)
                transcript = " ".join(texts).strip()
                latency_ms = int((time.perf_counter() - started) * 1000)
                return cue_from_text(
                    transcript, language=self.language or "auto",
                    model=self.model_name, latency_ms=latency_ms, enabled=True)
            except Exception:  # noqa: BLE001
                log.exception("Transcription failed")
                cue["error"] = "Transcription failed on this audio."
                cue["reason"] = "transcription_error"
                return cue


_DEFAULT_TRANSCRIBER = None
_DEFAULT_LOCK = threading.Lock()


def get_transcriber():
    """Return the process-wide optional transcriber (configured from config)."""
    global _DEFAULT_TRANSCRIBER
    if _DEFAULT_TRANSCRIBER is None:
        with _DEFAULT_LOCK:
            if _DEFAULT_TRANSCRIBER is None:
                _DEFAULT_TRANSCRIBER = Transcriber()
    return _DEFAULT_TRANSCRIBER


def reset_transcriber_for_tests():
    global _DEFAULT_TRANSCRIBER
    with _DEFAULT_LOCK:
        _DEFAULT_TRANSCRIBER = None


def transcribe_window(samples, transcriber=None):
    """Public helper: waveform samples -> keywordCue (never raises)."""
    tr = transcriber or get_transcriber()
    try:
        return tr.transcribe(samples)
    except Exception as e:  # noqa: BLE001
        log.exception("Transcription wrapper failed")
        cue = unavailable_cue("error", enabled=bool(getattr(tr, "enabled", True)))
        cue["error"] = "%s: %s" % (type(e).__name__, e)
        return cue


class LiveTranscriptionQueue:
    """Single background ASR worker for live windows, with a bounded queue.

    The emotion result is emitted immediately; keyword results arrive later as
    separate events. If ASR is slower than the window cadence the oldest queued
    window is dropped so memory cannot grow without bound.
    """

    def __init__(self, callback, max_pending=2, transcriber=None):
        self.callback = callback
        self.max_pending = max(1, int(max_pending))
        self.transcriber = transcriber
        self._q = queue.Queue(maxsize=self.max_pending + 1)
        self._thread = None
        self._lock = threading.Lock()
        self.submitted = 0
        self.dropped = 0
        self.completed = 0

    def _ensure_thread(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name="sera-asr-live", daemon=True)
        self._thread.start()

    def submit(self, sid, seq, samples):
        item = (sid, seq, np.asarray(samples, dtype=np.float32).copy())
        with self._lock:
            self._ensure_thread()
            self.submitted += 1
            try:
                self._q.put_nowait(item)
            except queue.Full:
                # Drop the oldest pending window and keep the newest.
                try:
                    self._q.get_nowait()
                    self._q.task_done()
                    self.dropped += 1
                except queue.Empty:
                    pass
                try:
                    self._q.put_nowait(item)
                except queue.Full:
                    self.dropped += 1

    def _run(self):
        while True:
            sid, seq, samples = self._q.get()
            try:
                tr = self.transcriber or get_transcriber()
                cue = transcribe_window(samples, tr)
                try:
                    self.callback(sid, seq, cue)
                except Exception:  # noqa: BLE001
                    log.exception("Live transcription callback failed")
            finally:
                self.completed += 1
                self._q.task_done()
