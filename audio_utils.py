"""
Audio helpers: decode with ffmpeg, window, silence-gate, and measure features.

Uploaded audio is written to a temporary file ONLY so ffmpeg can read it, and
that file is always deleted in a `finally` block (privacy: no audio is kept).
Only numpy is needed for the feature measurements (no librosa).
"""
import os
import subprocess
import tempfile

import numpy as np

import config


class AudioError(Exception):
    """Raised for bad or unreadable audio. The message is safe to show to the user."""


def decode_to_mono16k(raw_bytes, suffix):
    """Decode any ffmpeg-supported audio bytes to float32 mono 16 kHz. Temp file is always removed."""
    fd, path = tempfile.mkstemp(prefix="sera_in_", suffix="." + suffix.lstrip("."))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw_bytes)
        cmd = [config.FFMPEG_BIN, "-v", "error", "-nostdin", "-i", path,
               "-t", str(config.MAX_AUDIO_S + 1),
               "-vn", "-ac", "1", "-ar", str(config.SAMPLE_RATE), "-f", "f32le", "pipe:1"]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=config.FFMPEG_TIMEOUT_S)
        except FileNotFoundError:
            raise AudioError("ffmpeg was not found on the server. Install ffmpeg and add it to PATH (see README).")
        except subprocess.TimeoutExpired:
            raise AudioError("Decoding the audio took too long.")
        if proc.returncode != 0 or not proc.stdout:
            raise AudioError("This file could not be decoded as audio.")
        samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    if samples.size < config.MIN_AUDIO_S * config.SAMPLE_RATE:
        raise AudioError("The audio is too short (minimum %.0f second)." % config.MIN_AUDIO_S)
    if samples.size > config.MAX_AUDIO_S * config.SAMPLE_RATE:
        raise AudioError("The audio is too long (maximum %d minutes)." % (config.MAX_AUDIO_S // 60))
    return samples


def wav_bytes_to_samples(wav_bytes):
    """Parse a 16-bit PCM mono WAV (as sent by the live AudioWorklet client) without ffmpeg."""
    import io
    import wave
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as w:
            if w.getsampwidth() != 2 or w.getnchannels() != 1:
                raise AudioError("Live audio must be 16-bit mono WAV.")
            if w.getframerate() != config.SAMPLE_RATE:
                raise AudioError("Live audio must be %d Hz." % config.SAMPLE_RATE)
            frames = w.readframes(w.getnframes())
    except (wave.Error, EOFError):
        raise AudioError("Invalid WAV window.")
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0


def frame_levels_dbfs(x):
    """RMS level (dBFS) of consecutive 25 ms frames."""
    n = int(config.FRAME_S * config.SAMPLE_RATE)
    count = len(x) // n
    if count == 0:
        return np.array([-120.0])
    frames = x[: count * n].reshape(count, n)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    return 20.0 * np.log10(rms + 1e-12)


def voiced_fraction(x):
    levels = frame_levels_dbfs(x)
    return float(np.mean(levels > config.SILENCE_DBFS))


def is_silent(x):
    return voiced_fraction(x) < config.MIN_VOICED_FRACTION


def make_windows(n_samples):
    """List of (start_sample, end_sample). The last window is kept if it has at least MIN_AUDIO_S."""
    win = int(config.WINDOW_S * config.SAMPLE_RATE)
    hop = int(config.HOP_S * config.SAMPLE_RATE)
    min_len = int(config.MIN_AUDIO_S * config.SAMPLE_RATE)
    out = []
    start = 0
    while start < n_samples:
        end = min(start + win, n_samples)
        if end - start >= min_len:
            out.append((start, end))
        if end >= n_samples:
            break
        start += hop
    return out


def _f0_autocorr(frame, sr):
    """Very small autocorrelation pitch estimator. Returns Hz or None."""
    frame = frame - np.mean(frame)
    if np.max(np.abs(frame)) < 1e-4:
        return None
    lag_min = int(sr / config.PITCH_FMAX)
    lag_max = int(sr / config.PITCH_FMIN)
    if lag_max >= len(frame):
        return None
    ac = np.correlate(frame, frame, mode="full")[len(frame) - 1:]
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    seg = ac[lag_min:lag_max]
    lag = int(np.argmax(seg)) + lag_min
    if ac[lag] < 0.30:          # weak periodicity => unvoiced
        return None
    return sr / lag


def measure_features(x):
    """
    Measured acoustic features for the 'nervousness' panel.
    These are MEASUREMENTS, not validated indicators of nervousness.
    Returns a dict, or None values when there is not enough voiced speech.
    """
    sr = config.SAMPLE_RATE
    levels = frame_levels_dbfs(x)
    voiced = levels > config.SILENCE_DBFS
    duration = len(x) / sr
    voiced_s = float(np.sum(voiced)) * config.FRAME_S
    result = {
        "pitchVariationSemitones": None,
        "speakingRateProxy": None,
        "pauseCount": None,
        "pauseRatio": None,
        "voicedSeconds": round(voiced_s, 2),
        "validated": False,
    }
    if voiced_s < config.MIN_VOICED_S_FOR_FEATURES:
        return result

    # pauses: silent gaps >= PAUSE_MIN_S located between voiced frames
    idx = np.where(voiced)[0]
    first, last = idx[0], idx[-1]
    min_gap = int(round(config.PAUSE_MIN_S / config.FRAME_S))
    pauses, run = 0, 0
    pause_frames = 0
    for v in voiced[first:last + 1]:
        if not v:
            run += 1
        else:
            if run >= min_gap:
                pauses += 1
                pause_frames += run
            run = 0
    span = (last - first + 1) * config.FRAME_S
    result["pauseCount"] = int(pauses)
    result["pauseRatio"] = round(pause_frames * config.FRAME_S / span, 3) if span > 0 else 0.0

    # speaking-rate proxy: energy-envelope peaks per second of voiced speech
    # (roughly syllable-like bursts; NOT a word or syllable count)
    env = np.convolve(levels, np.ones(3) / 3.0, mode="same")
    thr = max(config.SILENCE_DBFS, float(np.percentile(env[voiced], 40)))
    peaks = 0
    for i in range(1, len(env) - 1):
        if env[i] > thr and env[i] >= env[i - 1] and env[i] > env[i + 1]:
            peaks += 1
    result["speakingRateProxy"] = round(peaks / voiced_s, 2)

    # pitch variation: std-dev of f0 in semitones over voiced frames (40 ms, 20 ms hop)
    n = int(0.040 * sr)
    hop = int(0.020 * sr)
    f0s = []
    for s in range(0, len(x) - n, hop):
        f = x[s:s + n]
        if 20 * np.log10(np.sqrt(np.mean(f ** 2)) + 1e-12) < config.SILENCE_DBFS:
            continue
        f0 = _f0_autocorr(f, sr)
        if f0:
            f0s.append(f0)
    if len(f0s) >= 20:
        semis = 12.0 * np.log2(np.array(f0s) / np.median(f0s))
        result["pitchVariationSemitones"] = round(float(np.std(semis)), 2)
    return result
