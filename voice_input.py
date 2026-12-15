"""Voice questions for PadhaiMitra: microphone recording + local Whisper.

Uses sounddevice to record and the Hugging Face Whisper-tiny pipeline
(downloads ~75 MB on first use, then fully offline). Heavy imports are lazy
so the text-cleaning helper can be unit-tested anywhere.
"""

import re
import wave


def clean_question(transcript):
    """Normalize a spoken transcript into a question string."""
    text = " ".join(str(transcript or "").split()).strip()
    # Whisper hallucinates "..." / punctuation rows on silence - drop those.
    text = re.sub(r"\.{2,}", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" .!?")
    if not text or text.lower() in ("thank you", "thanks"):
        return ""
    if text[-1] not in ".?":
        text += "?"
    return text


def record_audio(seconds=5, sample_rate=16000, path="/tmp/padhai_voice.wav"):
    """Record `seconds` from the default microphone to a WAV file. Returns path."""
    try:
        import numpy as np
        import sounddevice as sd
    except Exception as exc:
        raise RuntimeError(
            "Microphone library unavailable (pip install sounddevice). "
            f"Original error: {type(exc).__name__}: {exc}"
        ) from exc
    try:
        recording = sd.rec(int(seconds * sample_rate), samplerate=sample_rate, channels=1, dtype="float32")
        sd.wait()
    except Exception as exc:
        raise RuntimeError(
            "Could not record from the microphone. Check terminal microphone "
            f"permission. Original error: {type(exc).__name__}: {exc}"
        ) from exc
    int16 = (np.clip(recording.flatten(), -1, 1) * 32767).astype("int16")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16.tobytes())
    return path


def _read_wav_float(path):
    """Decode a PCM WAV to a float32 mono array (stdlib only).

    Passing an array to the Whisper pipeline avoids its ffmpeg dependency
    (transformers shells out to `ffmpeg` when given a filename).
    """
    import numpy as np

    with wave.open(path, "rb") as wf:
        channels, width, rate, frames = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
        raw = wf.readframes(frames)
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
    audio = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if width == 1:
        audio = (audio - 128) / 128
    elif width == 2:
        audio = audio / 32768
    else:
        audio = audio / 2147483648
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, rate


def transcribe_file(path):
    """Transcribe a WAV file with local Whisper-tiny."""
    from transformers import pipeline

    audio, rate = _read_wav_float(path)
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-tiny")
    result = asr({"raw": audio, "sampling_rate": rate})
    return str(result.get("text", "")).strip()


def is_silent(path, rms_threshold=0.01):
    """True if the WAV audio is essentially silence (Whisper hallucinates on silence)."""
    audio, _rate = _read_wav_float(path)
    if audio.size == 0:
        return True
    rms = float((audio.astype(float) ** 2).mean() ** 0.5)
    return rms < rms_threshold


def listen(seconds=5):
    """Record then transcribe. Returns '' for silence instead of hallucinations."""
    path = record_audio(seconds=seconds)
    if is_silent(path):
        return ""
    return clean_question(transcribe_file(path))
