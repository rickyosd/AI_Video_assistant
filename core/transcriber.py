import os
import tempfile

from dotenv import load_dotenv
from faster_whisper import WhisperModel
import numpy as np
from pydub import AudioSegment

# Load environment variables
load_dotenv(override=True)

# Windows PC with a D drive: keep everything there (same as before).
# Cloud / Linux: use the temp folder and the default model cache.
ON_WINDOWS_D = os.name == "nt" and os.path.exists("D:\\")

if ON_WINDOWS_D:
    BASE_DIR = r"D:\VideoAgent"
    MODEL_DIR = r"D:\hf_cache\whisper"
else:
    BASE_DIR = os.path.join(tempfile.gettempdir(), "VideoAgent")
    MODEL_DIR = None  # faster-whisper uses its default cache

DOWNLOAD_DIR = os.path.join(BASE_DIR, "downloads")
TEMP_DIR = os.path.join(BASE_DIR, "temp")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# Create directories automatically
for folder in [DOWNLOAD_DIR, TEMP_DIR, OUTPUT_DIR] + ([MODEL_DIR] if MODEL_DIR else []):
    os.makedirs(folder, exist_ok=True)

# Whisper configuration
MODEL_SIZE = os.getenv("WHISPER_MODEL", "base")
_model = None

WHISPER_LANG = {
    "english": "en", "en": "en", "en-in": "en",
    "bengali": "bn", "bangla": "bn", "bn": "bn", "bn-in": "bn",
    "hindi": "hi", "hi": "hi", "hi-in": "hi",
    "tamil": "ta", "ta": "ta", "ta-in": "ta",
    "telugu": "te", "te": "te", "te-in": "te",
}


def _get_model():
    """Load the Whisper model once, on first use."""
    global _model

    if _model is None:
        kwargs = {}
        if MODEL_DIR:
            kwargs["download_root"] = MODEL_DIR
        _model = WhisperModel(
            MODEL_SIZE,
            device="cpu",
            compute_type="int8",
            **kwargs,
        )

    return _model


def _load_audio(path):
    seg = (
        AudioSegment.from_file(path)
        .set_frame_rate(16000)
        .set_channels(1)
        .set_sample_width(2)
    )

    return (
        np.array(seg.get_array_of_samples())
        .astype(np.float32) / 32768.0
    )


def _run_whisper(audio, lang, duration, use_vad):
    segments, _ = _get_model().transcribe(
        audio,
        language=lang,
        beam_size=1,
        vad_filter=use_vad,
    )

    texts = []
    for seg in segments:
        texts.append(seg.text.strip())
        print(f"  {seg.end:.0f}s / {duration:.0f}s", flush=True)

    return texts


def transcribe(audio_path, language=None):

    if not os.path.exists(audio_path):
        raise FileNotFoundError(audio_path)

    if os.path.getsize(audio_path) == 0:
        raise ValueError("Audio file is empty!")

    lang = (
        WHISPER_LANG.get(language.strip().lower())
        if language else None
    )

    audio = _load_audio(audio_path)
    duration = len(audio) / 16000

    print(f"Audio length: {duration / 60:.1f} min", flush=True)

    texts = _run_whisper(audio, lang, duration, use_vad=True)

    # If the voice-activity filter removed everything, try once without it
    if not any(texts):
        print("VAD removed all speech, retrying without VAD...", flush=True)
        texts = _run_whisper(audio, lang, duration, use_vad=False)

    return " ".join(t for t in texts if t)


def transcribe_all(chunks, language=None):

    parts = []

    for i, chunk in enumerate(chunks):

        print(
            f"Transcribing chunk {i + 1}/{len(chunks)}...",
            flush=True
        )

        parts.append(
            transcribe(chunk, language=language)
        )

    return "\n".join(parts)