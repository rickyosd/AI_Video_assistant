
import os
from dotenv import load_dotenv
from faster_whisper import WhisperModel
import numpy as np
from pydub import AudioSegment
model = WhisperModel("base", device="cpu", compute_type="int8")
# Load environment variables
load_dotenv(override=True)

# All processing directories on D drive
DOWNLOAD_DIR = r"D:\VideoAgent\downloads"
TEMP_DIR = r"D:\VideoAgent\temp"
OUTPUT_DIR = r"D:\VideoAgent\output"
MODEL_DIR = r"D:\hf_cache\whisper"

# Create directories automatically
for folder in [DOWNLOAD_DIR, TEMP_DIR, OUTPUT_DIR, MODEL_DIR]:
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
    global _model

    if _model is None:
        _model = WhisperModel(
            MODEL_SIZE,
            device="cpu",
            compute_type="int8",
            download_root=MODEL_DIR,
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

    print(
        f"Audio length: {duration / 60:.1f} min",
        flush=True
    )

    segments, _ = _get_model().transcribe(
        audio,
        language=lang,
        beam_size=1,
        vad_filter=True,
    )

    texts = []

    for seg in segments:
        texts.append(seg.text.strip())

        print(
            f"  {seg.end:.0f}s / {duration:.0f}s",
            flush=True
        )

    return " ".join(texts)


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
