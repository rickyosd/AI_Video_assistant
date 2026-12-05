git add app.py
git commit -m "Skip chunking for uploaded files"
git push origin main
git statusimport os
import tempfile

import yt_dlp
from pydub import AudioSegment

# ---------------------------------------------------------------------------
# Working folders
# - On your Windows PC: uses the D drive if it exists (same as before).
# - On Streamlit Cloud / Linux: uses the system temp folder.
# ---------------------------------------------------------------------------
if os.name == "nt" and os.path.exists("D:\\"):
    BASE_DIR = r"D:\VideoAgent"
else:
    BASE_DIR = os.path.join(tempfile.gettempdir(), "VideoAgent")

DOWNLOAD_DIR = os.path.join(BASE_DIR, "downloads")
TEMP_DIR = os.path.join(BASE_DIR, "temp")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

for folder in [DOWNLOAD_DIR, TEMP_DIR, OUTPUT_DIR]:
    os.makedirs(folder, exist_ok=True)

# YouTube clients to try, in order. None = yt-dlp default.
# YouTube changes which ones work, so we try several before giving up.
PLAYER_CLIENTS = [["tv"], ["web_safari"], ["mweb"], ["android_vr"], ["ios"], None]


def download_youtube_audio(url: str) -> str:
    """Download audio from a YouTube URL as WAV, trying several clients."""

    last_error = None

    for client in PLAYER_CLIENTS:
        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": os.path.join(DOWNLOAD_DIR, "%(id)s.%(ext)s"),
            "paths": {"temp": TEMP_DIR},
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "wav",
                    "preferredquality": "192",
                }
            ],
            "quiet": True,
            "noplaylist": True,
            "retries": 3,
        }

        if client:
            ydl_opts["extractor_args"] = {"youtube": {"player_client": client}}

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)

            wav_path = os.path.join(DOWNLOAD_DIR, f"{info['id']}.wav")

            if os.path.exists(wav_path):
                return wav_path

            last_error = FileNotFoundError(f"WAV not found: {wav_path}")

        except Exception as e:
            last_error = e

    raise RuntimeError(
        "YouTube blocked the download from this server (HTTP 403). "
        "Please upload the audio/video file instead. "
        f"Last error: {last_error}"
    )


def convert_to_wav(input_path: str) -> str:
    """Convert any audio/video file to 16 kHz mono WAV."""

    basename = os.path.splitext(os.path.basename(input_path))[0]
    output_path = os.path.join(DOWNLOAD_DIR, basename + "_converted.wav")

    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000).set_sample_width(2)
    audio.export(output_path, format="wav")

    return output_path


def chunk_audio(wav_path: str, chunk_minutes: int = 10) -> list:
    """Split a WAV file into chunks of chunk_minutes each."""

    audio = AudioSegment.from_wav(wav_path)
    chunk_ms = chunk_minutes * 60 * 1000
    prefix = os.path.splitext(os.path.basename(wav_path))[0]

    chunks = []

    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start:start + chunk_ms]
        chunk_path = os.path.join(TEMP_DIR, f"{prefix}_chunk_{i}.wav")
        chunk.export(chunk_path, format="wav")
        chunks.append(chunk_path)

    return chunks


def process_input(source: str) -> list:
    """Accept a YouTube URL or a local file path, return WAV chunk paths."""

    if source.startswith("http://") or source.startswith("https://"):
        print("Detected URL. Downloading audio...")
        wav_path = download_youtube_audio(source)
    else:
        print("Detected local file. Converting to WAV...")
        wav_path = convert_to_wav(source)

    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready - {len(chunks)} chunk(s) created.")

    return chunks