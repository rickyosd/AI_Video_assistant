
import yt_dlp
from pydub import AudioSegment
import os

# All processing directories on D drive
DOWNLOAD_DIR = r"D:\VideoAgent\downloads"
TEMP_DIR = r"D:\VideoAgent\temp"
OUTPUT_DIR = r"D:\VideoAgent\output"

# Create folders automatically
for folder in [DOWNLOAD_DIR, TEMP_DIR, OUTPUT_DIR]:
    os.makedirs(folder, exist_ok=True)


def download_youtube_audio(url: str) -> str:

    output_path = os.path.join(
        DOWNLOAD_DIR,
        "%(title)s.%(ext)s"
    )

    ydl_opts = {
        "format": "bestaudio/best",

        "outtmpl": output_path,

        "paths": {
            "home": DOWNLOAD_DIR,
            "temp": TEMP_DIR,
        },

        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],

        "quiet": True,
        "noplaylist": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:

        info = ydl.extract_info(url, download=True)

        # Find the final WAV filename
        filename = ydl.prepare_filename(info)
        filename = os.path.splitext(filename)[0] + ".wav"

    if not os.path.exists(filename):
        raise FileNotFoundError(
            f"Downloaded WAV file not found: {filename}"
        )

    return filename


def convert_to_wav(input_path: str) -> str:
    """Convert audio/video file to WAV on D drive."""

    basename = os.path.splitext(
        os.path.basename(input_path)
    )[0]

    output_path = os.path.join(
        DOWNLOAD_DIR,
        basename + "_converted.wav"
    )

    audio = AudioSegment.from_file(input_path)

    audio = (
        audio
        .set_channels(1)
        .set_frame_rate(16000)
        .set_sample_width(2)
    )

    audio.export(output_path, format="wav")

    return output_path


def chunk_audio(
    wav_path: str,
    chunk_minutes: int = 10
) -> list:

    audio = AudioSegment.from_wav(wav_path)

    chunk_ms = chunk_minutes * 60 * 1000

    chunks = []

    for i, start in enumerate(
        range(0, len(audio), chunk_ms)
    ):

        chunk = audio[start:start + chunk_ms]

        chunk_path = os.path.join(
            TEMP_DIR,
            f"audio_chunk_{i}.wav"
        )

        chunk.export(chunk_path, format="wav")

        chunks.append(chunk_path)

    return chunks


def process_input(source: str) -> list:

    if source.startswith("http://") or source.startswith("https://"):

        print("Detected YouTube URL. Downloading audio...")

        wav_path = download_youtube_audio(source)

    else:

        print("Detected local file. Converting to WAV...")

        wav_path = convert_to_wav(source)

    print("Chunking audio...")

    chunks = chunk_audio(wav_path)

    print(
        f"Audio ready — {len(chunks)} chunk(s) created."
    )

    return chunks
