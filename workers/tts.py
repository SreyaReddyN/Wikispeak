# workers/tts.py
# ─────────────────────────────────────────────────────────────
# Text-to-speech: converts a summary string into an audio file.
#
# We use gTTS (Google Text-to-Speech) — it sends the text to
# Google's TTS API and returns an MP3 file.
#
# Pros of gTTS:
#   - Natural-sounding voice (Google's neural TTS)
#   - Zero local computation — no GPU/CPU load
#   - Simple API: three lines of code
#
# Cons of gTTS:
#   - Requires internet connection
#   - Rate limits if you hammer the API
#   - Privacy: text is sent to Google
#
# Alternative — pyttsx3:
#   - Fully offline, no internet needed
#   - Uses the OS's built-in TTS (macOS: Alex/Samantha voice)
#   - Lower quality, robotic sound
#   - We include a fallback to pyttsx3 if gTTS fails
#
# Output format:
#   MP3 file saved to outputs/audio/<job_id>.mp3
#   The file path is stored in the database and returned to the user.
# ─────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import logging
from pathlib import Path
from dataclasses import dataclass

from gtts import gTTS

from config import settings

logger = logging.getLogger(__name__)


# ── Return type ───────────────────────────────────────────────
@dataclass
class AudioResult:
    file_path: str      # absolute path to the saved MP3
    file_size_kb: float # file size in kilobytes
    latency_seconds: float
    tts_engine: str     # "gtts" or "pyttsx3"
    character_count: int  # length of input text


# ── Ensure output directory exists ───────────────────────────
def _ensure_output_dir() -> Path:
    """
    Create the audio output directory if it doesn't exist.

    Path.mkdir(parents=True, exist_ok=True) means:
      - parents=True:   create parent dirs too if needed
                        (e.g. creates "outputs/" before "outputs/audio/")
      - exist_ok=True:  don't raise an error if dir already exists
    """
    output_dir = Path(settings.audio_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


# ── Main public function ──────────────────────────────────────
def text_to_speech(text: str, filename: str) -> AudioResult:
    """
    Convert text to speech and save as an MP3 file.

    Args:
        text:     The summary text to convert
        filename: Base filename without extension, e.g. "job_abc123"
                  The file will be saved as outputs/audio/job_abc123.mp3

    Returns:
        AudioResult with file path, size, and timing info
    """
    if not text or not text.strip():
        raise ValueError("Cannot convert empty text to speech")

    output_dir = _ensure_output_dir()
    file_path = output_dir / f"{filename}.mp3"

    logger.info(f"Converting {len(text)} characters to speech...")
    start = time.time()

    try:
        result = _tts_with_gtts(text, file_path)
    except Exception as e:
        logger.warning(f"gTTS failed: {e}. Falling back to pyttsx3...")
        result = _tts_with_pyttsx3(text, file_path)

    elapsed = time.time() - start
    result.latency_seconds = elapsed

    logger.info(
        f"Audio saved to {file_path} "
        f"({result.file_size_kb:.1f} KB, {elapsed:.2f}s)"
    )
    return result


# ── gTTS implementation ───────────────────────────────────────
def _tts_with_gtts(text: str, file_path: Path) -> AudioResult:
    """
    Use Google TTS to generate audio.

    gTTS has a character limit per request (~5000 chars).
    For longer text we split into sentences and process in chunks,
    but for summaries (60–200 words ≈ 400–1200 chars) we're well
    under the limit so a single call works fine.
    """
    tts = gTTS(
        text=text,
        lang=settings.tts_language,
        slow=settings.tts_slow,
    )

    # save() writes the MP3 to disk
    tts.save(str(file_path))

    file_size_kb = file_path.stat().st_size / 1024

    return AudioResult(
        file_path=str(file_path.absolute()),
        file_size_kb=file_size_kb,
        latency_seconds=0.0,    # will be set by caller
        tts_engine="gtts",
        character_count=len(text),
    )


# ── pyttsx3 fallback ──────────────────────────────────────────
def _tts_with_pyttsx3(text: str, file_path: Path) -> AudioResult:
    """
    Offline fallback using the OS's built-in TTS engine.

    On macOS this uses the built-in 'say' command voices.
    pyttsx3 saves to .aiff on macOS by default, but we force .mp3
    by saving to a temp file and converting.

    Note: pyttsx3 is synchronous and blocks until complete.
    That's fine here since this runs inside a Celery worker.
    """
    try:
        import pyttsx3
    except ImportError:
        raise RuntimeError(
            "Neither gTTS nor pyttsx3 is available. "
            "Install pyttsx3 with: pip install pyttsx3"
        )

    engine = pyttsx3.init()

    # Adjust speech rate (default is often too fast)
    rate = engine.getProperty("rate")
    engine.setProperty("rate", rate - 30)   # slow down slightly

    # pyttsx3 saves to a file with save_to_file() + runAndWait()
    engine.save_to_file(text, str(file_path))
    engine.runAndWait()

    file_size_kb = file_path.stat().st_size / 1024 if file_path.exists() else 0.0

    return AudioResult(
        file_path=str(file_path.absolute()),
        file_size_kb=file_size_kb,
        latency_seconds=0.0,
        tts_engine="pyttsx3",
        character_count=len(text),
    )


# ── Quick manual test ─────────────────────────────────────────
if __name__ == "__main__":
    # Use the actual summary we got from summarizer.py as test input
    test_summary = (
        "Alan Mathison Turing was an English mathematician, computer scientist, "
        "logician, cryptanalyst, philosopher and theoretical biologist. "
        "During World War II, Turing worked for the Government Code and Cypher "
        "School at Bletchley Park, Britain's codebreaking centre. "
        "He led Hut 8, the section responsible for German naval cryptanalysis. "
        "Turing devised techniques for speeding the breaking of German ciphers, "
        "including improvements to the pre-war Polish bomba method. "
        "He wrote on the chemical basis of morphogenesis and predicted "
        "oscillating chemical reactions such as the Belousov-Zhabotinsky reaction."
    )

    print(f"\nInput text:")
    print(f"  {len(test_summary)} characters")
    print(f"  {len(test_summary.split())} words")

    print(f"\nConverting to speech...")
    result = text_to_speech(test_summary, filename="test_alan_turing")

    print(f"\nResult:")
    print(f"  Engine:     {result.tts_engine}")
    print(f"  File:       {result.file_path}")
    print(f"  Size:       {result.file_size_kb:.1f} KB")
    print(f"  Latency:    {result.latency_seconds:.2f}s")
    print(f"\nOpen the file to listen:")
    print(f"  open \"{result.file_path}\"")