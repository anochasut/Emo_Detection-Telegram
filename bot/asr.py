"""
asr.py
======
Automatic Speech Recognition (ASR) wrapper around OpenAI Whisper.

Responsibilities
----------------
- Load the Whisper model once at startup and keep it in memory for the lifetime
  of the process (model loading is expensive: ~1-5 seconds per model size).
- Accept a path to an audio file (any format supported by ffmpeg / Whisper),
  run inference, and return the plain-text transcript.
- Expose the detected language alongside the transcript so the emotion
  classifier can adapt its prompt accordingly.

Design decisions
----------------
- We use the `openai-whisper` package (local inference) rather than the OpenAI
  Whisper API.  This keeps all audio data on-premise, which matters for privacy
  in emotion/sentiment analysis of private voice messages.

- Model size is configurable via config.WHISPER_MODEL_SIZE (default: "base").
  "base" balances speed vs accuracy well on CPU.  Switch to "medium" or "large"
  on a GPU host for production.

- Whisper accepts OGG/Opus directly through its ffmpeg backend, so we do NOT
  need to transcode the Telegram voice file before passing it here.

- The model is loaded lazily on first call rather than at import time so that
  unit tests that import this module don't incur the load cost.

- `transcribe()` is a regular (synchronous) function because Whisper's Python
  API is blocking.  The caller (pipeline.py) should run it in a thread pool
  executor to avoid blocking the asyncio event loop:
      transcript = await loop.run_in_executor(None, transcribe, audio_path)

Functions (to be implemented)
------------------------------
get_model() -> whisper.Whisper
    Return the cached Whisper model, loading it on first call.

transcribe(audio_path: str) -> TranscriptResult
    Run Whisper on the given audio file.  Returns a TranscriptResult with
    `.text` (str) and `.language` (str, ISO 639-1 code).

@dataclass
class TranscriptResult
    text: str
    language: str        # e.g. "en", "ms", "zh"
    segments: list[dict] # raw Whisper segment dicts (start, end, text)
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Whisper model size — "base" is the safe default for CPU inference.
# Override via WHISPER_MODEL env var, e.g. WHISPER_MODEL=medium.
# ---------------------------------------------------------------------------
_MODEL_SIZE: str = os.environ.get("WHISPER_MODEL", "base")
_model = None  # module-level cache; populated by get_model() on first call


@dataclass
class TranscriptResult:
    """Output of the Whisper transcription step."""
    text: str = ""
    language: str = "en"
    segments: list = field(default_factory=list)


def get_model():
    """Return the cached Whisper model, loading it on first call.

    Loading is deferred so that importing this module in tests does not
    trigger the expensive (~1-5 s) model download/load.
    """
    global _model
    if _model is None:
        import whisper  # imported here to keep startup fast when not needed
        logger.info("Loading Whisper model '%s' (first call) …", _MODEL_SIZE)
        _model = whisper.load_model(_MODEL_SIZE)
        logger.info("Whisper model '%s' loaded.", _MODEL_SIZE)
    return _model


def _convert_to_16khz_mono_wav(input_path: str, output_path: str) -> None:
    """Convert any audio file to 16 kHz mono WAV via pydub + ffmpeg.

    Why 16 kHz mono WAV?
    --------------------
    Whisper's encoder was trained on audio resampled to 16 000 Hz mono.
    Feeding audio at a different sample rate or with multiple channels forces
    Whisper's internal resampler to run anyway, but going through that path
    can silently produce worse results on some pydub/ffmpeg builds.  Converting
    explicitly here ensures a deterministic, well-tested input format and lets
    us catch format errors early with a clear exception rather than a silent
    accuracy regression inside the model.

    Raises
    ------
    RuntimeError
        If ffmpeg is not installed or not on PATH (pydub raises OSError which
        we wrap to give a more actionable message).
    """
    try:
        from pydub import AudioSegment
    except ImportError as exc:
        raise ImportError(
            "pydub is required for audio conversion.  "
            "Install it with:  pip install pydub"
        ) from exc

    try:
        audio = AudioSegment.from_file(input_path)
    except Exception as exc:
        # pydub raises OSError/CouldntDecodeError when ffmpeg is missing or
        # the file is unreadable.  Surface a clear message either way.
        if "ffmpeg" in str(exc).lower() or "avconv" in str(exc).lower():
            raise RuntimeError(
                "ffmpeg is not installed or not on PATH.  "
                "Install it with your system package manager, e.g.:\n"
                "  Ubuntu/Debian: sudo apt install ffmpeg\n"
                "  macOS:         brew install ffmpeg\n"
                "  Windows:       https://ffmpeg.org/download.html"
            ) from exc
        raise

    # Resample to 16 kHz mono — the native format expected by Whisper's encoder.
    audio = audio.set_frame_rate(16_000).set_channels(1)
    audio.export(output_path, format="wav")


async def transcribe(wav_path: str) -> dict:
    """Transcribe an audio file and return text, language, and segments.

    The heavy work (pydub conversion + Whisper inference) is CPU-bound and
    can take 2-5 seconds.  Running it directly on the asyncio event loop
    would block every other coroutine — including the Telegram heartbeat —
    for that entire duration.  run_in_executor() hands the work off to the
    default ThreadPoolExecutor so the event loop stays free to handle other
    tasks while Whisper runs on a worker thread.

    Parameters
    ----------
    wav_path:
        Path to the input audio file (OGG, WAV, MP3, …).

    Returns
    -------
    dict with keys:
        "text"     - full transcript as a single string
        "language" - ISO 639-1 language code detected by Whisper (e.g. "en")
        "segments" - list of raw Whisper segment dicts, each containing
                     "start" (float), "end" (float), "text" (str), and more
    """
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _transcribe_sync, wav_path)


def _transcribe_sync(wav_path: str) -> dict:
    """Synchronous Whisper transcription — intended to run in a thread pool.

    Do not call this directly from async code; use transcribe() instead.
    """
    input_path = str(wav_path)
    suffix = Path(input_path).suffix.lower()

    # Only convert when the file is not already a 16 kHz mono WAV.
    # We always convert OGG/Opus (Telegram's default voice format) and any
    # other non-WAV container to guarantee the expected input format.
    needs_conversion = suffix != ".wav"

    if needs_conversion:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            converted_path = tmp.name
        try:
            logger.debug(
                "Converting '%s' → 16 kHz mono WAV at '%s'",
                input_path,
                converted_path,
            )
            _convert_to_16khz_mono_wav(input_path, converted_path)
            audio_path = converted_path
        except Exception:
            Path(converted_path).unlink(missing_ok=True)
            raise
    else:
        audio_path = input_path
        converted_path = None

    try:
        model = get_model()
        logger.debug("Running Whisper inference on '%s' …", audio_path)
        result = model.transcribe(audio_path)
        logger.debug(
            "Whisper detected language='%s', text length=%d chars",
            result.get("language"),
            len(result.get("text", "")),
        )
        return {
            "text": result.get("text", "").strip(),
            "language": result.get("language", "en"),
            "segments": result.get("segments", []),
        }
    finally:
        if converted_path is not None:
            Path(converted_path).unlink(missing_ok=True)
