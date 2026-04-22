"""
pipeline.py
===========
Orchestrates the end-to-end emotion-detection flow for a single voice message.

Stages
------
1. Save OGG bytes to a temporary file on disk.
2. ASR + Prosody in parallel — both read the same file independently.
3. Emotion classification — combines transcript + prosody features.
4. Formatting — converts the emotion dict to Telegram HTML.
5. Cleanup — temp file deleted whether or not a stage raised.

Parallel execution rationale
-----------------------------
ASR (Whisper) and prosody extraction (openSMILE) are both CPU-bound and
independent: they read the same input file but share no state.

  Sequential:  t_total ≈ t_asr + t_prosody   (e.g. 4 s + 2 s = 6 s)
  Parallel:    t_total ≈ max(t_asr, t_prosody) (e.g. max(4, 2)  = 4 s)

On a typical CPU with Whisper "base" and a 10-second voice clip, this saves
~1-2 seconds per message — a noticeable improvement for a chat bot where
users expect near-instant replies.

Both functions are synchronous (blocking), so we hand them off to the
default ThreadPoolExecutor via loop.run_in_executor(None, fn, arg) instead
of calling them directly on the event loop.  asyncio.gather() then waits
for both futures simultaneously.

Classes / exceptions
--------------------
PipelineError
    Wraps any exception raised during a pipeline stage so the caller can
    catch a single exception type.

PipelineResult
    Carries all intermediate artefacts (useful for logging / debugging).

Public functions
----------------
run(ogg_bytes: bytes) -> str
    Async entry point.  Returns a Telegram HTML string.
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from bot import asr, emotion, formatter, prosody

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes / exceptions
# ---------------------------------------------------------------------------

@dataclass
class PipelineResult:
    """Holds all intermediate and final artefacts produced by the pipeline."""
    transcript: str = ""
    language: str = "en"
    prosody_features: dict = field(default_factory=dict)
    emotion_payload: dict = field(default_factory=dict)
    formatted_html: str = ""
    audio_path: str = ""


class PipelineError(Exception):
    """Raised when any stage of the emotion-detection pipeline fails."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _save_bytes(ogg_bytes: bytes) -> str:
    """Write OGG bytes to a named temp file and return its path."""
    fd, path = tempfile.mkstemp(suffix=".ogg", prefix="tgbot_voice_")
    try:
        os.write(fd, ogg_bytes)
    finally:
        os.close(fd)
    return path


def _delete(path: str) -> None:
    """Delete a file, silently ignoring errors (best-effort cleanup)."""
    try:
        Path(path).unlink(missing_ok=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not delete temp file '%s': %s", path, exc)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def run(ogg_bytes: bytes) -> str:
    """Run the full emotion-detection pipeline on raw OGG audio bytes.

    Parameters
    ----------
    ogg_bytes:
        Raw OGG/Opus bytes as downloaded from Telegram.

    Returns
    -------
    Telegram HTML string ready to send with parse_mode="HTML".

    Raises
    ------
    PipelineError
        Wraps any exception from ASR, prosody, or LLM stages.
    """
    audio_path = _save_bytes(ogg_bytes)
    logger.debug("Saved voice message to '%s' (%d bytes)", audio_path, len(ogg_bytes))

    try:
        # ------------------------------------------------------------------
        # Stage 2: ASR + Prosody in parallel.
        #
        # asr.transcribe() is async and manages its own thread-pool executor
        # internally, so we await it as a coroutine.
        # prosody.extract_features() is still synchronous and CPU-bound, so
        # we hand it to the thread pool here.
        # asyncio.gather() runs both concurrently: wall-clock time is
        # max(t_asr, t_prosody) instead of the sequential sum.
        # ------------------------------------------------------------------
        loop = asyncio.get_running_loop()
        try:
            asr_result, prosody_result = await asyncio.gather(
                asr.transcribe(audio_path),
                loop.run_in_executor(None, prosody.extract_features, audio_path),
            )
        except Exception as exc:
            raise PipelineError(f"ASR / prosody stage failed: {exc}") from exc

        transcript: str = asr_result.get("text", "")
        language: str = asr_result.get("language", "en")
        logger.info(
            "ASR done — language=%s, %d chars; prosody done — speech_rate=%.1f",
            language,
            len(transcript),
            prosody_result.get("speech_rate", 0.0),
        )

        # ------------------------------------------------------------------
        # Stage 3: Emotion classification (async — calls Claude Haiku).
        # ------------------------------------------------------------------
        try:
            emotion_result = await emotion.classify_emotion(transcript, prosody_result)
        except Exception as exc:
            raise PipelineError(f"Emotion classification failed: {exc}") from exc

        logger.info(
            "Emotion: %s (confidence=%.2f)",
            emotion_result.get("primary_emotion"),
            emotion_result.get("confidence", 0.0),
        )

        # ------------------------------------------------------------------
        # Stage 4: Format the result as Telegram HTML.
        # ------------------------------------------------------------------
        try:
            html_text = formatter.format_response(emotion_result)
        except Exception as exc:
            raise PipelineError(f"Formatting failed: {exc}") from exc

        return html_text

    finally:
        # Stage 5: Always clean up the temp file, even on error.
        _delete(audio_path)
        logger.debug("Deleted temp file '%s'", audio_path)
