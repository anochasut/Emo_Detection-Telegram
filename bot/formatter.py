"""
formatter.py
============
Converts an emotion classification dict into a short, empathetic
Telegram HTML message.

Responsibilities
----------------
- Map emotion labels to relevant emoji for at-a-glance readability.
- Select a response tone (calming, de-escalating, energetic, neutral)
  based on the detected primary emotion.
- Produce a well-structured HTML string using only the tags Telegram
  supports without errors in HTML parse_mode:
      <b>, <i>, <code>
  (Other supported tags like <u>, <s>, <a> are deliberately not used here
  to keep the output simple and readable on all Telegram clients.)
- HTML-escape all user-derived or LLM-derived text before embedding it so
  that special characters (&, <, >) never break the parse_mode rendering.

Design decisions
----------------
- Responses are kept under 2 sentences / ~150 characters of body text.
  Voice-message users are on mobile.  Long analytical paragraphs feel
  clinical and cold; a short, warm sentence feels like a human response.
  Brevity also avoids Telegram's 4096-character message limit in practice.

- "Colour" is expressed through tag choice and word selection rather than
  CSS (Telegram HTML ignores style= attributes):
    sad / anxious → <b> header + soft, warm body words
    angry         → <code> wraps the emotion label for a distinct visual
                    style (grey-background monospace in Telegram) that
                    subtly signals "I see this differently" without
                    mirroring the agitation
    happy/excited → <b> header + energetic exclamation body
    neutral       → minimal phrasing, no decorative markup beyond the header

- The EMOTION_EMOJI and EMOTION_RESPONSES mappings are module-level
  constants so they can be updated without touching any logic.
"""

from __future__ import annotations

import html
import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Emoji palette
# ---------------------------------------------------------------------------
# One emoji per canonical emotion label.  Chosen to be universally rendered
# across iOS, Android, and desktop Telegram clients (all Unicode 6.0+ glyphs).
EMOTION_EMOJI: dict[str, str] = {
    "happy":   "😊",
    "sad":     "😢",
    "angry":   "😠",
    "anxious": "😰",
    "neutral": "😐",
    "excited": "🤩",
}

# Fallback emoji if an unrecognised label arrives from the model.
_FALLBACK_EMOJI = "🎙️"

# ---------------------------------------------------------------------------
# Confidence bar
# ---------------------------------------------------------------------------
BAR_LENGTH: int = 10
_FILL = "█"
_EMPTY = "░"


def confidence_bar(score: float, length: int = BAR_LENGTH) -> str:
    """Return a Unicode block-character bar representing 0.0–1.0 confidence.

    Example: confidence_bar(0.75) → "███████░░░"
    """
    score = max(0.0, min(1.0, score))
    filled = round(score * length)
    return _FILL * filled + _EMPTY * (length - filled)


# ---------------------------------------------------------------------------
# HTML helpers
# ---------------------------------------------------------------------------

def escape(text: str) -> str:
    """HTML-escape text for Telegram's HTML parse_mode.

    Escapes &, <, > so that user-derived or LLM-derived strings never
    break the HTML structure of the message.
    """
    return html.escape(str(text), quote=False)


# ---------------------------------------------------------------------------
# Response copy
# ---------------------------------------------------------------------------
# Each entry is a 2-tuple: (header_label, body_text).
# header_label is inserted into the <b> line.
# body_text is the empathetic sentence shown in <i>.
#
# Tone guide:
#   sad / anxious  → calming; acknowledge the feeling, offer a gentle
#                    forward-looking word.  Avoid toxic positivity.
#   angry          → de-escalating; validate without mirroring the
#                    aggression.  Short and non-preachy.
#   happy          → mirror the warmth positively without being hollow.
#   excited        → match the energy with an exclamation.
#   neutral        → brief acknowledgement only; no unsolicited advice.

_RESPONSES: dict[str, tuple[str, str]] = {
    # sad / anxious use <b>-wrapped label (warm, attentive visual weight)
    "sad": (
        "sad",
        "That sounds really tough. Take a breath — things will ease up.",
    ),
    "anxious": (
        "anxious",
        "I hear you. It's okay to feel unsettled — one step at a time.",
    ),
    # angry: label wrapped in <code> for a visually distinct (grey-bg) look
    # that signals calm acknowledgement rather than matching the heat
    "angry": (
        "angry",
        "I can feel the frustration there. It's okay to feel that way.",
    ),
    # happy / excited: energetic tone, positive mirroring
    "happy": (
        "happy",
        "That warmth really comes through — wonderful to hear!",
    ),
    "excited": (
        "excited",
        "That energy is wonderful! Keep riding that wave.",
    ),
    # neutral: minimal phrasing, no unsolicited commentary
    "neutral": (
        "neutral",
        "Sounds like you're in a calm, steady place right now.",
    ),
}

# Fallback copy for any label not in _RESPONSES.
_FALLBACK_RESPONSE: tuple[str, str] = (
    "unknown",
    "Thanks for sharing that with me.",
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def format_response(emotion_result: dict) -> str:
    """Convert an emotion classification dict into a Telegram HTML string.

    Parameters
    ----------
    emotion_result:
        Dict returned by emotion.classify_emotion(), expected keys:
            primary_emotion  – str, one of the canonical labels
            confidence       – float 0.0–1.0
            scores           – dict[str, float]
            reasoning        – str (not shown to user; kept for debug logs)

    Returns
    -------
    Telegram HTML string safe to pass as ``text=`` with ``parse_mode="HTML"``.

    Format
    ------
    <b>{emoji} Detected: {label}</b>  (confidence: XX%)
    <i>{empathetic message}</i>
    """
    primary = str(emotion_result.get("primary_emotion", "neutral")).lower()
    confidence = float(emotion_result.get("confidence", 0.0))

    emoji = EMOTION_EMOJI.get(primary, _FALLBACK_EMOJI)
    label_text, body_text = _RESPONSES.get(primary, _FALLBACK_RESPONSE)
    pct = round(confidence * 100)

    # Header line — bold, consistent across all emotions.
    # angry: wrap just the label in <code> to give a visually distinct,
    # lower-temperature appearance (grey background in Telegram).
    if primary == "angry":
        detected_span = f"<code>{escape(label_text)}</code>"
    else:
        detected_span = escape(label_text)

    header = f"<b>{emoji} Detected: {detected_span}</b>  (confidence: {pct}%)"

    # Body line — italic empathetic sentence.
    # body_text is a hardcoded string (not user/LLM input) so escaping is
    # technically redundant, but we escape anyway for defensive correctness.
    body = f"<i>{escape(body_text)}</i>"

    return f"{header}\n{body}"


def format_error(error_message: str) -> str:
    """Return a short, user-friendly HTML error message.

    Parameters
    ----------
    error_message:
        Internal error description (will be HTML-escaped before embedding).
    """
    # We show a generic user-facing message and log the real error separately
    # so users never see raw exception strings.
    logger.error("Pipeline error shown to user: %s", error_message)
    return (
        "<b>⚠️ Something went wrong</b>\n"
        "<i>I wasn't able to analyse that voice message. "
        "Please try again in a moment.</i>"
    )
