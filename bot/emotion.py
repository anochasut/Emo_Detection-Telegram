"""
emotion.py
==========
LLM-based emotion classifier powered by Anthropic Claude Haiku (claude-haiku-4-5).

Responsibilities
----------------
- Build a structured prompt that combines:
    * The Whisper transcript (what was said)
    * The prosodic feature summary from prosody.py (how it was said)
  and asks Claude to identify the speaker's emotional state.
- Parse and validate the LLM response into a plain dict.
- Retry up to MAX_RETRIES times if JSON parsing fails.

Design decisions
----------------
- claude-haiku-4-5 is used because emotion classification from a short voice
  message is a lightweight task where Haiku's quality is sufficient and its
  ~1 s latency keeps the bot feeling responsive.

- The system prompt is kept stable (no dynamic content injected into it) so
  that prompt caching has a chance to kick in across repeated requests.
  Dynamic data (transcript, prosody numbers) lives entirely in the user turn.

- The system prompt constrains the output to a strict JSON schema and lists
  the exact allowed emotion labels, leaving Claude no ambiguity about format.
  Asking for "ONLY a JSON object" without markdown fences avoids the need for
  regex stripping of ```json ... ``` wrappers that some models add by default.

- Prosody features are translated to plain-English ranges in the user prompt
  so the LLM can reason about them without needing domain knowledge about
  log-energy scales or Hz units.  The LLM is good at language, not acoustics.

- classify_emotion() is async because it calls the Anthropic AsyncClient.
  The caller (pipeline.py) can await it directly on the event loop.

Constants
---------
EMOTION_LABELS : list[str]
    The six canonical emotion categories the LLM may return.

SYSTEM_PROMPT : str
    Full system prompt sent to Claude on every request.

MAX_RETRIES : int
    Number of additional attempts after an initial JSON parse failure.

Functions
---------
get_client() -> anthropic.AsyncAnthropic
    Return a cached async Anthropic client.

classify_emotion(transcript, prosody) -> dict
    Async.  Call Claude Haiku, parse the JSON response, and return a dict.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Number of *additional* attempts after the first failure.
# Total attempts = MAX_RETRIES + 1.
MAX_RETRIES: int = 2

# The six canonical emotion categories.  Constraining the output to a small,
# well-defined set keeps the formatter simple and avoids open-ended labels.
EMOTION_LABELS: list[str] = [
    "happy",
    "sad",
    "angry",
    "anxious",
    "neutral",
    "excited",
]

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
# Design choices:
# 1. "ONLY a JSON object" + "no markdown fences" is explicit about format to
#    prevent the model from wrapping output in ```json ... ```.
# 2. The JSON schema is shown inline — concrete examples are more reliable than
#    abstract instructions ("return a float between 0 and 1").
# 3. Allowed labels are enumerated so the model cannot invent new ones.
# 4. "scores must sum to 1.0" is stated explicitly; without this constraint
#    models sometimes treat each score independently (as independent probabilities).
# 5. "reasoning: one sentence" limits verbosity and keeps tokens low.
# ---------------------------------------------------------------------------
SYSTEM_PROMPT: str = """\
You are an expert multimodal emotion analyst.

You will receive:
1. A speech transcript (the words spoken).
2. Vocal / prosodic features (how the words were spoken) with plain-English \
interpretations.

Your task: identify the speaker's dominant emotional state.

Return ONLY a JSON object — no prose, no markdown code fences, no explanation \
outside the JSON:
{{
  "primary_emotion": "<label>",
  "confidence":      <float 0.0-1.0>,
  "scores": {{
    "happy":   <float>,
    "sad":     <float>,
    "angry":   <float>,
    "anxious": <float>,
    "neutral": <float>,
    "excited": <float>
  }},
  "reasoning": "<one sentence explaining the classification>"
}}

Rules:
- primary_emotion must be exactly one of: {labels}
- confidence equals scores[primary_emotion]
- all six scores must be non-negative and sum to exactly 1.0
- reasoning is a single sentence (no line breaks)
""".format(labels=", ".join(EMOTION_LABELS))

# ---------------------------------------------------------------------------
# Legacy dataclass — kept for compatibility with any code that imports it.
# The public API of this module is classify_emotion() which returns a plain dict.
# ---------------------------------------------------------------------------


@dataclass
class EmotionResult:
    """Structured output from the LLM emotion classification step (legacy)."""
    primary_emotion: str = "neutral"
    primary_confidence: float = 0.0
    secondary_emotion: str | None = None
    secondary_confidence: float | None = None
    explanation: str = ""
    raw_response: str = ""


# ---------------------------------------------------------------------------
# Client cache
# ---------------------------------------------------------------------------
_client = None


def get_client():
    """Return a cached AsyncAnthropic client, creating it on first call."""
    global _client
    if _client is None:
        import anthropic
        _client = anthropic.AsyncAnthropic(
            api_key=os.environ.get("ANTHROPIC_API_KEY"),
        )
    return _client


# ---------------------------------------------------------------------------
# Prompt helpers
# ---------------------------------------------------------------------------

def _prosody_to_english(prosody: dict) -> str:
    """Translate numeric prosody features to plain-English descriptions.

    Why translate rather than pass raw numbers?
    The LLM is a language model, not an acoustician.  Giving it "f0_mean=185 Hz"
    forces it to recall that 185 Hz is a mid-high female-range pitch; giving it
    "Mean pitch: 185 Hz (mid-to-high register, mildly elevated)" is clearer and
    more reliable for emotion inference.
    """
    lines: list[str] = []

    # ── Pitch mean ──────────────────────────────────────────────────────────
    # High pitch → excitement, fear, or question intonation.
    # Low pitch  → calm, authority, sadness, or fatigue.
    f0 = float(prosody.get("f0_mean", 0.0))
    if f0 < 1.0:
        pitch_desc = "not detected (clip may be unvoiced or silent)"
    elif f0 < 100:
        pitch_desc = f"{f0:.0f} Hz — very low register (calm, deep, or subdued)"
    elif f0 < 160:
        pitch_desc = f"{f0:.0f} Hz — low-to-mid register (typical relaxed male voice)"
    elif f0 < 220:
        pitch_desc = f"{f0:.0f} Hz — mid register (neutral to mildly expressive)"
    elif f0 < 300:
        pitch_desc = f"{f0:.0f} Hz — high register (elevated, possibly excited or stressed)"
    else:
        pitch_desc = f"{f0:.0f} Hz — very high register (strongly elevated, possibly alarmed)"
    lines.append(f"Mean pitch: {pitch_desc}")

    # ── Pitch variability ────────────────────────────────────────────────────
    # High std → excited, angry, or emotionally expressive speech.
    # Low std  → monotone, depressed, controlled, or bored delivery.
    f0_std = float(prosody.get("f0_std", 0.0))
    if f0_std < 1.0:
        var_desc = "flat / no variation (silence or unvoiced)"
    elif f0_std < 15:
        var_desc = f"{f0_std:.1f} Hz — very flat, monotone (possible sadness, fatigue, or deadpan)"
    elif f0_std < 35:
        var_desc = f"{f0_std:.1f} Hz — normal expressive variation"
    elif f0_std < 60:
        var_desc = f"{f0_std:.1f} Hz — highly variable (expressive, possibly excited or anxious)"
    else:
        var_desc = f"{f0_std:.1f} Hz — extreme variation (very agitated, distressed, or impassioned)"
    lines.append(f"Pitch variability: {var_desc}")

    # ── Loudness ─────────────────────────────────────────────────────────────
    # High loudness mean → forceful, angry, or enthusiastic speech.
    # Low loudness mean  → whisper, sadness, or fatigue.
    loud_mean = float(prosody.get("loudness_mean", 0.0))
    if loud_mean < -40:
        loud_desc = f"{loud_mean:.1f} dB — very quiet (whisper or near-silence)"
    elif loud_mean < -20:
        loud_desc = f"{loud_mean:.1f} dB — quiet / subdued delivery"
    elif loud_mean < -5:
        loud_desc = f"{loud_mean:.1f} dB — moderate loudness (typical conversational)"
    else:
        loud_desc = f"{loud_mean:.1f} dB — loud / emphatic delivery"
    lines.append(f"Mean loudness: {loud_desc}")

    # ── Loudness range ───────────────────────────────────────────────────────
    # High range → animated, emphatic, emotionally intense.
    # Low range  → flat affect, boredom, or monotone reading.
    loud_range = float(prosody.get("loudness_range", 0.0))
    if loud_range < 5:
        range_desc = f"{loud_range:.1f} dB — flat dynamic range (monotone or robotic)"
    elif loud_range < 15:
        range_desc = f"{loud_range:.1f} dB — moderate dynamic range (natural delivery)"
    elif loud_range < 30:
        range_desc = f"{loud_range:.1f} dB — wide dynamic range (animated or emphatic)"
    else:
        range_desc = f"{loud_range:.1f} dB — very wide dynamic range (highly expressive or erratic)"
    lines.append(f"Loudness dynamic range: {range_desc}")

    # ── Speech rate ──────────────────────────────────────────────────────────
    # High rate → nervous, excited, or rushed.
    # Low rate  → sad, fatigued, or deliberate/thoughtful.
    rate = float(prosody.get("speech_rate", 0.0))
    if rate < 0.5:
        rate_desc = f"{rate:.1f} syl/s — very slow (long pauses, fatigue, or grief)"
    elif rate < 2.5:
        rate_desc = f"{rate:.1f} syl/s — slow (deliberate, sad, or careful)"
    elif rate < 4.5:
        rate_desc = f"{rate:.1f} syl/s — normal conversational pace"
    elif rate < 7.0:
        rate_desc = f"{rate:.1f} syl/s — fast (energetic, excited, or nervous)"
    else:
        rate_desc = f"{rate:.1f} syl/s — very fast (rushed, anxious, or highly aroused)"
    lines.append(f"Speech rate: {rate_desc}")

    # ── Harmonics-to-noise ratio ─────────────────────────────────────────────
    # High HNR → clear, modal voice (relaxed, happy, or calm).
    # Low HNR  → breathy, tense, or crying voice (distress, sadness, or anger).
    hnr = float(prosody.get("hnr", 0.0))
    if hnr < 0:
        hnr_desc = f"{hnr:.1f} dB — very noisy / aperiodic voice (possible crying, shouting, or tension)"
    elif hnr < 7:
        hnr_desc = f"{hnr:.1f} dB — breathy or slightly tense voice"
    elif hnr < 15:
        hnr_desc = f"{hnr:.1f} dB — moderately clear voice (normal conversational)"
    else:
        hnr_desc = f"{hnr:.1f} dB — clear, relaxed modal voice"
    lines.append(f"Voice clarity (HNR): {hnr_desc}")

    return "\n".join(f"- {line}" for line in lines)


def _build_user_prompt(transcript: str, prosody: dict) -> str:
    """Construct the user-turn message combining transcript and prosody.

    Structure:
      1. Transcript section  — what was said.
      2. Vocal features       — how it was said, in plain English.
      3. Output reminder      — reinforces JSON-only response even though the
                                system prompt already says so.  Repeating it in
                                the user turn reduces markdown-wrapping errors.
    """
    transcript_text = transcript.strip() if transcript.strip() else "(no speech detected)"
    prosody_text = _prosody_to_english(prosody)

    return (
        "## Transcript\n"
        f"{transcript_text}\n\n"
        "## Vocal features\n"
        f"{prosody_text}\n\n"
        "Respond ONLY with the JSON object.  "
        "Do not include markdown code fences or any surrounding text."
    )


# ---------------------------------------------------------------------------
# JSON parsing and validation
# ---------------------------------------------------------------------------
_SCORES_SUM_TOLERANCE = 0.05  # accept scores that sum within ±5 % of 1.0


def _extract_json(text: str) -> str:
    """Strip optional markdown code fences and return the bare JSON string."""
    # Match ```json ... ``` or ``` ... ``` blocks.
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        return m.group(1)
    # Fallback: find the first { ... } span.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text.strip()


def _parse_and_validate(raw: str) -> dict:
    """Parse, validate, and normalise the LLM JSON response.

    Raises
    ------
    ValueError
        If the JSON is structurally invalid or violates the schema.
    """
    data = json.loads(_extract_json(raw))

    # Validate primary_emotion.
    primary = data.get("primary_emotion", "")
    if primary not in EMOTION_LABELS:
        raise ValueError(
            f"primary_emotion '{primary}' not in allowed labels: {EMOTION_LABELS}"
        )

    # Validate confidence.
    confidence = float(data.get("confidence", -1))
    if not (0.0 <= confidence <= 1.0):
        raise ValueError(f"confidence {confidence} is outside [0, 1]")

    # Validate scores structure.
    scores_raw = data.get("scores", {})
    missing = [k for k in EMOTION_LABELS if k not in scores_raw]
    if missing:
        raise ValueError(f"scores missing keys: {missing}")
    scores = {k: float(scores_raw[k]) for k in EMOTION_LABELS}

    # Normalise scores so they sum to exactly 1.0.
    total = sum(scores.values())
    if total <= 0:
        raise ValueError(f"scores sum to {total}; must be positive")
    if abs(total - 1.0) > _SCORES_SUM_TOLERANCE:
        logger.warning("scores sum to %.4f; normalising to 1.0", total)
    scores = {k: v / total for k, v in scores.items()}

    # Ensure confidence is consistent with normalised scores.
    confidence = scores[primary]

    return {
        "primary_emotion": primary,
        "confidence": round(confidence, 4),
        "scores": {k: round(v, 4) for k, v in scores.items()},
        "reasoning": str(data.get("reasoning", "")).strip(),
    }


def _neutral_fallback(reason: str) -> dict:
    """Return a neutral result when all retries are exhausted."""
    equal = round(1.0 / len(EMOTION_LABELS), 4)
    scores = {label: equal for label in EMOTION_LABELS}
    # Adjust last score so sum is exactly 1.0.
    scores[EMOTION_LABELS[-1]] = round(1.0 - equal * (len(EMOTION_LABELS) - 1), 4)
    return {
        "primary_emotion": "neutral",
        "confidence": scores["neutral"],
        "scores": scores,
        "reasoning": f"Classification unavailable: {reason}",
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def classify_emotion(transcript: str, prosody: dict) -> dict:
    """Classify the speaker's emotion using Claude Haiku.

    Parameters
    ----------
    transcript:
        Plain-text transcript of the voice message (from asr.py).
    prosody:
        Dict of prosodic scalars from prosody.py (f0_mean, f0_std,
        loudness_mean, loudness_range, speech_rate, hnr).

    Returns
    -------
    dict with keys:
        primary_emotion  - dominant emotion label (one of EMOTION_LABELS)
        confidence       - probability of the primary emotion (0.0-1.0)
        scores           - probability per emotion label, sums to 1.0
        reasoning        - one-sentence explanation from the model
    """
    client = get_client()
    user_prompt = _build_user_prompt(transcript, prosody)

    last_error: Exception | None = None

    for attempt in range(MAX_RETRIES + 1):
        if attempt > 0:
            logger.warning(
                "classify_emotion retry %d/%d after parse error: %s",
                attempt,
                MAX_RETRIES,
                last_error,
            )

        try:
            response = await client.messages.create(
                model="claude-haiku-4-5",
                max_tokens=512,
                # The system prompt is stable across all calls — adding a
                # cache_control marker here lets the API cache it once the
                # prefix exceeds the minimum cacheable size (4 096 tokens for
                # Haiku 4.5).  For short system prompts the annotation is
                # harmless (no cache write occurs, no error is raised).
                system=[
                    {
                        "type": "text",
                        "text": SYSTEM_PROMPT,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                messages=[{"role": "user", "content": user_prompt}],
            )

            raw_text = next(
                (b.text for b in response.content if b.type == "text"), ""
            )
            logger.debug(
                "Claude raw response (attempt %d): %s", attempt + 1, raw_text[:300]
            )

            result = _parse_and_validate(raw_text)
            logger.info(
                "Emotion: %s (confidence=%.2f)", result["primary_emotion"], result["confidence"]
            )
            return result

        except (json.JSONDecodeError, ValueError, KeyError, StopIteration) as exc:
            last_error = exc
            # Let the loop retry.

        except Exception as exc:
            # API or network error — log and fall through to neutral fallback.
            logger.error("Claude API error on attempt %d: %s", attempt + 1, exc)
            last_error = exc
            break  # no point retrying a network/auth error

    logger.error(
        "classify_emotion failed after %d attempt(s); returning neutral fallback. "
        "Last error: %s",
        MAX_RETRIES + 1,
        last_error,
    )
    return _neutral_fallback(str(last_error))


