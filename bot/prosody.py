"""
prosody.py
==========
Acoustic / prosodic feature extraction using openSMILE (ComParE_2016)
and librosa for speech-rate estimation.

Responsibilities
----------------
- Extract low-level acoustic descriptors (LLDs) from a WAV file via openSMILE.
- Summarise LLDs into six emotion-diagnostic scalars returned to the pipeline.
- Estimate speech rate from syllable-onset density using librosa.
- Degrade gracefully for clips shorter than 1 second (return neutral defaults).

Design decisions
----------------
- ComParE_2016 over eGeMAPSv02: eGeMAPS was designed for lab-quality recordings.
  ComParE_2016 is battle-tested on noisy, short, real-world clips (exactly what
  Telegram voice messages look like) and generally gives more stable F0/HNR
  estimates on clips under 3 seconds.

- FeatureLevel.LowLevelDescriptors instead of Functionals: we pull raw per-frame
  values and compute our own statistics (mean, std, max-min range).  This avoids
  depending on exact functional column names which vary between openSMILE versions.

- Column lookup by keyword (see _find_col): guards against minor version-to-version
  column-naming differences in the openSMILE Python bindings.

- F0 frames where the tracker returns 0 Hz are unvoiced; we exclude them from
  mean/std so we don't bias pitch statistics toward silence.

- speech_rate is derived from librosa onset detection (energy/spectral flux onsets)
  as a syllable-rate proxy.  It is not a true syllable count but correlates well
  with perceived speaking speed across languages.

- Feature extraction is CPU-bound and blocking.  Run it in a thread pool executor
  from async code:
      features = await loop.run_in_executor(None, extract_features, wav_path)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)

# Minimum clip duration to attempt real extraction.
# Clips shorter than this have too few frames for stable statistics.
_MIN_DURATION_S: float = 1.0

# Neutral defaults returned when the clip is too short or extraction fails.
_NEUTRAL: dict = {
    "f0_mean": 0.0,
    "f0_std": 0.0,
    "loudness_mean": 0.0,
    "loudness_range": 0.0,
    "speech_rate": 0.0,
    "hnr": 0.0,
}

_smile = None  # cached opensmile.Smile instance


@dataclass
class ProsodicFeatures:
    """Output of the openSMILE feature extraction step."""
    raw: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)
    audio_duration_s: float = 0.0


def get_smile():
    """Return the cached opensmile.Smile instance (loaded once on first call)."""
    global _smile
    if _smile is None:
        import opensmile
        logger.info("Initialising openSMILE with ComParE_2016 …")
        _smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.ComParE_2016,
            feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
        )
        logger.info("openSMILE ready.")
    return _smile


def _find_col(df, *keywords: str) -> str | None:
    """Return the first column name that contains any of the given keywords (case-insensitive)."""
    cols = df.columns.tolist()
    for kw in keywords:
        matches = [c for c in cols if kw.lower() in c.lower()]
        if matches:
            return matches[0]
    return None


def extract_features(wav_path: str) -> dict:
    """Extract six prosodic scalars from a WAV file.

    Parameters
    ----------
    wav_path:
        Path to a WAV audio file (16 kHz mono recommended; see asr.py).

    Returns
    -------
    dict with keys:
        f0_mean       - mean fundamental frequency (Hz) of voiced frames
        f0_std        - pitch variability across voiced frames
        loudness_mean - mean log-energy across all frames
        loudness_range- dynamic range: max log-energy minus min log-energy
        speech_rate   - syllable-onset density (onsets per second, via librosa)
        hnr           - mean harmonics-to-noise ratio (dB) of voiced frames
    """
    import librosa

    # ------------------------------------------------------------------
    # 1. Load audio with librosa to measure duration and compute speech_rate.
    # ------------------------------------------------------------------
    y, sr = librosa.load(wav_path, sr=None, mono=True)
    duration_s: float = len(y) / sr

    if duration_s < _MIN_DURATION_S:
        logger.warning(
            "Clip at '%s' is %.2f s (< %.1f s minimum); returning neutral defaults.",
            wav_path,
            duration_s,
            _MIN_DURATION_S,
        )
        return dict(_NEUTRAL)

    # ------------------------------------------------------------------
    # 2. Speech rate — syllable onsets per second.
    #    onset_detect returns frame indices of energy/spectral-flux peaks.
    #    Each peak approximates one syllable nucleus, so count/duration ≈
    #    syllables per second.  High speech_rate → nervous, excited, or manic;
    #    low speech_rate → sad, fatigued, or deliberate.
    # ------------------------------------------------------------------
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr, units="frames")
    speech_rate: float = float(len(onset_frames)) / duration_s

    # ------------------------------------------------------------------
    # 3. openSMILE LLD extraction (ComParE_2016).
    # ------------------------------------------------------------------
    smile = get_smile()
    try:
        lld_df = smile.process_file(wav_path)
    except Exception as exc:
        logger.error("openSMILE extraction failed for '%s': %s", wav_path, exc)
        return dict(_NEUTRAL)

    if lld_df.empty:
        logger.warning("openSMILE returned empty DataFrame for '%s'.", wav_path)
        return dict(_NEUTRAL)

    # ------------------------------------------------------------------
    # 4. Locate relevant columns by keyword (version-safe).
    # ------------------------------------------------------------------
    f0_col       = _find_col(lld_df, "F0final_sma", "F0_sma", "F0")
    energy_col   = _find_col(lld_df, "pcm_LOGenergy_sma", "LOGenergy", "energy")
    hnr_col      = _find_col(lld_df, "HNRdBACF_sma", "HNR_sma", "HNR")

    # ------------------------------------------------------------------
    # 5. Compute per-feature statistics.
    # ------------------------------------------------------------------

    # f0_mean / f0_std — mean and spread of fundamental frequency (Hz).
    # High f0_mean → excitement, high arousal, or question intonation.
    # High f0_std  → emotionally variable speech (excited, angry, pleading);
    #                low f0_std → monotone, depressed, or controlled speech.
    if f0_col is not None:
        f0_vals = lld_df[f0_col].to_numpy(dtype=float)
        voiced  = f0_vals[f0_vals > 0]  # 0 Hz = unvoiced frame; exclude
        f0_mean = float(np.mean(voiced)) if voiced.size > 0 else 0.0
        f0_std  = float(np.std(voiced))  if voiced.size > 0 else 0.0
    else:
        logger.debug("F0 column not found in ComParE_2016 output.")
        f0_mean = f0_std = 0.0

    # loudness_mean — average log energy across the clip.
    # High loudness_mean → shouting, anger, or emphatic speech;
    # low loudness_mean  → whispering, subdued sadness, or fatigue.
    #
    # loudness_range — max minus min log energy (dynamic range).
    # High range → animated, expressive, or emotionally intense delivery;
    # low range  → flat affect, boredom, or monotone reading.
    if energy_col is not None:
        energy_vals    = lld_df[energy_col].to_numpy(dtype=float)
        loudness_mean  = float(np.mean(energy_vals))
        loudness_range = float(np.max(energy_vals) - np.min(energy_vals))
    else:
        logger.debug("Energy column not found in ComParE_2016 output.")
        loudness_mean = loudness_range = 0.0

    # hnr — harmonics-to-noise ratio (dB), voiced frames only.
    # High HNR (> 15 dB) → clear, relaxed, or happy voice;
    # low HNR  (< 5 dB)  → breathy, tense, crying, or dysphonic voice.
    if hnr_col is not None:
        hnr_vals = lld_df[hnr_col].to_numpy(dtype=float)
        if f0_col is not None:
            # Restrict HNR to voiced frames for a meaningful estimate.
            f0_vals  = lld_df[f0_col].to_numpy(dtype=float)
            hnr_vals = hnr_vals[f0_vals > 0]
        hnr = float(np.mean(hnr_vals)) if hnr_vals.size > 0 else 0.0
    else:
        logger.debug("HNR column not found in ComParE_2016 output.")
        hnr = 0.0

    return {
        "f0_mean":        f0_mean,
        "f0_std":         f0_std,
        "loudness_mean":  loudness_mean,
        "loudness_range": loudness_range,
        "speech_rate":    speech_rate,
        "hnr":            hnr,
    }
