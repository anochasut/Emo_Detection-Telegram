"""
bot package
===========
Entry point for the telegram-emotion-bot application.

This package wires together all sub-modules:
  - telegram_handler  : Telegram Bot API integration (voice message I/O)
  - pipeline          : Orchestration of the full emotion-detection flow
  - asr               : Automatic Speech Recognition via Whisper
  - prosody           : Acoustic/prosodic feature extraction via openSMILE
  - emotion           : LLM-based emotion classification via Claude
  - formatter         : Formats structured emotion output into Telegram HTML

Design decision: keeping each concern in its own module makes it trivial to
swap out any single component (e.g. replace Whisper with a cloud ASR service)
without touching the rest of the codebase.
"""
