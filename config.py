"""
config.py
=========
Centralised configuration for telegram-emotion-bot.

All values are read from environment variables.  If a .env file is present
in the working directory it is loaded automatically at import time via
python-dotenv, so the rest of the codebase never needs to call load_dotenv()
directly.

Usage
-----
    from config import TELEGRAM_BOT_TOKEN, ANTHROPIC_API_KEY, WHISPER_MODEL
    # or call validate() at startup to fail fast on missing required vars

Design decisions
----------------
- Plain os.environ reads rather than pydantic-settings keeps the dependency
  list minimal and the module import-time cost near zero.
- Required secrets are stored as plain strings in memory (not in a SecretStr
  wrapper) for simplicity; do not log them.
- validate() is designed to be called once at startup (e.g. from __main__.py)
  so that the process fails with a clear error message rather than an
  obscure AttributeError later.
"""

from __future__ import annotations

import logging
import os

from dotenv import load_dotenv

# Load .env into os.environ before we read any values.
# This is a no-op if the file does not exist (dotenv silently skips it).
load_dotenv()

# ---------------------------------------------------------------------------
# Telegram
# ---------------------------------------------------------------------------
# Required.  Obtain from @BotFather on Telegram.
TELEGRAM_BOT_TOKEN: str = os.environ.get("TELEGRAM_BOT_TOKEN", "")

# ---------------------------------------------------------------------------
# Anthropic / Claude
# ---------------------------------------------------------------------------
# Required.  Obtain from https://console.anthropic.com/
ANTHROPIC_API_KEY: str = os.environ.get("ANTHROPIC_API_KEY", "")

# ---------------------------------------------------------------------------
# Whisper (ASR)
# ---------------------------------------------------------------------------
# Whisper model variant: tiny | base | small | medium | large
# "base" is the default — good balance of speed and accuracy on CPU.
# Larger models improve accuracy but require more memory and time.
WHISPER_MODEL: str = os.environ.get("WHISPER_MODEL", "base")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
# Standard Python logging level string.
# Accepted values: DEBUG | INFO | WARNING | ERROR | CRITICAL
LOG_LEVEL: str = os.environ.get("LOG_LEVEL", "INFO")

# ---------------------------------------------------------------------------
# Startup validation
# ---------------------------------------------------------------------------

_REQUIRED: list[tuple[str, str]] = [
    (
        "TELEGRAM_BOT_TOKEN",
        "get yours from @BotFather on Telegram — https://t.me/BotFather",
    ),
    (
        "ANTHROPIC_API_KEY",
        "get yours at https://console.anthropic.com/",
    ),
]


def validate() -> None:
    """Check that all required environment variables are set.

    Call this once at process startup so the bot fails immediately with a
    clear, actionable message rather than crashing later with an obscure
    error when the missing value is first used.

    Raises
    ------
    RuntimeError
        If one or more required variables are empty or unset.  The message
        names every missing variable and explains where to obtain each value.
    """
    missing = [
        f"  {name:30s}  {hint}"
        for name, hint in _REQUIRED
        if not os.environ.get(name, "").strip()
    ]

    if missing:
        lines = "\n".join(missing)
        raise RuntimeError(
            "Missing required environment variables:\n\n"
            f"{lines}\n\n"
            "Set them in a .env file (copy .env.example → .env) "
            "or export them in your shell before starting the bot."
        )


def configure_logging() -> None:
    """Apply LOG_LEVEL to the root logger.

    Call this once at startup, before any other module logs anything.
    """
    level = getattr(logging, LOG_LEVEL.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("telegram").setLevel(logging.WARNING)
