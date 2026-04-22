"""
telegram_handler.py
===================
Telegram Bot API integration layer built on python-telegram-bot v20 (async).

Responsibilities
----------------
1. Receive voice messages from users.
2. Send an immediate typing indicator so users see activity while the
   pipeline runs (ASR + prosody + LLM can take 4-8 seconds total).
3. Download the OGG/Opus bytes that Telegram attaches to every voice note.
4. Pass the bytes to pipeline.run() and await the HTML result.
5. Reply with the formatted HTML string using parse_mode=HTML.
6. Handle errors gracefully: send a user-friendly fallback rather than
   silently failing or leaking internal exception text.

Design decisions
----------------
- python-telegram-bot v20 is fully asyncio-native.  Every handler is an
  async def, so the event loop is never blocked by slow I/O.

- We download voice bytes directly (download_as_bytearray) rather than
  saving to a path here.  The pipeline owns the temp-file lifecycle, which
  keeps this module thin and focused on Telegram protocol only.

- TELEGRAM_BOT_TOKEN is read from the environment.  config.py is a
  placeholder; direct os.environ access is used until it is implemented.

- The Application is built in create_application() and returned to the
  caller so that start/stop lifecycle is controlled externally (e.g. from
  a __main__.py or a FastAPI lifespan hook), not baked into this module.

Public functions
----------------
create_application() -> Application
handle_start(update, context) -> None
handle_voice(update, context) -> None
handle_error(update, context) -> None
"""

from __future__ import annotations

import logging
import os

from telegram import Update
from telegram.constants import ChatAction, ParseMode
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from bot import formatter, pipeline

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Bot description shown on /start
# ---------------------------------------------------------------------------
_START_TEXT = (
    "<b>🎙️ Emotion Detector Bot</b>\n\n"
    "Send me a <b>voice message</b> and I'll analyse it for emotional tone "
    "using speech recognition and acoustic analysis.\n\n"
    "<b>How it works:</b>\n"
    "1. Your voice is transcribed with OpenAI Whisper (runs locally — "
    "audio never leaves this server).\n"
    "2. Acoustic features (pitch, loudness, speech rate) are extracted.\n"
    "3. Claude Haiku combines both to identify your emotional state.\n\n"
    "<i>Just send a voice message to get started.</i>"
)

# User-facing message when something goes wrong before the pipeline runs
# (e.g. download failure).  Pipeline failures use formatter.format_error().
_GENERIC_ERROR_TEXT = (
    "<b>⚠️ Something went wrong</b>\n"
    "<i>I couldn't process that voice message. Please try again.</i>"
)


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

async def handle_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Reply to /start with a description of what the bot does."""
    await update.message.reply_text(_START_TEXT, parse_mode=ParseMode.HTML)


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Process an incoming voice message end-to-end.

    Flow
    ----
    1. Send a typing indicator immediately so the user sees activity.
    2. Download the OGG/Opus bytes attached to the voice message.
    3. Pass the bytes to pipeline.run() and await the HTML result.
    4. Reply with the result using HTML parse_mode.
    """
    message = update.effective_message
    chat_id = update.effective_chat.id

    # 1. Typing indicator — shown to the user while we process.
    #    We do this before any I/O so the feedback is as fast as possible.
    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)

    # 2. Download the voice file as raw bytes.
    try:
        voice_file = await message.voice.get_file()
        ogg_bytes: bytes = bytes(await voice_file.download_as_bytearray())
    except Exception as exc:
        logger.error("Failed to download voice file: %s", exc)
        await message.reply_text(_GENERIC_ERROR_TEXT, parse_mode=ParseMode.HTML)
        return

    logger.info(
        "Received voice message: file_id=%s size=%d bytes",
        message.voice.file_id,
        len(ogg_bytes),
    )

    # 3 & 4. Run the pipeline and reply.
    try:
        html_result = await pipeline.run(ogg_bytes)
        await message.reply_text(html_result, parse_mode=ParseMode.HTML)
    except pipeline.PipelineError as exc:
        logger.error("Pipeline error for chat %s: %s", chat_id, exc)
        await message.reply_text(
            formatter.format_error(str(exc)), parse_mode=ParseMode.HTML
        )
    except Exception as exc:
        logger.exception("Unexpected error processing voice message: %s", exc)
        await message.reply_text(_GENERIC_ERROR_TEXT, parse_mode=ParseMode.HTML)


async def handle_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Global error handler for uncaught exceptions in any handler.

    Logs the exception and, if the update contains a message, sends a
    user-friendly fallback so the user is never left with no response.
    """
    logger.error("Unhandled exception in update %s: %s", update, context.error, exc_info=context.error)

    # Try to notify the user if we have an addressable message.
    if isinstance(update, Update) and update.effective_message:
        try:
            await update.effective_message.reply_text(
                _GENERIC_ERROR_TEXT, parse_mode=ParseMode.HTML
            )
        except Exception:
            pass  # If even the error reply fails, log above is sufficient.


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

def create_application() -> Application:
    """Build and return a configured python-telegram-bot Application.

    Reads the bot token from the TELEGRAM_BOT_TOKEN environment variable.
    Registers all command and message handlers.

    Returns
    -------
    Application
        Ready to call .run_polling() or .run_webhook() on.
    """
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    if not token:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN environment variable is not set. "
            "Set it in your .env file or shell before starting the bot."
        )

    app = Application.builder().token(token).build()
    _register_handlers(app)
    logger.info("Telegram application built and handlers registered.")
    return app


def _register_handlers(app: Application) -> None:
    """Attach all handlers to the Application instance."""
    app.add_handler(CommandHandler("start", handle_start))
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_error_handler(handle_error)
