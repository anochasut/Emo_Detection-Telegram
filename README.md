# telegram-emotion-bot

A Telegram bot that analyses the **emotional content** of voice messages by
combining local speech recognition, acoustic feature extraction, and an LLM.

| Layer | Technology | Role |
|---|---|---|
| Speech-to-text | OpenAI Whisper (local) | Transcribes spoken words |
| Prosodic features | openSMILE · ComParE_2016 | Extracts pitch, loudness, speech rate, voice clarity |
| Emotion classifier | Anthropic Claude Haiku | Interprets text + acoustics → emotion label + confidence |
| Telegram I/O | python-telegram-bot v20 | Receives voice notes, sends formatted HTML replies |

Audio never leaves your server — only the transcript and acoustic summary are
sent to the Anthropic API.

---

## Architecture

```
Telegram voice note (OGG/Opus)
        │
        ▼
telegram_handler.py   — downloads bytes, dispatches to pipeline
        │
        ▼
pipeline.py           — orchestrates the analysis
    ├── asr.py        — Whisper transcription        (thread pool)
    ├── prosody.py    — openSMILE feature extraction (thread pool, parallel)
    └── emotion.py    — Claude Haiku classification  (async HTTP)
        │
        ▼
formatter.py          — converts emotion dict → Telegram HTML string
        │
        ▼
Telegram reply
```

ASR and prosody run in **parallel** (via `asyncio.gather` + thread pool) to
minimise latency. Total pipeline time is `max(t_asr, t_prosody) + t_llm`
rather than the sequential sum.

---

## Setup

### 1. Install ffmpeg

ffmpeg is required by both Whisper (audio decoding) and pydub (OGG → WAV
conversion). Install it before anything else.

**Ubuntu / Debian**
```bash
sudo apt update && sudo apt install -y ffmpeg
```

**macOS (Homebrew)**
```bash
brew install ffmpeg
```

**Windows**
1. Download a build from <https://ffmpeg.org/download.html>
   (e.g. the *gyan.dev* full build).
2. Extract it and add the `bin/` folder to your `PATH` environment variable.
3. Verify: open a new terminal and run `ffmpeg -version`.

### 2. Get a Telegram bot token

1. Open Telegram and start a chat with [@BotFather](https://t.me/BotFather).
2. Send `/newbot` and follow the prompts (choose a name and username).
3. BotFather replies with a token in the format `123456789:ABC-DEF...`.
4. Copy it — you will put it in `.env` in the next step.

### 3. Get an Anthropic API key

1. Sign in at <https://console.anthropic.com/>.
2. Navigate to **API Keys → Create Key**.
3. Copy the key — it is shown only once.

### 4. Clone and install

```bash
git clone https://github.com/your-org/telegram-emotion-bot.git
cd telegram-emotion-bot

# Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# Install PyTorch first — CPU-only build is smaller and sufficient
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
pip install -r requirements.txt
```

### 5. Configure

```bash
cp .env.example .env
```

Open `.env` and fill in at minimum:

```
TELEGRAM_BOT_TOKEN=123456789:ABC-DEF...
ANTHROPIC_API_KEY=sk-ant-...
```

All other variables have sensible defaults. See [`.env.example`](.env.example)
for the full list with explanations.

### 6. Run

```bash
python -m bot
```

The bot prints a startup log line and begins polling Telegram for messages.
Send it a voice message to test it.

---

## Environment variables

| Variable | Default | Required | Description |
|---|---|---|---|
| `TELEGRAM_BOT_TOKEN` | — | **Yes** | Bot token from @BotFather |
| `ANTHROPIC_API_KEY` | — | **Yes** | API key from console.anthropic.com |
| `WHISPER_MODEL` | `base` | No | Whisper model size: `tiny` · `base` · `small` · `medium` · `large` |
| `LOG_LEVEL` | `INFO` | No | Python logging level: `DEBUG` · `INFO` · `WARNING` · `ERROR` |

---

## Whisper model sizes

| Model | Size | Notes |
|---|---|---|
| `tiny` | ~75 MB | Fastest; lowest accuracy |
| `base` | ~145 MB | **Default** — good for short clips |
| `small` | ~465 MB | Better for non-English languages |
| `medium` | ~1.5 GB | Strong multilingual accuracy |
| `large` | ~3.0 GB | Best accuracy; needs ~10 GB RAM |

Models are downloaded automatically from the internet on first run and
cached in `~/.cache/whisper`.

---

## Emotion labels

The classifier returns one of six canonical labels:

`happy` · `sad` · `angry` · `anxious` · `neutral` · `excited`

Each response includes a confidence score and a one-sentence explanation.

---

## Module reference

| File | Purpose |
|---|---|
| `config.py` | All settings via environment variables; startup validation |
| `bot/telegram_handler.py` | Telegram handlers: `/start`, voice messages, errors |
| `bot/pipeline.py` | Orchestrates ASR + prosody + LLM + formatting |
| `bot/asr.py` | Whisper transcription wrapper (OGG → text) |
| `bot/prosody.py` | openSMILE ComParE_2016 feature extraction |
| `bot/emotion.py` | Claude Haiku emotion classifier with retry logic |
| `bot/formatter.py` | Emotion dict → Telegram HTML string |

---

## Development

```bash
# Run with verbose logging
LOG_LEVEL=DEBUG python -m bot

# Check for import errors without starting the bot
python -c "import bot.pipeline; import config; config.validate()"
```

### GPU inference

To use a GPU for Whisper, install the CUDA-enabled PyTorch build and set
`WHISPER_MODEL` to `medium` or `large`:

```bash
# CUDA 12.x
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

---

## Troubleshooting

**`FileNotFoundError: [Errno 2] No such file or directory: 'ffmpeg'`**
ffmpeg is not on your PATH. Follow the install instructions in Step 1 above.

**`RuntimeError: Missing required environment variables`**
`.env` is missing or the required keys are empty. Run `cp .env.example .env`
and fill in `TELEGRAM_BOT_TOKEN` and `ANTHROPIC_API_KEY`.

**`telegram.error.InvalidToken`**
The bot token in `.env` is incorrect. Double-check with @BotFather.

**Whisper downloads a model on first run**
This is expected. The model file is cached in `~/.cache/whisper` and only
downloaded once.
