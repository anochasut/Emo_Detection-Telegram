"""
Entry point for:  python -m bot
"""

import config
from bot.telegram_handler import create_application


def main() -> None:
    config.configure_logging()
    config.validate()

    app = create_application()
    app.run_polling()


if __name__ == "__main__":
    main()
