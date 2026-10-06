# SMM Content Lab

Terminal + Telegram bot with three Claude agents for Instagram content work:

| Agent | What it does |
|---|---|
| **Writer** | Writes Reel scripts (topic → niche → length) and saves them to `outputs/` |
| **Analyst** | Answers questions about your Instagram account (reach, engagement, top posts) |
| **Researcher** | Brainstorms content plans and trending topics, with live web search |

All model responses are in Azerbaijani.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in the values
```

Required environment variables (see `.env.example`):

- `ANTHROPIC_API_KEY` — https://console.anthropic.com/settings/keys
- `ZERNIO_API_KEY` — https://zernio.com/dashboard/api-keys
- `TELEGRAM_BOT_TOKEN` — from @BotFather
- `TELEGRAM_ALLOWED_USER_ID` — numeric Telegram id(s) allowed to use the bot,
  comma-separated for more than one (`111111111,222222222`); everyone else is ignored

## Run

Interactive CLI menu:

```bash
python main.py
```

Telegram bot (long-polling, runs independently of the CLI):

```bash
python telegram_bot.py
```

## Deploy to Railway

The repo is zero-config: Railpack detects `requirements.txt`, the `Procfile`
sets the start command to `python telegram_bot.py`, and `.python-version`
pins Python 3.14 (the same version the project is developed and tested on).

1. Push this repo to GitHub, then in Railway: **New Project → Deploy from GitHub repo**.
2. Add these service variables (Settings → Variables), or paste them from `.env`:

   ```
   ANTHROPIC_API_KEY=...
   ZERNIO_API_KEY=...
   TELEGRAM_BOT_TOKEN=...
   TELEGRAM_ALLOWED_USER_ID=111111111,222222222
   ```

3. Deploy. The bot starts long-polling immediately — no port, no healthcheck,
   no web service needed. To talk to it, open your bot in Telegram and press
   `/start`.

If Railway ever guesses the wrong start command, set it manually in
**Service Settings → Start Command** to `python telegram_bot.py` (or the
`RAILPACK_START_CMD` variable). The CLI entry point `main.py` is interactive
and must not be used as the start command.

### Notes for hosting

- Sessions are in memory — a restart clears every conversation.
- `outputs/` is created automatically at runtime and is git-ignored.
- Budgets are printed to the logs on every call: look for
  `[tokens in=… → ~$x / budget $y]`.
- Session spend meter: when cumulative cost crosses **$1** a one-time
  `WARNING: session spend has reached $1.00` is logged and the session line
  keeps an `⚠️ over $1` marker until the meter resets (`0` in the CLI,
  `🏠 Menyu` in Telegram).

## Project layout

- `main.py` — CLI menu
- `telegram_bot.py` — Telegram interface (inline-keyboard UI)
- `writer.py` / `analyst.py` / `researcher.py` — the three agents
- `anthropic_client.py` — shared Claude client, prompt caching, cost metering
- `ui.py` — Telegram HTML rendering and message splitting
