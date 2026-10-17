# SMM Content Lab

Terminal + Telegram app with ONE unified Claude assistant for Instagram
content work. There are no separate agents to choose from — you just write
in a single chat, a cheap Haiku router classifies each message, and the
answer always comes from Sonnet 5.5:

| Route | What it does |
|---|---|
| **Script** (🎬) | Writes a ready-to-film Instagram Reel script (topic → SENAR/KAPYON/HƏŞTEQLƏR, 30 s default) and saves it to `outputs/` |
| **Analyze** (📊) | Answers questions about your Instagram account (reach, engagement, top posts) using live Zernio data |
| **Ideas** (💡) | Brainstorms content plans and trending topics, with live web search |
| **Chat** | General questions and follow-ups |

Explicit phrases (e.g. `ssenari yaz`, `təhlil et`, `3 reel fikri ver`) route
instantly without a router call; anything unclear safely falls back to chat.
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

Unified CLI chat (just type; `quit` exits and prints the session cost):

```bash
python main.py
```

Telegram bot (long-polling, runs independently of the CLI):

```bash
python telegram_bot.py
```

Tests (stdlib `unittest`, everything mocked — no API calls, no new deps):

```bash
python -m unittest discover -s tests -t .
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

- Answers stream: the bot edits the status card with the text as it is
  generated (~1 edit/sec), so replies start appearing in ~2 s instead of
  waiting for the whole answer.
- The Instagram snapshot is fetched in the background at startup and
  refreshed every 10 min — messages never wait on Zernio (only the analyze
  route does a blocking fetch when no snapshot exists yet).
- Sessions are in memory — a restart clears every conversation (the IG
  snapshot is re-fetched in the background after a restart).
- `outputs/` is created automatically at runtime and is git-ignored.
- Budgets are printed to the logs on every call: look for
  `[tokens in=… → ~$x / budget $y]` (router calls show as `[router …]`).
- Session spend meter: when cumulative cost crosses **$1** a one-time
  `WARNING: session spend has reached $1.00` is logged and the session line
  keeps an `⚠️ over $1` marker until the meter resets (`quit` in the CLI,
  `🏠 Menyu` in Telegram).

## Project layout

- `main.py` — unified CLI chat (same flow as the bot; streams answers)
- `telegram_bot.py` — Telegram interface (inline-keyboard UI, quick chips; answers stream into the status card ~1 edit/sec)
- `assistant.py` — the unified core: routing → prompt selection → streamed answer, one shared history
- `router.py` — Haiku router: classifies each message (script / analyze / ideas / chat)
- `writer.py` / `analyst.py` / `researcher.py` — the specialized prompts + Instagram data fetching (`analyst` also keeps one shared snapshot, fetched in the background and refreshed when stale)
- `anthropic_client.py` — shared Claude client (SSE streaming, retries), per-model pricing, prompt caching, cost metering
- `ui.py` — Telegram HTML rendering and message splitting
- `tests/` — unit tests (router parsing/fallback, cost math, streaming, snapshot cache)
