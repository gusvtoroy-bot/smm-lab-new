"""Unified assistant core — one chat, one shared history, Haiku-routed.

Both entry points (the CLI in main.py and the Telegram bot) call respond(),
which classifies the message with router.route(), picks the matching
specialized system prompt, and always runs the answer on Sonnet 5.5.

The conversation history is SHARED across routes and kept identical so prompt
caching keeps working — only the system prompt changes per route. Web search
is enabled on the "ideas" route only.
"""

import os
import time
from dataclasses import dataclass, field
from datetime import datetime

import router
from analyst import build_system_prompt as build_analyst_prompt
from analyst import fetch_instagram_data, snapshot_ok
from anthropic_client import chat, chat_with_web_search
from researcher import MAX_SEARCHES_PER_CALL
from researcher import build_system_prompt as build_researcher_prompt
from writer import build_writer_prompt

MAX_HISTORY_MESSAGES = 24  # shared across all routes
IG_CACHE_TTL = 600  # reuse the IG snapshot across messages
ANALYST_MAX_TOKENS = 2000
DEFAULT_MAX_TOKENS = 4000

# "chat" route — general questions, small talk, follow-ups that fit no agent.
GENERAL_PROMPT = """You are the SMM Content Lab assistant — one social media expert
for one Instagram creator, chatting in a single ongoing conversation.

You answer general questions about Instagram, Reels, content strategy and social media
marketing in a helpful, direct way. You do NOT have their account data here — if they
ask something that needs their real numbers or want one of the specialized flows
(script, account analysis, content ideas), just say so briefly and point them to ask
for it directly (e.g. "ssenari yaz", "təhlil et", "3 reel fikri ver").

Always answer in Azerbaijani. Be concise — this is a chat, not a report."""


@dataclass
class State:
    """Per-user conversation state (the Telegram Session extends this)."""

    history: list = field(default_factory=list)
    ig_data: str = ""
    ig_fetched_at: float = 0.0
    last_file: str | None = None
    last_text: str = ""


@dataclass
class Reply:
    """One answer from the unified assistant."""

    text: str
    route: str
    filepath: str | None = None  # set when a script was saved to outputs/
    ig_missing: bool = False  # analyze route without a complete snapshot


def ensure_ig(state: State) -> str:
    """Fetch the IG snapshot on first use; reuse it while the cache is fresh.

    Only a COMPLETE snapshot is cached — a failed/partial fetch is never stored,
    so the next message tries again. Returns the data (or an error string).
    """
    if state.ig_data and time.monotonic() - state.ig_fetched_at < IG_CACHE_TTL:
        return state.ig_data
    ig_data = fetch_instagram_data()
    if snapshot_ok(ig_data):
        state.ig_data, state.ig_fetched_at = ig_data, time.monotonic()
    return ig_data


def _system_prompt(route: str, ig_data: str) -> str:
    if route == "script":
        return build_writer_prompt(ig_data)
    if route == "analyze":
        return build_analyst_prompt(ig_data)
    if route == "ideas":
        return build_researcher_prompt(ig_data)
    return GENERAL_PROMPT


def _append(history: list, question: str, answer: str) -> None:
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})
    if len(history) > MAX_HISTORY_MESSAGES:
        del history[: len(history) - MAX_HISTORY_MESSAGES]


def _save_script(answer: str, state: State) -> str | None:
    """Save a writer answer to outputs/ (same naming as before)."""
    os.makedirs("outputs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = f"outputs/script_{timestamp}.txt"
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(answer)
    state.last_file = filepath
    return filepath


def respond(text: str, state: State) -> Reply:
    """Route one message and answer it. Never raises on routing failures.

    The caller is responsible for keeping the UI alive during the call
    (the bot wraps this in a typing heartbeat).
    """
    ig_data = ensure_ig(state)

    route = router.route(text, state.history)
    state.last_text = text

    # Only "analyze" requires the snapshot; script/ideas/chat work regardless.
    if route == "analyze" and not snapshot_ok(ig_data):
        print(f"[ig] analyze blocked, snapshot incomplete: {ig_data[:300]}")
        return Reply(text="", route=route, ig_missing=True)

    system_prompt = _system_prompt(route, ig_data)

    if route == "ideas":
        answer = chat_with_web_search(
            system_prompt,
            text,
            max_uses=MAX_SEARCHES_PER_CALL,
            history=state.history,
            cache_system=True,
        )
    else:
        answer = chat(
            system_prompt,
            text,
            history=state.history,
            cache_system=True,
            max_tokens=ANALYST_MAX_TOKENS if route == "analyze" else DEFAULT_MAX_TOKENS,
        )

    _append(state.history, text, answer)

    filepath = None
    if route == "script":
        filepath = _save_script(answer, state)

    return Reply(text=answer, route=route, filepath=filepath)
