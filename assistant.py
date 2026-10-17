"""Unified assistant core — one chat, one shared history, Haiku-routed.

Both entry points (the CLI in main.py and the Telegram bot) drive
respond_stream(), which classifies the message with router.route(), picks the
matching specialized system prompt, and streams the Sonnet answer token by
token so the UI can show text while it is still being generated.

The conversation history is SHARED across routes and kept identical so prompt
caching keeps working — only the system prompt changes per route. Web search
is enabled on the "ideas" route only. Instagram data comes from analyst's
shared background-fetched snapshot and never blocks a message — only the
"analyze" route ever fetches synchronously, and only with an empty cache.
"""

import os
from dataclasses import dataclass, field
from datetime import datetime

import analyst
import router
from analyst import build_system_prompt as build_analyst_prompt
from analyst import snapshot_ok
from anthropic_client import chat_stream
from researcher import MAX_SEARCHES_PER_CALL
from researcher import build_system_prompt as build_researcher_prompt
from writer import build_writer_prompt

MAX_HISTORY_MESSAGES = 24  # shared across all routes
ANALYST_MAX_TOKENS = 2000
DEFAULT_MAX_TOKENS = 4000
IDEAS_BUDGET = 0.15  # includes up to 2 server-side searches ($0.01 each)
DEFAULT_BUDGET = 0.10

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
    last_file: str | None = None
    last_text: str = ""


@dataclass
class Delta:
    """One streamed step: the route once known, then the text chunks."""

    chunk: str = ""
    route: str | None = None


@dataclass
class Reply:
    """One answer from the unified assistant."""

    text: str
    route: str
    filepath: str | None = None  # set when a script was saved to outputs/
    ig_missing: bool = False  # analyze route without a complete snapshot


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


def respond_stream(text: str, state: State):
    """Stream one answer: yields Delta(route=…) first, then Delta(chunk=…)s.

    Returns the final Reply (via StopIteration). Routing never crashes; an
    API failure mid-answer propagates to the caller, which shows an error
    card — history is not appended in that case. Instagram data is read from
    analyst's shared cache and never blocks, except the "analyze" route with
    an empty cache (the one place a message waits on Zernio).
    """
    route = router.route(text, state.history)
    state.last_text = text
    yield Delta(route=route)

    ig_data = analyst.cached_snapshot()

    # Only "analyze" requires the snapshot; script/ideas/chat work regardless.
    if route == "analyze":
        if not snapshot_ok(ig_data):
            print("[ig] analyze with empty cache — fetching snapshot now")
            ig_data = analyst.fetch_now()
        if not snapshot_ok(ig_data):
            print(f"[ig] analyze blocked, snapshot incomplete: {ig_data[:300]}")
            return Reply(text="", route=route, ig_missing=True)

    system_prompt = _system_prompt(route, ig_data)

    stream = chat_stream(
        system_prompt,
        text,
        history=state.history,
        cache_system=True,
        max_tokens=ANALYST_MAX_TOKENS if route == "analyze" else DEFAULT_MAX_TOKENS,
        budget=IDEAS_BUDGET if route == "ideas" else DEFAULT_BUDGET,
        max_uses=MAX_SEARCHES_PER_CALL if route == "ideas" else None,
    )

    pieces: list[str] = []
    for piece in stream:
        pieces.append(piece)
        yield Delta(chunk=piece)

    answer = "".join(pieces)
    _append(state.history, text, answer)

    filepath = None
    if route == "script":
        filepath = _save_script(answer, state)

    return Reply(text=answer, route=route, filepath=filepath)


def respond(text: str, state: State) -> Reply:
    """Non-streaming convenience wrapper: drain respond_stream() and return."""
    stream = respond_stream(text, state)
    while True:
        try:
            next(stream)
        except StopIteration as stop:
            return stop.value
