"""Haiku router: classify each user message into one of four routes.

route() costs at most one tiny Haiku call — explicit override phrases match
for free before the model is touched — and can never crash the conversation:
any API failure, empty reply, unknown or ambiguous label falls back to "chat".
"""

import re

from anthropic_client import ROUTER_MODEL, chat

LABELS = ("script", "analyze", "ideas", "chat")
FALLBACK = "chat"

ROUTER_MAX_TOKENS = 8  # one label, nothing more
ROUTER_BUDGET = 0.005  # USD — a classification is fractions of a cent
ROUTER_TIMEOUT = 20
CONTEXT_TURNS = 3  # recent messages sent along for follow-up context
CLIP_CHARS = 200  # per context message

# Explicit user overrides — checked before calling the model (free + instant).
# Lowercase substrings of the message; first match wins.
OVERRIDES = (
    # script
    ("ssenari yaz", "script"),
    ("ssenari yaz", "script"),
    ("reel ssenari", "script"),
    ("сценарий", "script"),
    ("write a script", "script"),
    ("write me a script", "script"),
    # analyze
    ("analiz et", "analyze"),
    ("təhlil et", "analyze"),
    ("tahlil et", "analyze"),
    ("проанализируй", "analyze"),
    ("analyze my", "analyze"),
    # ideas
    ("reel fik", "ideas"),  # fikir / fikri
    ("fikir ver", "ideas"),
    ("content plan", "ideas"),
    ("kontent plan", "ideas"),
    ("brainstorm", "ideas"),
    ("мозговой штурм", "ideas"),
)

ROUTER_SYSTEM = """You are a message classifier for an Instagram SMM assistant.
Label the user's LAST message with exactly one of:

script   — write an Instagram Reel script/caption, or revise one they already got
analyze  — analyze their own account performance (reach, engagement, posts)
ideas    — content ideas, trend topics, a content plan, brainstorming
chat     — anything else: general questions, small talk, follow-ups that fit none

The recent conversation gives context: a short follow-up like "daha qısa elə"
or "make it shorter" keeps the label of what it refers to.

The message may be in Azerbaijani, Russian or English.

Reply with ONLY the label — no punctuation, no explanation."""

_TOKEN_SPLIT = re.compile(r"[\s*_#`.,;:!?()\[\]•\-—]+")


def parse_label(raw) -> str:
    """Strictly parse the router's reply.

    Exactly one known label among the tokens wins; anything else — empty,
    None, unknown words, or two labels at once — falls back to "chat".
    """
    if not isinstance(raw, str) or not raw.strip():
        return FALLBACK
    found = {t for t in _TOKEN_SPLIT.split(raw.strip().lower()) if t in LABELS}
    if len(found) == 1:
        return found.pop()
    return FALLBACK


def _clip(text: str) -> str:
    text = str(text).replace("\n", " ").strip()
    return text if len(text) <= CLIP_CHARS else text[: CLIP_CHARS - 1] + "…"


def _context_prompt(message: str, recent_history) -> str:
    """The last few turns plus the new message, one per line."""
    lines = [
        f"{'User' if m.get('role') == 'user' else 'Assistant'}: "
        f"{_clip(m.get('content') or '')}"
        for m in list(recent_history or [])[-CONTEXT_TURNS:]
    ]
    lines.append(f"User: {_clip(message)}")
    return "\n".join(lines)


def route(message: str, recent_history=None) -> str:
    """Classify one user message: override phrases first, then one Haiku call."""
    text = (message or "").strip().lower()
    if not text:
        return FALLBACK
    for phrase, label in OVERRIDES:
        if phrase in text:
            return label
    try:
        raw = chat(
            ROUTER_SYSTEM,
            _context_prompt(message, recent_history),
            model=ROUTER_MODEL,
            effort="low",
            max_tokens=ROUTER_MAX_TOKENS,
            budget=ROUTER_BUDGET,
            timeout=ROUTER_TIMEOUT,
            tag="router",
        )
    except Exception:
        return FALLBACK
    return parse_label(raw)
