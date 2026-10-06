import os
import threading
import time

import requests
from dotenv import load_dotenv

load_dotenv()

_tls = threading.local()


def http_session() -> requests.Session:
    """Thread-local Session — reuses TCP/TLS connections, never shared across threads."""
    s = getattr(_tls, "session", None)
    if s is None:
        s = _tls.session = requests.Session()
    return s

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
if not ANTHROPIC_API_KEY:
    raise SystemExit("ANTHROPIC_API_KEY is missing from .env")
MODEL = "claude-sonnet-5-5"

# USD prices per million tokens (claude-sonnet-5-5 — same as claude-sonnet-5)
PRICE_INPUT = 2.0
PRICE_OUTPUT = 10.0
PRICE_CACHE_WRITE = 2.50
PRICE_CACHE_READ = 0.20
PRICE_PER_SEARCH = 0.01  # web search: $10 per 1,000 searches

HEADERS = {
    "x-api-key": ANTHROPIC_API_KEY,
    "anthropic-version": "2023-06-01",
    "Content-Type": "application/json",
}


def _extract_text(data: dict) -> str:
    return "".join(
        block["text"] for block in data["content"] if block.get("type") == "text"
    )


def _calc_cost(data: dict) -> float:
    """Estimate the USD cost of a completed Messages API request."""
    u = data.get("usage", {})
    cost = (
        u.get("input_tokens", 0) * PRICE_INPUT
        + u.get("cache_creation_input_tokens", 0) * PRICE_CACHE_WRITE
        + u.get("cache_read_input_tokens", 0) * PRICE_CACHE_READ
        + u.get("output_tokens", 0) * PRICE_OUTPUT
    ) / 1_000_000
    searches = u.get("server_tool_use", {}).get("web_search_requests", 0)
    return cost + searches * PRICE_PER_SEARCH


def _report(data: dict, budget: float) -> None:
    cost = _calc_cost(data)
    u = data.get("usage", {})
    searches = u.get("server_tool_use", {}).get("web_search_requests", 0)
    print(
        f"  [tokens in={u.get('input_tokens', 0)} "
        f"out={u.get('output_tokens', 0)} "
        f"cache_r={u.get('cache_read_input_tokens', 0)} "
        f"cache_w={u.get('cache_creation_input_tokens', 0)} "
        f"searches={searches} → ~${cost:.4f} / budget ${budget:.2f}]"
    )
    if cost > budget:
        print(f"  WARNING: over budget by ${cost - budget:.4f}")
    _accumulate(data, cost)


class AnthropicAPIError(RuntimeError):
    """Messages API call failed; message carries HTTP status and a body snippet."""


_RETRYABLE_STATUS = (429, 500, 529)
_MAX_ATTEMPTS = 3
_MAX_RETRY_AFTER = 30  # seconds; cap weird Retry-After headers


def _retry_delay(attempt: int, resp=None) -> float:
    """Retry-After when the server sends one, else 1s, 4s exponential backoff."""
    if resp is not None:
        ra = resp.headers.get("Retry-After")
        if ra:
            try:
                return min(float(ra), _MAX_RETRY_AFTER)
            except ValueError:
                pass
    return float(4 ** attempt)


def _post(payload: dict, budget: float, timeout: int) -> dict:
    """POST with retry on transient failures (429/500/529, network errors).

    The final raise carries the API's own error body so the console shows the
    real reason instead of a bare status code.
    """
    last_error = "unknown"
    for attempt in range(_MAX_ATTEMPTS):
        try:
            resp = http_session().post(
                "https://api.anthropic.com/v1/messages",
                headers=HEADERS,
                json=payload,
                timeout=timeout,
            )
        except (requests.ConnectionError, requests.Timeout) as e:
            last_error = f"network error: {e}"
            if attempt < _MAX_ATTEMPTS - 1:
                time.sleep(_retry_delay(attempt))
                continue
            raise AnthropicAPIError(
                f"Anthropic unreachable after {_MAX_ATTEMPTS} attempts — {last_error}"
            ) from e

        if resp.status_code in _RETRYABLE_STATUS and attempt < _MAX_ATTEMPTS - 1:
            last_error = f"HTTP {resp.status_code}: {(resp.text or '')[:300]}"
            time.sleep(_retry_delay(attempt, resp))
            continue

        if not resp.ok:
            raise AnthropicAPIError(
                f"Anthropic API error (HTTP {resp.status_code}): {(resp.text or '')[:300]}"
            )
        try:
            data = resp.json()
        except ValueError as e:
            raise AnthropicAPIError(
                f"Anthropic returned non-JSON body: {(resp.text or '')[:300]}"
            ) from e
        _report(data, budget)
        return data

    raise AnthropicAPIError(
        f"Anthropic API failed after {_MAX_ATTEMPTS} attempts — {last_error}"
    )


def _build_system(system_prompt: str, cache_system: bool):
    if cache_system:
        return [
            {
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral"},
            }
        ]
    return system_prompt


def _build_messages(history, user_prompt: str, *, cache: bool = False) -> list:
    """Assemble the message list; with cache=True also mark the reusable prefix.

    Two breakpoints are placed so each turn reads what the previous turn wrote:
    one on history[-2] — where the last request ended, so that prefix is a cache
    hit — and one on the final message, so the next turn can hit it. Callers'
    history dicts are never mutated (marked messages are shallow copies).
    Prefixes below the API's minimum cacheable length are silently not cached,
    which is harmless.
    """
    messages = list(history or [])
    messages.append({"role": "user", "content": user_prompt})
    if not cache:
        return messages
    marks = []
    if len(messages) >= 3:  # history[-2] == where the previous request ended
        marks.append(len(messages) - 3)
    marks.append(len(messages) - 1)
    for i in marks:
        messages[i] = _mark_cacheable(messages[i])
    return messages


def _mark_cacheable(msg: dict) -> dict:
    """Copy of `msg` with cache_control on its last content block."""
    content = msg.get("content")
    if isinstance(content, str):
        blocks = [{"type": "text", "text": content}]
    else:
        blocks = [dict(b) for b in content]
    blocks[-1]["cache_control"] = {"type": "ephemeral"}
    return {**msg, "content": blocks}


# ---------------------------------------------------------------- session totals

SESSION_WARN_USD = 1.0  # warn once per session when cumulative spend crosses this

_session_lock = threading.Lock()
_session_warned = False
_SESSION = {
    "calls": 0,
    "cost": 0.0,
    "input": 0,
    "output": 0,
    "cache_read": 0,
    "cache_write": 0,
    "searches": 0,
}


def _accumulate(data: dict, cost: float) -> None:
    global _session_warned
    u = data.get("usage", {})
    with _session_lock:
        s = _SESSION
        s["calls"] += 1
        s["cost"] += cost
        s["input"] += u.get("input_tokens", 0)
        s["output"] += u.get("output_tokens", 0)
        s["cache_read"] += u.get("cache_read_input_tokens", 0)
        s["cache_write"] += u.get("cache_creation_input_tokens", 0)
        s["searches"] += u.get("server_tool_use", {}).get("web_search_requests", 0)
        crossed = not _session_warned and s["cost"] >= SESSION_WARN_USD
        if crossed:
            _session_warned = True
            total = s["cost"]
    if crossed:
        print(
            f"  WARNING: session spend has reached ${SESSION_WARN_USD:.2f} "
            f"(now ~${total:.4f}) — press 0 / 🏠 Menyu to reset the meter."
        )


def session_summary() -> str:
    """One-line cumulative usage across every model call since the last reset."""
    with _session_lock:
        s = dict(_SESSION)
        warned = _session_warned
    if not s["calls"]:
        return "[session: no model calls yet]"
    over = f" ⚠️ over ${SESSION_WARN_USD:.0f}" if warned else ""
    return (
        f"[session: {s['calls']} calls, in={s['input']} out={s['output']} "
        f"cache_r={s['cache_read']} cache_w={s['cache_write']} "
        f"searches={s['searches']} → ~${s['cost']:.4f}{over}]"
    )


def reset_session_usage() -> None:
    global _session_warned
    with _session_lock:
        for k in _SESSION:
            _SESSION[k] = 0.0 if k == "cost" else 0
        _session_warned = False


def session_calls() -> int:
    with _session_lock:
        return _SESSION["calls"]


def _fill_usage(usage_out: dict, data: dict) -> None:
    if usage_out is None:
        return
    usage_out.update(data.get("usage", {}))
    usage_out["cost"] = _calc_cost(data)


def chat(
    system_prompt: str,
    user_prompt: str,
    *,
    history=None,
    cache_system: bool = False,
    max_tokens: int = 4000,
    budget: float = 0.10,
    timeout: int = 120,
    usage_out: dict | None = None,
) -> str:
    """Send a chat completion request to Anthropic Claude and return the response text.

    history: optional list of prior {"role", "content"} messages for multi-turn chat.
    cache_system: mark the conversation prefix with cache_control — the system
    prompt AND the message history — so repeated calls (e.g. the analyst loop
    re-sending the same IG data, or the next turn's growing history) are read
    at 10% of the normal input price instead of re-billed in full.
    max_tokens: hard cap on total output (incl. thinking) — bounds worst-case cost.
    budget: USD budget for one call; a warning is printed if exceeded.
    usage_out: optional dict filled with the response usage (tokens, cost, searches).
    """
    payload = {
        "model": MODEL,
        "max_tokens": max_tokens,
        "output_config": {"effort": "medium"},
        "system": _build_system(system_prompt, cache_system),
        "messages": _build_messages(history, user_prompt, cache=cache_system),
    }

    data = _post(payload, budget, timeout)
    _fill_usage(usage_out, data)
    return _extract_text(data)


def chat_with_web_search(
    system_prompt: str,
    user_prompt: str,
    max_uses: int = 2,
    *,
    history=None,
    cache_system: bool = False,
    max_tokens: int = 4000,
    budget: float = 0.15,
    timeout: int = 300,
    usage_out: dict | None = None,
) -> str:
    """Chat with Claude's server-side web search tool for up-to-date internet data."""
    payload = {
        "model": MODEL,
        "max_tokens": max_tokens,
        "output_config": {"effort": "medium"},
        "system": _build_system(system_prompt, cache_system),
        "messages": _build_messages(history, user_prompt, cache=cache_system),
        "tools": [
            {
                "type": "web_search_20260318",
                "name": "web_search",
                "max_uses": max_uses,
                "response_inclusion": "excluded",
            }
        ],
    }

    data = _post(payload, budget, timeout)
    _fill_usage(usage_out, data)
    return _extract_text(data)
