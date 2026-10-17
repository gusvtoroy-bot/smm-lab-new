import json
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
ROUTER_MODEL = "claude-haiku-5-5"

# USD prices per million tokens, per model.
#   claude-sonnet-5-5: same as claude-sonnet-5.
#   claude-haiku-5-5: $0.10 in / $0.50 out (prompts up to 100K). Cache rates
#   follow the family convention (write 1.25x, read 0.1x of input) — the router
#   never caches; they exist only so the cost math never misses a key.
PRICES = {
    "claude-sonnet-5-5": {
        "input": 2.0,
        "output": 10.0,
        "cache_write": 2.50,
        "cache_read": 0.20,
    },
    "claude-haiku-5-5": {
        "input": 0.10,
        "output": 0.50,
        "cache_write": 0.125,
        "cache_read": 0.01,
    },
}
# An unknown model id is priced like the default one — never crashes.
_FALLBACK_PRICES = PRICES[MODEL]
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


def _calc_cost(data: dict, model: str = MODEL) -> float:
    """Estimate the USD cost of a completed Messages API request for `model`."""
    p = PRICES.get(model, _FALLBACK_PRICES)
    u = data.get("usage", {})
    cost = (
        u.get("input_tokens", 0) * p["input"]
        + u.get("cache_creation_input_tokens", 0) * p["cache_write"]
        + u.get("cache_read_input_tokens", 0) * p["cache_read"]
        + u.get("output_tokens", 0) * p["output"]
    ) / 1_000_000
    searches = u.get("server_tool_use", {}).get("web_search_requests", 0)
    return cost + searches * PRICE_PER_SEARCH


def _report(data: dict, budget: float, model: str = MODEL, tag: str | None = None) -> None:
    """Print the per-call token/cost line; `tag` labels special calls (e.g. router)."""
    cost = _calc_cost(data, model)
    u = data.get("usage", {})
    searches = u.get("server_tool_use", {}).get("web_search_requests", 0)
    label = f"[{tag} " if tag else "["
    print(
        f"  {label}tokens in={u.get('input_tokens', 0)} "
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


def _post(payload: dict, budget: float, timeout: int, model: str = MODEL,
          tag: str | None = None) -> dict:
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
        _report(data, budget, model, tag)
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


def _fill_usage(usage_out: dict, data: dict, model: str = MODEL) -> None:
    if usage_out is None:
        return
    usage_out.update(data.get("usage", {}))
    usage_out["cost"] = _calc_cost(data, model)
    usage_out["model"] = model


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
    model: str = MODEL,
    effort: str = "medium",
    tag: str | None = None,
) -> str:
    """Send a chat completion request to Anthropic Claude and return the response text.

    history: optional list of prior {"role", "content"} messages for multi-turn chat.
    cache_system: mark the conversation prefix with cache_control — the system
    prompt AND the message history — so repeated calls (e.g. the analyst loop
    re-sending the same IG data, or the next turn's growing history) are read
    at 10% of the normal input price instead of re-billed in full.
    max_tokens: hard cap on total output (incl. thinking) — bounds worst-case cost.
    budget: USD budget for one call; a warning is printed if exceeded.
    usage_out: optional dict filled with the response usage (tokens, cost, model).
    model: Claude model id — pricing is looked up per model.
    effort: reasoning effort ("low" for the Haiku router, "medium" otherwise).
    tag: label for the per-call cost line (the router prints as "[router ...]").
    """
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "output_config": {"effort": effort},
        "system": _build_system(system_prompt, cache_system),
        "messages": _build_messages(history, user_prompt, cache=cache_system),
    }

    data = _post(payload, budget, timeout, model, tag)
    _fill_usage(usage_out, data, model)
    return _extract_text(data)


# ----------------------------------------------------------------- streaming


def _sse_events(resp):
    """Parse an SSE byte stream into JSON event dicts ("data: {...}" lines).

    Non-data lines (comments, event names, blank keep-alives) and malformed
    payloads are skipped — one bad line must never kill a live answer.
    """
    for raw in resp.iter_lines():
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", "replace")
        if not raw.startswith("data:"):
            continue
        payload = raw[5:].strip()
        if not payload:
            continue
        try:
            yield json.loads(payload)
        except ValueError:
            continue


def _stream_post(payload: dict, budget: float, timeout: int, model: str = MODEL,
                 tag: str | None = None):
    """Open a streaming Messages request; retry everything before first byte.

    Same retry policy as _post() for failures that can happen BEFORE the
    stream starts (connection errors, 429/500/529). Once bytes flow, errors
    are raised to the caller — a half-generated answer is never retried.
    Returns the opened response (iter_lines over SSE events).
    """
    last_error = "unknown"
    for attempt in range(_MAX_ATTEMPTS):
        try:
            resp = http_session().post(
                "https://api.anthropic.com/v1/messages",
                headers=HEADERS,
                json=payload,
                timeout=timeout,
                stream=True,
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
            resp.close()
            time.sleep(_retry_delay(attempt, resp))
            continue

        if not resp.ok:
            raise AnthropicAPIError(
                f"Anthropic API error (HTTP {resp.status_code}): {(resp.text or '')[:300]}"
            )
        return resp

    raise AnthropicAPIError(
        f"Anthropic API failed after {_MAX_ATTEMPTS} attempts — {last_error}"
    )


def chat_stream(
    system_prompt: str,
    user_prompt: str,
    *,
    history=None,
    cache_system: bool = False,
    max_tokens: int = 4000,
    budget: float = 0.10,
    timeout: int = 120,
    model: str = MODEL,
    effort: str = "medium",
    tag: str | None = None,
    max_uses: int | None = None,  # set to enable the server-side web search tool
):
    """Stream a chat completion: yields text deltas as they arrive.

    Same contract as chat() minus usage_out — cost is reported to the session
    meter when the stream finishes (usage arrives incrementally: input tokens
    in message_start, output tokens in the final message_delta). `max_uses`
    enables the web_search tool (ideas route). `timeout` is requests' read
    timeout, i.e. the maximum GAP between bytes, so a slow generation is
    never cut off mid-answer.
    """
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "stream": True,
        "output_config": {"effort": effort},
        "system": _build_system(system_prompt, cache_system),
        "messages": _build_messages(history, user_prompt, cache=cache_system),
    }
    if max_uses is not None:
        payload["tools"] = [
            {
                "type": "web_search_20260318",
                "name": "web_search",
                "max_uses": max_uses,
                "response_inclusion": "excluded",
            }
        ]

    resp = _stream_post(payload, budget, timeout, model, tag)
    usage: dict = {}
    try:
        for event in _sse_events(resp):
            kind = event.get("type")
            if kind == "message_start":
                usage.update(event.get("message", {}).get("usage", {}))
            elif kind == "content_block_delta":
                delta = event.get("delta", {})
                if delta.get("type") == "text_delta":
                    yield delta.get("text") or ""
            elif kind == "message_delta":
                usage.update(event.get("usage", {}))
            elif kind == "error":
                err = event.get("error", {})
                raise AnthropicAPIError(
                    f"Anthropic stream error: {err.get('type', '?')}: "
                    f"{str(err.get('message', ''))[:300]}"
                )
    finally:
        resp.close()
    _report({"usage": usage}, budget, model, tag)
