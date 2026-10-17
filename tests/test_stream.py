"""Tests for SSE streaming, the shared IG snapshot cache, and respond_stream.

No real API calls: the Anthropic client is mocked everywhere, and a fake key
is installed before import so the process never holds a real one.

Run:  python -m unittest discover -s tests -t .
"""

import contextlib
import io
import os
import sys
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Must happen before anthropic_client import (it fails fast without a key).
os.environ["ANTHROPIC_API_KEY"] = "test-key-not-real"

import analyst  # noqa: E402
import anthropic_client  # noqa: E402
import assistant  # noqa: E402

COMPLETE = """PROFILE:
  Username: demo_creator
ACCOUNT INSIGHTS
  reach: 1234
RECENT POSTS:
  Post 1: ...
"""


def sse(*events: str) -> list[bytes]:
    return [f"data: {e}".encode() for e in events]


class FakeResp:
    """Minimal streaming response: iter_lines() over prepared SSE bytes."""

    status_code = 200
    ok = True
    headers = {}

    def __init__(self, lines):
        self._lines = lines
        self.closed = False

    def iter_lines(self):
        yield from self._lines

    def close(self):
        self.closed = True


class SnapshotCacheTests(unittest.TestCase):
    """analyst's shared snapshot cache — complete data only, never blocks."""

    def setUp(self):
        with analyst._cache_lock:
            analyst._snapshot = ""
            analyst._snapshot_at = 0.0
            analyst._prefetching = False

    tearDown = setUp

    def test_incomplete_is_never_stored(self):
        self.assertFalse(analyst._store_snapshot("error: no account"))
        with analyst._cache_lock:
            self.assertEqual(analyst._snapshot, "")
        self.assertFalse(analyst.snapshot_fresh())

    def test_complete_is_stored_and_fresh(self):
        self.assertTrue(analyst._store_snapshot(COMPLETE))
        self.assertEqual(analyst.cached_snapshot(), COMPLETE)
        self.assertTrue(analyst.snapshot_fresh())

    def test_empty_cache_returns_empty_and_schedules_prefetch(self):
        with mock.patch("analyst.start_prefetch") as sp:
            self.assertEqual(analyst.cached_snapshot(), "")
            sp.assert_called_once()

    def test_fresh_cache_does_not_schedule_prefetch(self):
        analyst._store_snapshot(COMPLETE)
        with mock.patch("analyst.start_prefetch") as sp:
            self.assertEqual(analyst.cached_snapshot(), COMPLETE)
            sp.assert_not_called()

    def test_stale_is_served_immediately_and_refreshed_in_background(self):
        analyst._store_snapshot(COMPLETE)
        with analyst._cache_lock:
            analyst._snapshot_at = time.monotonic() - analyst.SNAPSHOT_TTL - 1
        with mock.patch("analyst.start_prefetch") as sp:
            self.assertEqual(analyst.cached_snapshot(), COMPLETE)  # never blocks
            sp.assert_called_once()
        self.assertFalse(analyst.snapshot_fresh())

    def test_prefetch_is_single_flight_and_stores_result(self):
        release = threading.Event()

        def slow_fetch():
            release.wait(2)
            return COMPLETE

        with mock.patch.object(analyst, "fetch_instagram_data", side_effect=slow_fetch):
            self.assertTrue(analyst.start_prefetch())
            self.assertFalse(analyst.start_prefetch())  # already running
            release.set()
            deadline = time.monotonic() + 2
            while analyst._prefetching and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertFalse(analyst._prefetching)
        self.assertEqual(analyst._snapshot, COMPLETE)

    def test_fetch_now_blocks_and_stores(self):
        with mock.patch.object(analyst, "fetch_instagram_data", return_value=COMPLETE):
            self.assertEqual(analyst.fetch_now(), COMPLETE)
        self.assertEqual(analyst._snapshot, COMPLETE)


class SSEEventsTests(unittest.TestCase):
    """anthropic_client._sse_events — JSON per data line, noise skipped."""

    def test_parses_data_lines_and_skips_noise(self):
        lines = [
            b": comment",
            b"",
            b"event: message_start",
            b'data: {"type": "message_start"}',
            b"data: {broken json",
            b'data: {"type": "ping"}',
        ]
        events = list(anthropic_client._sse_events(FakeResp(lines)))
        self.assertEqual(events, [{"type": "message_start"}, {"type": "ping"}])

    def test_utf8_survives(self):
        text = 'data: {"text": "sən, necəsən?"}'.encode("utf-8")
        events = list(anthropic_client._sse_events(FakeResp([text])))
        self.assertEqual(events, [{"text": "sən, necəsən?"}])


class ChatStreamTests(unittest.TestCase):
    """anthropic_client.chat_stream — deltas out, cost reported at the end."""

    EVENTS = sse(
        '{"type":"message_start","message":{"usage":{"input_tokens":100,'
        '"cache_read_input_tokens":10,"output_tokens":1}}}',
        '{"type":"content_block_delta","delta":{"type":"text_delta","text":"Salam!"}}',
        '{"type":"content_block_delta","delta":{"type":"text_delta","text":" Necəsən?"}}',
        '{"type":"message_delta","usage":{"output_tokens":42}}',
        '{"type":"message_stop"}',
    )

    def test_yields_text_and_reports_cost(self):
        resp = FakeResp(self.EVENTS)
        out = io.StringIO()
        with mock.patch.object(anthropic_client, "_stream_post", return_value=resp) as post:
            with contextlib.redirect_stdout(out):
                chunks = list(anthropic_client.chat_stream("sys", "hi"))
        self.assertEqual("".join(chunks), "Salam! Necəsən?")
        self.assertTrue(resp.closed)
        report = out.getvalue()
        self.assertIn("tokens in=100", report)
        self.assertIn("out=42", report)
        payload = post.call_args.args[0]
        self.assertTrue(payload["stream"])
        self.assertNotIn("tools", payload)

    def test_max_uses_enables_web_search_tool(self):
        with mock.patch.object(anthropic_client, "_stream_post", return_value=FakeResp([])) as post:
            list(anthropic_client.chat_stream("sys", "hi", max_uses=2))
        payload = post.call_args.args[0]
        self.assertEqual(payload["tools"][0]["max_uses"], 2)

    def test_error_event_raises(self):
        resp = FakeResp(sse('{"type":"error","error":{"type":"overloaded_error","message":"later"}}'))
        with mock.patch.object(anthropic_client, "_stream_post", return_value=resp):
            with self.assertRaises(anthropic_client.AnthropicAPIError):
                list(anthropic_client.chat_stream("sys", "hi"))


def drain(stream):
    """Run a respond_stream generator to completion; return (deltas, reply)."""
    deltas = []
    while True:
        try:
            deltas.append(next(stream))
        except StopIteration as stop:
            return deltas, stop.value


class RespondStreamTests(unittest.TestCase):
    """assistant.respond_stream — route first, then chunks, then the Reply."""

    def setUp(self):
        with analyst._cache_lock:
            analyst._snapshot = ""
            analyst._snapshot_at = 0.0
            analyst._prefetching = False

    tearDown = setUp

    @staticmethod
    def _chunks(*pieces):
        return lambda *a, **k: iter(pieces)

    def test_route_first_then_chunks_and_history_appended(self):
        state = assistant.State()
        with mock.patch("assistant.router.route", return_value="chat"), \
             mock.patch("assistant.analyst.cached_snapshot", return_value=""), \
             mock.patch("assistant.chat_stream", side_effect=self._chunks("Salam", " dünya")):
            deltas, reply = drain(assistant.respond_stream("salam", state))
        self.assertEqual(deltas[0].route, "chat")
        self.assertEqual("".join(d.chunk for d in deltas if d.chunk), "Salam dünya")
        self.assertEqual(reply.text, "Salam dünya")
        self.assertEqual(reply.route, "chat")
        self.assertEqual(state.last_text, "salam")
        self.assertEqual(len(state.history), 2)

    def test_analyze_without_snapshot_is_blocked_without_streaming(self):
        state = assistant.State()
        with mock.patch("assistant.router.route", return_value="analyze"), \
             mock.patch("assistant.analyst.cached_snapshot", return_value="fetch failed"), \
             mock.patch("assistant.analyst.fetch_now", return_value="fetch failed"), \
             mock.patch("assistant.chat_stream") as cs:
            deltas, reply = drain(assistant.respond_stream("təhlil et", state))
        self.assertTrue(reply.ig_missing)
        self.assertEqual(deltas[0].route, "analyze")
        cs.assert_not_called()
        self.assertEqual(state.history, [])  # blocked turns never pollute history

    def test_analyze_uses_cached_snapshot_without_blocking(self):
        state = assistant.State()
        with mock.patch("assistant.router.route", return_value="analyze"), \
             mock.patch("assistant.analyst.cached_snapshot", return_value=COMPLETE), \
             mock.patch("assistant.analyst.fetch_now") as fetch, \
             mock.patch("assistant.chat_stream", side_effect=self._chunks("ok")) as cs:
            _, reply = drain(assistant.respond_stream("təhlil et", state))
        fetch.assert_not_called()
        self.assertFalse(reply.ig_missing)
        self.assertIn("demo_creator", cs.call_args.args[0])

    def test_script_route_saves_file(self):
        state = assistant.State()
        with mock.patch("assistant.router.route", return_value="script"), \
             mock.patch("assistant.analyst.cached_snapshot", return_value=""), \
             mock.patch("assistant.chat_stream", side_effect=self._chunks("SENAR: ...")), \
             mock.patch("assistant._save_script", return_value="outputs/script_x.txt") as save:
            _, reply = drain(assistant.respond_stream("ssenari yaz", state))
        save.assert_called_once()
        self.assertEqual(reply.filepath, "outputs/script_x.txt")

    def test_ideas_route_enables_web_search(self):
        state = assistant.State()
        with mock.patch("assistant.router.route", return_value="ideas"), \
             mock.patch("assistant.analyst.cached_snapshot", return_value=""), \
             mock.patch("assistant.chat_stream", side_effect=self._chunks("fikir")) as cs:
            drain(assistant.respond_stream("3 reel fikri ver", state))
        self.assertEqual(cs.call_args.kwargs["max_uses"], assistant.MAX_SEARCHES_PER_CALL)

    def test_respond_wrapper_drains_the_stream(self):
        state = assistant.State()
        with mock.patch("assistant.router.route", return_value="chat"), \
             mock.patch("assistant.analyst.cached_snapshot", return_value=""), \
             mock.patch("assistant.chat_stream", side_effect=self._chunks("salam")):
            reply = assistant.respond("salam", state)
        self.assertEqual(reply.text, "salam")


class EndToEndStreamTests(unittest.TestCase):
    """Full chain with only HTTP mocked: respond_stream → chat_stream → SSE.

    Exercises the real _stream_post (retry/ok path), payload construction,
    SSE parsing, usage reporting, and the generator wiring together.
    """

    SSE = sse(
        '{"type":"message_start","message":{"usage":{"input_tokens":50,"output_tokens":1}}}',
        '{"type":"content_block_delta","delta":{"type":"text_delta","text":"Ssenari hazırlayıram…"}}',
        '{"type":"message_delta","usage":{"output_tokens":20}}',
        '{"type":"message_stop"}',
    )

    def test_full_chain_streams_and_accounts(self):
        state = assistant.State()
        session = mock.Mock()
        session.post.return_value = FakeResp(self.SSE)
        out = io.StringIO()
        with mock.patch.object(anthropic_client, "http_session", return_value=session), \
             mock.patch("assistant.router.route", return_value="script"), \
             mock.patch("assistant.analyst.cached_snapshot", return_value=""), \
             mock.patch("assistant._save_script", return_value="outputs/script_e2e.txt"), \
             contextlib.redirect_stdout(out):
            deltas, reply = drain(assistant.respond_stream("ssenari yaz", state))

        self.assertEqual("".join(d.chunk for d in deltas if d.chunk), "Ssenari hazırlayıram…")
        self.assertEqual(reply.filepath, "outputs/script_e2e.txt")
        self.assertEqual(len(state.history), 2)
        # Real payload went out as a stream, with prompt caching marked.
        payload = session.post.call_args.kwargs["json"]
        self.assertTrue(payload["stream"])
        self.assertNotIn("tools", payload)
        # Cost line reported from the stream's usage.
        self.assertIn("tokens in=50", out.getvalue())
        self.assertIn("out=20", out.getvalue())


if __name__ == "__main__":
    unittest.main()
