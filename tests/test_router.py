"""Tests for the Haiku router (parsing/fallback) and per-model cost math.

No real API calls: the Anthropic client is mocked everywhere, and a fake key
is installed before import so the process never holds a real one.

Run:  python -m unittest discover -s tests -t .
"""

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Must happen before anthropic_client import (it fails fast without a key).
os.environ["ANTHROPIC_API_KEY"] = "test-key-not-real"

import anthropic_client  # noqa: E402
import router  # noqa: E402


class ParseLabelTests(unittest.TestCase):
    """router.parse_label — strict parsing, chat on anything unknown."""

    def test_clean_labels(self):
        for label in router.LABELS:
            self.assertEqual(router.parse_label(label), label)

    def test_case_and_whitespace(self):
        self.assertEqual(router.parse_label("  SCRIPT \n"), "script")
        self.assertEqual(router.parse_label("Ideas"), "ideas")

    def test_wrapped_output(self):
        self.assertEqual(router.parse_label("**script**"), "script")
        self.assertEqual(router.parse_label("label: analyze."), "analyze")
        self.assertEqual(router.parse_label("The route is: ideas!"), "ideas")

    def test_unknown_falls_back(self):
        self.assertEqual(router.parse_label("göndər"), "chat")
        self.assertEqual(router.parse_label("banana"), "chat")

    def test_empty_and_none_fall_back(self):
        self.assertEqual(router.parse_label(""), "chat")
        self.assertEqual(router.parse_label("   "), "chat")
        self.assertEqual(router.parse_label(None), "chat")

    def test_two_labels_is_ambiguous(self):
        self.assertEqual(router.parse_label("script or chat"), "chat")

    def test_substring_is_not_a_label(self):
        self.assertEqual(router.parse_label("scripting"), "chat")
        self.assertEqual(router.parse_label("chatty"), "chat")


class RouteTests(unittest.TestCase):
    """router.route — overrides, Haiku call, and never-crash fallbacks."""

    def test_overrides_short_circuit(self):
        cases = [
            ("mənə ssenari yaz", "script"),
            ("Блогum üçün сценарий yaz", "script"),
            ("hesabımı təhlil et", "analyze"),
            ("проанализируй мой аккаунт", "analyze"),
            ("bu həftə 3 reel fikir ver", "ideas"),
            ("beyin fırtınası edək", "chat"),  # not an override phrase
        ]
        with mock.patch("router.chat") as m:
            for text, expected in cases:
                self.assertEqual(router.route(text), expected, text)
            # Override phrases must not cost a Haiku call — except the non-override.
            self.assertEqual(m.call_count, 1)

    def test_empty_message_skips_model(self):
        with mock.patch("router.chat") as m:
            self.assertEqual(router.route("   "), "chat")
            self.assertEqual(router.route(None), "chat")
            m.assert_not_called()

    def test_haiku_call_params(self):
        with mock.patch("router.chat", return_value="ideas") as m:
            self.assertEqual(
                router.route("nə barədə video çəkim?"), "ideas"
            )
        kwargs = m.call_args.kwargs
        self.assertEqual(kwargs["model"], anthropic_client.ROUTER_MODEL)
        self.assertEqual(kwargs["effort"], "low")
        self.assertLessEqual(kwargs["max_tokens"], 16)

    def test_context_history_included(self):
        history = [
            {"role": "user", "content": "mənə ssenari yaz"},
            {"role": "assistant", "content": "Hansı mövzu üzərində işləyək?"},
        ]
        with mock.patch("router.chat", return_value="script") as m:
            self.assertEqual(router.route("daha qısa olsun", history), "script")
        prompt = m.call_args.args[1]
        self.assertIn("Hansı mövzu", prompt)
        self.assertIn("daha qısa olsun", prompt)

    def test_api_failure_falls_back(self):
        with mock.patch("router.chat", side_effect=RuntimeError("api down")):
            self.assertEqual(router.route("salam, necəsən?"), "chat")

    def test_garbage_reply_falls_back(self):
        with mock.patch("router.chat", return_value="???"):
            self.assertEqual(router.route("salam, necəsən?"), "chat")


class CostTests(unittest.TestCase):
    """Per-model cost calculation (fed with the API's response shape)."""

    USAGE = {
        "input_tokens": 1000,
        "output_tokens": 500,
        "cache_read_input_tokens": 100,
        "cache_creation_input_tokens": 50,
    }

    @staticmethod
    def _data(**extra):
        return {"usage": dict(CostTests.USAGE, **extra)}

    def test_sonnet_unchanged(self):
        # 1000*2.0 + 500*10.0 + 100*0.20 + 50*2.50 = 7145 / 1e6
        cost = anthropic_client._calc_cost(self._data(), "claude-sonnet-5-5")
        self.assertAlmostEqual(cost, 7145 / 1_000_000, places=9)

    def test_haiku_pricing(self):
        # 1000*0.10 + 500*0.50 + 100*0.01 + 50*0.125 = 357.25 / 1e6
        cost = anthropic_client._calc_cost(self._data(), "claude-haiku-5-5")
        self.assertAlmostEqual(cost, 357.25 / 1_000_000, places=9)

    def test_default_is_sonnet(self):
        self.assertEqual(
            anthropic_client._calc_cost(self._data()),
            anthropic_client._calc_cost(self._data(), "claude-sonnet-5-5"),
        )

    def test_searches_added_per_model(self):
        base = anthropic_client._calc_cost(self._data(), "claude-haiku-5-5")
        with_searches = anthropic_client._calc_cost(
            self._data(server_tool_use={"web_search_requests": 3}), "claude-haiku-5-5"
        )
        self.assertAlmostEqual(with_searches - base, 3 * 0.01, places=9)

    def test_unknown_model_never_crashes(self):
        cost = anthropic_client._calc_cost(self._data(), "claude-made-up-9")
        self.assertGreater(cost, 0)

    def test_router_line_is_tagged(self):
        import contextlib
        import io

        data = {"usage": dict(self.USAGE), "content": [{"type": "text", "text": "x"}]}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            anthropic_client._report(data, 0.01, "claude-haiku-5-5", tag="router")
        self.assertIn("[router tokens in=1000", out.getvalue())


if __name__ == "__main__":
    unittest.main()
