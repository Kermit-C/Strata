"""Qwen4-35B-A3B's chat protocol (serve/qwen4_dialect.py): the vendored template rendered by serve's ChatTemplate against the strings the reference encoder
(tests/data/qwen4/encoding_qwen4.py, Apache-2.0) wrote into golden.json, the effort words, and the parser on the template's tool-call form.  No tokenizer file needed."""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
for p in (TERMINAL, TERMINAL / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from serve import qwen4_dialect as D
from serve.frontend import ChatTemplate, OutputParser

DATA = TERMINAL / "tests" / "data" / "qwen4"
GOLDEN = json.loads((DATA / "golden.json").read_text(encoding="utf-8"))
sys.path.insert(0, str(TERMINAL / "tools"))
import qwen4_tok_intake as T  # noqa: E402

CASES = {name: (msgs, tools, kw) for name, msgs, tools, kw in T.CASES}


class Template(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ct = ChatTemplate(DATA / "chat_template.jinja")

    def test_is_the_qwen4_template(self):
        self.assertTrue(D.is_qwen4_template(self.ct.source))
        self.assertFalse(D.is_qwen4_template((TERMINAL / "serve" / "chat_template.jinja").read_text(encoding="utf-8")))

    def test_every_golden_case_renders_the_reference_string(self):
        for name, gold in GOLDEN.items():
            msgs, tools, kw = CASES[name]
            with self.subTest(name):
                self.assertEqual(self.ct.render(copy.deepcopy(msgs), copy.deepcopy(tools), add_generation_prompt=True, **kw), gold["string"])

    def test_generation_prompt_tails(self):
        u = [{"role": "user", "content": "hi"}]
        on = self.ct.render(u, add_generation_prompt=True)
        off = self.ct.render(u, add_generation_prompt=True, enable_thinking=False)
        self.assertTrue(on.startswith("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"))
        self.assertTrue(on.endswith("<|im_start|>assistant\n<think>"))
        self.assertTrue(off.endswith("<|im_start|>assistant\n<think></think>"))
        self.assertIn("Reasoning effort is set to off.", off)

    def test_the_template_raises_on_words_it_does_not_know(self):
        u = [{"role": "user", "content": "hi"}]
        for kw in ({"reasoning_effort": "medium"}, {"reasoning_effort": "max"}, {"enable_thinking": False, "reasoning_effort": "low"}):
            with self.subTest(kw), self.assertRaises(Exception):
                self.ct.render(u, add_generation_prompt=True, **kw)

    def test_dialect_kwargs_never_raise(self):
        u = [{"role": "user", "content": "hi"}]
        for kw in ({"reasoning_effort": "medium"}, {"reasoning_effort": "max"}, {"reasoning_effort": "off"}, {"enable_thinking": False, "reasoning_effort": "low"},
                   {"enable_thinking": True, "reasoning_effort": "off"}, {"reasoning_effort": "xhigh"}):
            with self.subTest(kw):
                self.ct.render(u, add_generation_prompt=True, **D.template_kwargs(kw))


class Efforts(unittest.TestCase):
    def test_client_words(self):
        self.assertEqual(D.effort_kwargs("high"), {"reasoning_effort": "high"})      # not xhigh, unlike Flash-Next
        self.assertEqual(D.effort_kwargs("medium"), {"reasoning_effort": "high"})
        self.assertEqual(D.effort_kwargs("max"), {"reasoning_effort": "xhigh"})
        self.assertEqual(D.effort_kwargs("low"), {"reasoning_effort": "low"})
        self.assertEqual(D.effort_kwargs("none"), {"enable_thinking": False})
        self.assertEqual(D.effort_kwargs(False), {"enable_thinking": False})
        self.assertEqual(D.effort_kwargs(None), {})
        with self.assertRaises(ValueError):
            D.effort_kwargs("bogus")

    def test_thinking_enabled_matches_the_prompt(self):
        ct = ChatTemplate(DATA / "chat_template.jinja")
        u = [{"role": "user", "content": "hi"}]
        for kw in ({}, {"reasoning_effort": "low"}, {"reasoning_effort": "off"}, {"enable_thinking": False}, {"enable_thinking": True}):
            with self.subTest(kw):
                prompt = ct.render(u, add_generation_prompt=True, **kw)
                self.assertEqual(D.thinking_enabled(kw), not prompt.endswith("</think>"))


class Parser(unittest.TestCase):
    TOOLS = [t["function"] for t in T._TOOLS]

    def parse(self, text):
        p = OutputParser(thinking=True, tools=self.TOOLS)
        return p.feed(text) + p.finish()

    def test_reasoning_then_call(self):
        ev = self.parse("Need weather.</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>")
        self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "Need weather.")
        calls = [e.call for e in ev if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Paris", "days": 3})])

    def test_digits_stay_a_string_where_the_schema_says_string(self):
        ev = self.parse("x</think><tool_call>\n<function=get_weather>\n<parameter=city>\n75001\n</parameter>\n</function>\n</tool_call>")
        self.assertEqual([e.call.arguments for e in ev if e.kind == "tool_call"], [{"city": "75001"}])       # the reference encoder returns int 75001; the HF compat note says string


class PinnedEffort(unittest.TestCase):
    def test_default_off_leaves_template_and_golden_unchanged(self):
        from unittest import mock
        source = (DATA / "chat_template.jinja").read_text(encoding="utf-8")
        os_env = dict(__import__("os").environ)
        os_env.pop("STRATA_QWEN4_PIN_EFFORT", None)
        os_env.pop("STRATA_QWEN4_PIN_BUDGETS", None)
        with mock.patch.dict("os.environ", os_env, clear=True):
            self.assertIsNone(D.pinned_effort_level())
            self.assertFalse(D.pin_effort_enabled())
            self.assertIsNone(D.pinned_template(source))
        for val in ("", "0", "false", "no", "off", " OFF "):
            with self.subTest(val), mock.patch.dict("os.environ", {"STRATA_QWEN4_PIN_EFFORT": val}):
                self.assertIsNone(D.pinned_effort_level())
                self.assertFalse(D.pin_effort_enabled())
                self.assertIsNone(D.pinned_template(source))

    def test_pin_effort_header_level_configurable_and_validated(self):
        from unittest import mock
        msgs = [{"role": "system", "content": "Desktop policy."}, {"role": "user", "content": "Click OK."}]
        cases = [
            ("1", "high"),
            ("true", "high"),
            ("high", "high"),
            ("medium", "high"),
            ("low", "low"),
            ("xhigh", "xhigh"),
            ("max", "xhigh"),
            ("maximum", "xhigh"),
        ]
        for env_val, expected_level in cases:
            with self.subTest(env_val=env_val, expected=expected_level):
                with mock.patch.dict("os.environ", {"STRATA_QWEN4_PIN_EFFORT": env_val}):
                    self.assertEqual(D.pinned_effort_level(), expected_level)
                    self.assertTrue(D.pin_effort_enabled())
                    ct = ChatTemplate(DATA / "chat_template.jinja")
                    expected_prefix = (
                        f"<|im_start|>system\nReasoning effort is set to {expected_level}.<|im_end|>\n"
                        "<|im_start|>system\nDesktop policy.<|im_end|>\n"
                        "<|im_start|>user\nClick OK.<|im_end|>\n"
                        "<|im_start|>assistant\n"
                    )
                    for word in ("none", "off", "low", "medium", "high", "xhigh", "max", "maximum"):
                        prompt = ct.render(copy.deepcopy(msgs), add_generation_prompt=True, **D.effort_kwargs(word))
                        self.assertTrue(prompt.startswith(expected_prefix), f"{env_val}/{word} changed prefix: {prompt!r}")
                        if word in ("none", "off"):
                            self.assertTrue(prompt.endswith("<think></think>"))
                        else:
                            self.assertTrue(prompt.endswith("<think>"))

        with mock.patch.dict("os.environ", {"STRATA_QWEN4_PIN_EFFORT": "bogus"}):
            with self.assertRaises(ValueError):
                D.pinned_effort_level()
            with self.assertRaises(ValueError):
                D.pin_effort_enabled()

    def test_pinned_budget_defaults_env_overrides_and_validation(self):
        from unittest import mock
        from serve.server import Service
        os_env = dict(__import__("os").environ)
        os_env.pop("STRATA_QWEN4_PIN_EFFORT", None)
        os_env.pop("STRATA_QWEN4_PIN_BUDGETS", None)

        with mock.patch.dict("os.environ", os_env, clear=True):
            self.assertEqual(D.pinned_budget(None), 0)
            self.assertEqual(D.pinned_budget(False), 0)
            for word in ("none", "off", "minimal", "disabled", "false"):
                self.assertEqual(D.pinned_budget(word), 0)
            self.assertEqual(D.pinned_budget("low"), 256)
            self.assertEqual(D.pinned_budget("medium"), 768)
            self.assertEqual(D.pinned_budget("high"), 1536)
            self.assertEqual(D.pinned_budget("xhigh"), 4096)
            self.assertEqual(D.pinned_budget("max"), 4096)
            self.assertEqual(D.pinned_budget("maximum"), 4096)

        svc = Service.__new__(Service)
        svc.family = "qwen4"
        svc.inkling = False
        svc.reasoning_budget_tokens = 0
        svc.reasoning_budget_configured = False
        svc.shared = {"reasoning_effort": "high"}
        svc.config_effort = "high"

        with mock.patch.dict("os.environ", {**os_env, "STRATA_QWEN4_PIN_EFFORT": "1"}, clear=True):
            # Unspecified effort filled by with_shared remains uncapped (None), matching stock Qwen4 default.
            shared_req = svc.with_shared({"messages": [{"role": "user", "content": "hi"}]}, "openai")
            self.assertTrue(shared_req.get("strata_shared_effort"))
            self.assertIsNone(svc.reasoning_budget(shared_req))

            # Explicit client efforts resolve to their tier budgets, while explicit reasoning_budget_tokens still wins.
            self.assertEqual(svc.reasoning_budget({"strata_effort": "low"}), 256)
            self.assertEqual(svc.reasoning_budget({"strata_effort": "medium"}), 768)
            self.assertEqual(svc.reasoning_budget({"strata_effort": "high"}), 1536)
            self.assertEqual(svc.reasoning_budget({"strata_effort": "max"}), 4096)
            self.assertEqual(svc.reasoning_budget({"strata_effort": "maximum"}), 4096)
            self.assertIsNone(svc.reasoning_budget({"strata_effort": "off"}))
            self.assertEqual(svc.reasoning_budget({"strata_effort": "low", "reasoning_budget_tokens": 512}), 512)
            self.assertIsNone(svc.reasoning_budget({"strata_effort": "high", "reasoning_budget_tokens": 0}))

        # Partial key=value override via STRATA_QWEN4_PIN_BUDGETS (aliases max/maximum update xhigh too).
        with mock.patch.dict(
            "os.environ",
            {**os_env, "STRATA_QWEN4_PIN_EFFORT": "low", "STRATA_QWEN4_PIN_BUDGETS": "low=512, high=0, max=8192"},
            clear=True,
        ):
            self.assertEqual(svc.reasoning_budget({"strata_effort": "low"}), 512)
            self.assertEqual(svc.reasoning_budget({"strata_effort": "medium"}), 768)
            self.assertIsNone(svc.reasoning_budget({"strata_effort": "high"}))
            self.assertEqual(svc.reasoning_budget({"strata_effort": "xhigh"}), 8192)
            self.assertEqual(svc.reasoning_budget({"strata_effort": "max"}), 8192)
            self.assertEqual(svc.reasoning_budget({"strata_effort": "maximum"}), 8192)
            self.assertIsNone(svc.reasoning_budget({"strata_effort": "off"}))
            # Per-request explicit reasoning_budget_tokens still wins over env budgets.
            self.assertEqual(svc.reasoning_budget({"strata_effort": "low", "reasoning_budget_tokens": 128}), 128)

        # Single integer shorthand: 0 disables automatic caps; positive N caps all active tiers (not off/none).
        with mock.patch.dict(
            "os.environ",
            {**os_env, "STRATA_QWEN4_PIN_EFFORT": "xhigh", "STRATA_QWEN4_PIN_BUDGETS": "0"},
            clear=True,
        ):
            for word in ("low", "medium", "high", "xhigh", "max", "off"):
                self.assertIsNone(svc.reasoning_budget({"strata_effort": word}))

        with mock.patch.dict(
            "os.environ",
            {**os_env, "STRATA_QWEN4_PIN_EFFORT": "high", "STRATA_QWEN4_PIN_BUDGETS": "1024"},
            clear=True,
        ):
            for word in ("low", "medium", "high", "xhigh", "max"):
                self.assertEqual(svc.reasoning_budget({"strata_effort": word}), 1024)
            self.assertIsNone(svc.reasoning_budget({"strata_effort": "off"}))
            self.assertIsNone(svc.reasoning_budget({"strata_effort": "none"}))

        # JSON object override.
        with mock.patch.dict(
            "os.environ",
            {**os_env, "STRATA_QWEN4_PIN_EFFORT": "1", "STRATA_QWEN4_PIN_BUDGETS": '{"low": 300, "xhigh": 6000}'},
            clear=True,
        ):
            self.assertEqual(svc.reasoning_budget({"strata_effort": "low"}), 300)
            self.assertEqual(svc.reasoning_budget({"strata_effort": "medium"}), 768)
            self.assertEqual(svc.reasoning_budget({"strata_effort": "high"}), 1536)
            self.assertEqual(svc.reasoning_budget({"strata_effort": "xhigh"}), 6000)

        # Invalid STRATA_QWEN4_PIN_BUDGETS values fail loudly.
        for bad in ("-1", "low=-5", "bogus=100", "low=abc", "low", "{bad", '{"low": true}', '["low"]'):
            with self.subTest(bad=bad), mock.patch.dict("os.environ", {**os_env, "STRATA_QWEN4_PIN_BUDGETS": bad}, clear=True):
                with self.assertRaises(ValueError):
                    D.pinned_budgets()


if __name__ == "__main__":
    unittest.main()
