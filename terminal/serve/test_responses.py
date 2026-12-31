"""serve/test_responses.py - #451: the Responses API (POST /v1/responses) against the mock engine (no GPU, no pack).

    python -m unittest serve.test_responses -v
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import http.client
import io
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import responses  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.responses import (ENCRYPTED_PREFIX, ResponsesError, collect, input_messages, prompt_made,  # noqa: E402
                             prompt_tools, request_tools, client_found_tools, template_kwargs, text_format,
                             thread_title_events)
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ChatTemplate(ROOT / "serve/chat_template.jinja")

CALL = ("Let me look.\n</think>\n\nChecking.\n\n<tool_call>\n<function=exec_command>\n<parameter=cmd>\ncat a.txt\n"
        "</parameter>\n</function>\n</tool_call>")
ANSWER = "Read it.\n</think>\n\nThe file says before."
TOOLS = [{"type": "function", "name": "exec_command", "description": "Runs a command.", "strict": False,
          "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}]
# #1917: Codex's client-side tool discovery as it declares it (no name), and an answer to one of its searches
SEARCH_TOOL = {"type": "tool_search", "execution": "client", "description": "Searches deferred tools.",
               "parameters": {"type": "object",
                              "properties": {"query": {"type": "string"}, "limit": {"type": "number"}},
                              "required": ["query"], "additionalProperties": False}}
FOUND = {"type": "tool_search_output", "call_id": "s1", "execution": "client", "status": "completed",
         "tools": [{"type": "namespace", "name": "mcp__fs", "description": "Files.", "tools": [
             {"type": "function", "name": "read", "defer_loading": True,
              "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]}]}


# ------------------------------------------------------------------------------------------------ parsing
class Parsing(unittest.TestCase):
    def test_a_string_input_is_one_user_message(self):
        self.assertEqual(input_messages({"input": "hi", "instructions": "Be brief."}),
                         [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}])

    def test_leading_developer_messages_join_the_system_message_later_ones_become_user(self):
        msgs = input_messages({"instructions": "I", "input": [
            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "D1"},
                                                                 {"type": "input_text", "text": "D2"}]},
            {"role": "user", "content": "u"},
            {"type": "message", "role": "developer", "content": "late"}]})
        self.assertEqual(msgs, [{"role": "system", "content": "I\n\nD1D2"}, {"role": "user", "content": "u"},
                                {"role": "user", "content": "late"}])

    def test_codex_history_becomes_one_assistant_turn_per_answer(self):
        items = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "edit it"}]},
                 {"type": "reasoning", "id": "rs_1", "summary": [],
                  "content": [{"type": "reasoning_text", "text": "look first"}]},
                 {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Looking."}]},
                 {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "exec_command",
                  "arguments": "{\"cmd\":\"cat a\"}"},
                 {"type": "function_call", "id": "fc_2", "call_id": "c2", "name": "spawn_agent",
                  "namespace": "multi_agent_v1", "arguments": "{}"},
                 # results in the order they finished, not the order of the calls
                 {"type": "function_call_output", "call_id": "c2", "output": "agent"},
                 {"type": "function_call_output", "call_id": "c1",
                  "output": [{"type": "input_text", "text": "before"}]},
                 {"type": "reasoning", "id": "rs_2", "summary": [{"type": "summary_text", "text": "s"}],
                  "content": [{"type": "reasoning_text", "text": "now write"}]},
                 {"type": "function_call", "call_id": "c3", "name": "exec_command", "arguments": "{\"cmd\":\"w\"}"},
                 {"type": "function_call_output", "call_id": "c3", "output": "ok"}]
        self.assertEqual(input_messages({"input": items}), [
            {"role": "user", "content": "edit it"},
            {"role": "assistant", "content": "Looking.", "reasoning_content": "look first", "tool_calls": [
                {"function": {"name": "exec_command", "arguments": {"cmd": "cat a"}}},
                {"function": {"name": "multi_agent_v1.spawn_agent", "arguments": {}}}]},
            {"role": "tool", "content": "before"}, {"role": "tool", "content": "agent"},
            {"role": "assistant", "content": "", "reasoning_content": "now write", "tool_calls": [
                {"function": {"name": "exec_command", "arguments": {"cmd": "w"}}}]},
            {"role": "tool", "content": "ok"}])

    def test_reasoning_comes_back_from_our_encrypted_content_and_foreign_tokens_are_ignored(self):
        enc = ENCRYPTED_PREFIX + base64.b64encode(json.dumps({"text": "hidden"}).encode()).decode()
        for item, want in (({"encrypted_content": enc, "summary": []}, "hidden"),
                           ({"encrypted_content": "gAAAAAB-someone-elses", "summary": []}, None)):
            msgs = input_messages({"input": [{"role": "user", "content": "q"}, {"type": "reasoning", **item},
                                             {"role": "assistant", "content": "a"}]})
            self.assertEqual(msgs[1].get("reasoning_content"), want)
        with self.assertRaises(ResponsesError) as e:
            input_messages({"input": [{"type": "reasoning", "encrypted_content": ENCRYPTED_PREFIX + "!!"}]})
        self.assertEqual(e.exception.param, "input[0].encrypted_content")

    def test_bad_arguments_from_a_cut_off_call_do_not_refuse_the_conversation(self):
        msgs = input_messages({"input": [{"role": "user", "content": "q"},
                                         {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{\"a"},
                                         {"type": "function_call_output", "call_id": "c", "output": "x"}]})
        # a call cut inside its first key holds no member: it is shown with no parameters (a parameter called "arguments" would
        # teach the model to write one; soak 11-17); text that is not an object cut short keeps the #510 form
        self.assertEqual(msgs[1]["tool_calls"][0]["function"]["arguments"], {})
        msgs = input_messages({"input": [{"role": "user", "content": "q"},
                                         {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{cut"},
                                         {"type": "function_call_output", "call_id": "c", "output": "x"}]})
        self.assertEqual(msgs[1]["tool_calls"][0]["function"]["arguments"], {"arguments": "{cut"})

    def test_unsupported_items_are_named(self):
        for items, param in (([{"type": "item_reference", "id": "msg_1"}], "input[0]"),
                             ([{"type": "web_search_call"}], "input[0].type"),
                             ([{"role": "user", "content": [{"type": "input_file", "file_id": "f"}]}],
                              "input[0].content[0].type"),
                             ([{"role": "robot", "content": "x"}], "input[0].role")):
            with self.assertRaises(ResponsesError) as e:
                input_messages({"input": items})
            self.assertEqual(e.exception.param, param)
        with self.assertRaises(ResponsesError):
            input_messages({})

    def test_tools_namespaces_custom_and_hosted(self):
        tools, names, skipped = request_tools({"tools": [
            *TOOLS, {"type": "namespace", "name": "mcp_fs", "description": "Files.",
                     "tools": [{"type": "function", "name": "read", "parameters": {"type": "object"}}]},
            {"type": "custom", "name": "apply_patch", "description": "Patch.",
             "format": {"type": "grammar", "syntax": "lark", "definition": "start: \"x\""}},
            {"type": "web_search"}]})
        self.assertEqual([t["name"] for t in tools], ["exec_command", "mcp_fs.read", "apply_patch"])
        self.assertEqual(tools[1]["description"], "Files.")
        self.assertIn("start: \"x\"", tools[2]["description"])
        self.assertEqual(names["mcp_fs.read"], ("mcp_fs", "read", "function"))
        self.assertEqual(names["apply_patch"], (None, "apply_patch", "custom"))
        self.assertEqual(skipped, ["web_search"])
        self.assertIsNone(request_tools({"tools": TOOLS, "tool_choice": "none"})[0])

    def test_additional_tools_input_items_are_accepted(self):
        """#782: Codex sends an `additional_tools` input item; it used to be refused with a 400."""
        extra = {"type": "additional_tools", "tools": [{"type": "function", "name": "later_tool",
                                                         "parameters": {"type": "object"}}]}
        req = {"input": [{"type": "message", "role": "user", "content": "hi"}, extra,
                         {"type": "additional_tools"}], "tools": TOOLS}
        self.assertEqual([m["role"] for m in input_messages(req)], ["user"])
        tools, names, _ = request_tools(req)
        self.assertEqual([t["name"] for t in tools], ["exec_command", "later_tool"])
        self.assertIn("later_tool", names)

    def test_a_client_tool_search_is_a_function_and_a_hosted_one_is_left_out(self):
        """#1917: the client runs its own search, so the model gets an ordinary function to call (declared once)."""
        tools, names, skipped = request_tools({"tools": [*TOOLS, SEARCH_TOOL, dict(SEARCH_TOOL)]})
        self.assertEqual([t["name"] for t in tools], ["exec_command", "tool_search"])
        self.assertEqual(tools[1]["parameters"], SEARCH_TOOL["parameters"])
        self.assertEqual((names["tool_search"], skipped), ((None, "tool_search", "tool_search"), []))
        for hosted in ({"type": "tool_search"}, {"type": "tool_search", "execution": "server"}):
            tools, _, skipped = request_tools({"tools": [*TOOLS, hosted]})
            self.assertEqual(([t["name"] for t in tools], skipped), (["exec_command"], ["tool_search"]))

    def test_a_tool_search_declares_its_finds_where_it_answered(self):
        call = {"type": "tool_search_call", "call_id": "s1", "execution": "client", "status": "completed",
                "arguments": {"query": "read a file"}}
        req = {"tools": [*TOOLS, SEARCH_TOOL], "input": [{"role": "user", "content": "read a.txt"}, call, FOUND]}
        _, turn, result = input_messages(req)
        self.assertEqual(turn["tool_calls"], [{"function": {"name": "tool_search",
                                                            "arguments": {"query": "read a file"}}}])
        self.assertEqual(result["role"], "tool")
        self.assertEqual(result["content"], 'These functions can be called from now on:\n\nmcp__fs: Files.\n<tools>\n'
                         '{"name": "mcp__fs.read", "description": "", "parameters": {"type": "object", '
                         '"properties": {"path": {"type": "string"}}}}\n</tools>')
        # the tool list is the request's own; the parser and the response get the finds
        self.assertEqual([t["name"] for t in request_tools(req)[0]], ["exec_command", "tool_search"])
        found, names = client_found_tools({"input": [*req["input"], {**FOUND, "call_id": "s2"}]})
        self.assertEqual(([t["name"] for t in found], names), (["mcp__fs.read"], {"mcp__fs.read": ("mcp__fs", "read",
                                                                                                  "function")}))
        empty = input_messages({"input": [{**FOUND, "tools": []}]})
        self.assertEqual(empty[0]["content"], "No tools matched this search.")

    def test_a_namespace_is_described_once_and_a_tool_found_again_is_only_named(self):
        """Two searches of one turn find the same namespace: its description is said once, before its tools, and the
        search the model reads second only names the tools the first one declared (results arrive in any order)."""
        both = {**FOUND, "tools": [{**FOUND["tools"][0], "tools": [
            *FOUND["tools"][0]["tools"], {"type": "function", "name": "write", "parameters": {"type": "object"}}]}]}
        again = {**FOUND, "call_id": "s2"}
        calls = [{"type": "tool_search_call", "call_id": c, "execution": "client", "arguments": {"query": "files"}}
                 for c in ("s1", "s2")]
        first, second = input_messages({"input": [{"role": "user", "content": "go"}, *calls, again, both]})[-2:]
        self.assertEqual(first["content"].count("Files."), 1)
        self.assertIn('{"name": "mcp__fs.write", "description": ""', first["content"])
        self.assertEqual(second["content"], "Already available: mcp__fs.read")
        # a later search with a new tool of a namespace already described: the tool, not the description again
        more = {**FOUND, "call_id": "s3", "tools": [{**FOUND["tools"][0], "tools": [
            {"type": "function", "name": "list", "parameters": {"type": "object"}}]}]}
        third = input_messages({"input": [{"role": "user", "content": "go"}, *calls, again, both,
                                          {**calls[0], "call_id": "s3"}, more]})[-1]
        self.assertNotIn("Files.", third["content"])
        self.assertIn('"name": "mcp__fs.list"', third["content"])

    def test_found_tools_keep_the_prompt_start(self):
        """Declared after the search, the finds leave the prompt before it (the tool list included) as it was, so the
        conversation cache holds; in the tool list, every search would change the prompt's start."""
        before = {"tools": [*TOOLS, SEARCH_TOOL], "input": [{"role": "user", "content": "read a.txt"}]}
        after = {**before, "input": [*before["input"], {"type": "tool_search_call", "call_id": "s1",
                                                        "execution": "client", "arguments": {"query": "read"}}, FOUND]}

        def render(req, **kwargs):
            return TEMPLATE.render(input_messages(req), tools=request_tools(req)[0], **kwargs)

        self.assertTrue(render(after).startswith(render(before, add_generation_prompt=False)))
        self.assertNotIn("mcp__fs.read", render(after).split("<|im_end|>")[0])

    def test_effort_and_text_format(self):
        self.assertEqual(template_kwargs({"reasoning": {"effort": "minimal"}}, {}), {"enable_thinking": False})
        self.assertEqual(template_kwargs({"reasoning": {"effort": "high"}}, {}), {"reasoning_effort": "xhigh"})
        self.assertEqual(template_kwargs({"reasoning": {"summary": "auto"}}, {}), {})      # Codex: the default
        self.assertEqual(template_kwargs({}, {"reasoning_effort": "low"}), {"reasoning_effort": "low"})
        with self.assertRaises(ResponsesError):
            template_kwargs({"reasoning": {"effort": "huge"}}, {})
        self.assertEqual(text_format({"text": {"format": {"type": "json_schema", "name": "n", "schema": {}}}}),
                         {"type": "json_schema", "json_schema": {"name": "n", "schema": {}}})
        self.assertIsNone(text_format({"text": {"format": {"type": "text"}}}))


# ------------------------------------------------------------------------------------------------ Codex compaction
HISTORY = [{"role": "user", "content": "hi"},
           {"type": "function_call", "name": "exec_command", "arguments": "{}", "call_id": "c1"},
           {"type": "function_call_output", "call_id": "c1", "output": "ok"}]
COMPACT_PROMPT = "You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary."   # Codex's default
OTHER_TOOLS = [{"type": "function", "name": "read_file", "description": "Reads a file.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]
A, B = ("019a-a", "019a-a"), ("019a-b", "019a-b")    # (session_id, thread_id) of two root conversations


def codex_meta(kind, conversation=A):
    """client_metadata as Codex 0.160 sends it: the turn metadata is a JSON string."""
    session, thread = conversation
    return {"session_id": session, "thread_id": thread, "x-codex-turn-metadata": json.dumps(
        {"session_id": session, "thread_id": thread, "request_kind": kind})}


def codex_request(kind, conversation=A, tools=None, last=COMPACT_PROMPT, meta=None):
    """A Codex request; a compaction one is the conversation again with `tools: []` (codex-rs compact.rs).  Every
    conversation sends the same prompt_cache_key here: it is not what tells them apart."""
    req = {"instructions": "Be brief", "tools": tools or [], "tool_choice": "auto", "prompt_cache_key": "same",
           "parallel_tool_calls": bool(tools), "input": HISTORY + ([{"role": "user", "content": last}]
                                                                    if kind == "compaction" else [])}
    req["client_metadata"] = codex_meta(kind, conversation) if meta is None else meta
    return req


def tools_of(req):
    """(the request's tools, the prompt's tools), as _responses_prepare gets them (the prompt then goes out)."""
    tools = request_tools(req)[0]
    shown = prompt_tools(req, tools)
    prompt_made(req, shown)
    return tools, shown


class CodexCompaction(unittest.TestCase):
    def setUp(self):
        responses._kept_prompt_tools = (None, None)

    def test_a_compaction_prompt_starts_as_its_conversations_last_prompt(self):
        turn = codex_request("turn", tools=TOOLS)
        before = TEMPLATE.render(input_messages(turn), tools=tools_of(turn)[1], add_generation_prompt=False)
        req = codex_request("compaction")
        own, shown = tools_of(req)
        self.assertIsNone(own)                           # the request's tools: still none
        self.assertEqual(shown, request_tools(turn)[0])
        self.assertTrue(TEMPLATE.render(input_messages(req), tools=shown).startswith(before))
        self.assertFalse(TEMPLATE.render(input_messages(req), tools=own).startswith(before))   # what it was
        shown.clear()                                    # the kept list is nobody's to change
        self.assertEqual(tools_of(req)[1], request_tools(turn)[0])
        self.assertEqual(tools_of(req)[1], request_tools(turn)[0])   # a compaction leaves the entry as it was

    def test_another_conversation_never_gets_these_tools(self):
        tools_of(codex_request("turn", A, TOOLS))
        b = tools_of(codex_request("turn", B, OTHER_TOOLS))[1]
        self.assertIsNone(tools_of(codex_request("compaction", A))[1])    # one entry, B's: A reads again
        self.assertEqual(tools_of(codex_request("compaction", B))[1], b)
        for other in (("019a-b", "019a-sub"),            # a sub-agent: the root's session, its own thread
                      ("019a-fork", "019a-fork")):        # a fork, or an ephemeral fork (same prompt_cache_key)
            self.assertIsNone(tools_of(codex_request("compaction", other))[1])
        self.assertEqual(tools_of(codex_request("compaction", B))[1], b)  # and they changed nothing
        tools_of(codex_request("turn", A, TOOLS))
        self.assertIsNone(tools_of(codex_request("compaction", B))[1])    # A's turn came last: B reads again
        self.assertEqual(tools_of(codex_request("compaction", A))[1], request_tools({"tools": TOOLS})[0])

    def test_requests_that_are_not_a_codex_compaction_are_rendered_as_sent(self):
        tools_of(codex_request("turn", tools=TOOLS))
        self.assertEqual(tools_of({"input": "another chat"}), (None, None))
        self.assertEqual(tools_of({"input": COMPACT_PROMPT, "prompt_cache_key": "same"}), (None, None))
        self.assertEqual(tools_of(codex_request("compaction", meta={})), (None, None))
        self.assertEqual(tools_of(codex_request("compaction"))[1], request_tools({"tools": TOOLS})[0])
        self.assertEqual(tools_of(codex_request("turn")), (None, None))   # a turn of A without tools ...
        self.assertIsNone(tools_of(codex_request("compaction"))[1])        # ... is what its compaction follows

    def test_the_compact_prompt_in_a_message_is_not_a_compaction(self):
        tools_of(codex_request("turn", tools=TOOLS))
        quoted = {"input": HISTORY + [{"role": "user", "content": COMPACT_PROMPT}], "tools": []}
        self.assertEqual(tools_of(quoted), (None, None))  # the compact prompt's words, without Codex saying so
        turn = codex_request("turn", last=COMPACT_PROMPT)
        turn["input"] = HISTORY + [{"role": "user", "content": "Explain this: " + COMPACT_PROMPT}]
        self.assertEqual(tools_of(turn), (None, None))   # Codex says it is a turn: as sent

    def test_a_thread_title_turn_does_not_replace_the_kept_tools(self):
        tools_of(codex_request("turn", tools=TOOLS))
        kept = responses._kept_prompt_tools
        title = codex_request("turn", ("019a-title", "019a-title"))
        meta = json.loads(title["client_metadata"]["x-codex-turn-metadata"])
        meta["thread_source"] = "thread_title"
        title["client_metadata"]["x-codex-turn-metadata"] = json.dumps(meta)
        prompt_made(title, None)
        self.assertEqual(responses._kept_prompt_tools, kept)
        self.assertEqual(tools_of(codex_request("compaction"))[1], request_tools({"tools": TOOLS})[0])

    def test_a_custom_compact_prompt_is_a_compaction_when_codex_says_so(self):
        first = tools_of(codex_request("turn", tools=TOOLS))[1]
        self.assertEqual(tools_of(codex_request("compaction", last="Summarize it my way."))[1], first)

    def test_a_compaction_that_sends_tools_keeps_them(self):
        tools_of(codex_request("turn", tools=TOOLS))
        own, shown = tools_of(codex_request("compaction", tools=OTHER_TOOLS))
        self.assertEqual(shown, own)

    def test_without_its_conversation_nothing_is_kept_or_used(self):
        for meta in ({}, {"session_id": "019a-a", "thread_id": "019a-a"},     # only the flat keys
                     {"x-codex-turn-metadata": json.dumps({"request_kind": "turn"})},
                     {"x-codex-turn-metadata": json.dumps({"request_kind": "turn", "session_id": "019a-a"})},
                     {"x-codex-turn-metadata": json.dumps({"request_kind": "turn", "thread_id": "019a-a"})}):
            tools_of(codex_request("turn", tools=TOOLS, meta=meta))
            self.assertEqual(responses._kept_prompt_tools, (None, None))
        tools_of(codex_request("turn", tools=TOOLS))
        kept = responses._kept_prompt_tools
        compaction = {"x-codex-turn-metadata": json.dumps({"request_kind": "compaction"})}
        self.assertEqual(tools_of(codex_request("compaction", meta=compaction)), (None, None))
        self.assertEqual(responses._kept_prompt_tools, kept)

    def test_malformed_metadata_is_no_error_and_no_reuse(self):
        first = tools_of(codex_request("turn", tools=TOOLS))[1]
        for meta in ("x", ["x"], {"x-codex-turn-metadata": None}, {"x-codex-turn-metadata": "{not json"},
                     {"x-codex-turn-metadata": "[]"}, {"x-codex-turn-metadata": "\"compaction\""},
                     {"x-codex-turn-metadata": {"request_kind": "compaction", "session_id": "019a-a",
                                                "thread_id": "019a-a"}},          # an object: not what Codex sends
                     {"x-codex-turn-metadata": json.dumps({"request_kind": "compaction", "session_id": 1,
                                                           "thread_id": 1})},
                     {"x-codex-turn-metadata": json.dumps({"request_kind": "compaction", "session_id": "",
                                                           "thread_id": ""})}):
            self.assertEqual(tools_of(codex_request("compaction", meta=meta)), (None, None), meta)
        self.assertEqual(tools_of(codex_request("compaction"))[1], first)   # A's entry was not touched
        odd = {"x-codex-turn-metadata": json.dumps({"request_kind": ["compaction"], "session_id": "019a-a",
                                                    "thread_id": "019a-a"})}
        self.assertEqual(tools_of(codex_request("compaction", meta=odd)), (None, None))   # not a compaction: as sent


class NoLeakedSampler(unittest.TestCase):
    """Test isolation: a stopped server stops its hardware sampler.  Every Service these tests started used to leave one
    running (21 after this file), polling NVML and psutil every second, which skewed serve/test_parallel's timings."""

    def test_server_close_ends_the_sampler(self):
        import time
        tok = ByteTokenizer()
        httpd = serve(Service(MockEngine(tok, ANSWER, max_context=16384), tok, TEMPLATE), port=0)
        sampler = getattr(getattr(httpd, "svc", None), "telemetry", None)
        self.assertIsNotNone(sampler, "the server did not initialize telemetry")
        thread = getattr(sampler, "_thread", None)
        self.assertIsNotNone(thread, "the server did not start its hardware sampler thread")
        self.assertTrue(thread.is_alive(), "the hardware sampler thread died immediately")
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5.0)
        self.assertFalse(thread.is_alive(), "a stopped server left its hardware sampler running")


# ------------------------------------------------------------------------------------------------ over HTTP
class Server(unittest.TestCase):
    script = ANSWER

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, self.script, max_context=16384)
        self.svc = Service(self.engine, self.tok, TEMPLATE)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, body, path="/v1/responses", headers=None, log=None):
        """(status, parsed body: a dict, or the list of SSE events of a stream).  `log` gets what the server prints."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            with contextlib.redirect_stdout(log or io.StringIO()):
                c.request("POST", path, body=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json", **(headers or {})})
                r = self.response = c.getresponse()
                raw = r.read().decode()
            if r.getheader("Content-Type") == "text/event-stream":
                events = []
                for block in raw.split("\n\n"):
                    lines = block.strip().splitlines()
                    if not lines or lines[0].startswith(":"):
                        continue
                    name = lines[0][len("event: "):]
                    data = json.loads(lines[1][len("data: "):])
                    self.assertEqual(name, data["type"])
                    events.append(data)
                return r.status, events
            return r.status, json.loads(raw)
        finally:
            c.close()



class OverHttp(Server):
    def test_non_streaming_text_with_reasoning(self):
        code, r = self.post({"model": "m", "input": "hi", "store": False})
        self.assertEqual(code, 200)
        self.assertEqual((r["object"], r["status"], r["error"]), ("response", "completed", None))
        rs, msg = r["output"]
        self.assertEqual(rs["type"], "reasoning")
        self.assertEqual(rs["content"], [{"type": "reasoning_text", "text": "Read it.\n"}])
        self.assertEqual(rs["summary"], [])
        self.assertNotIn("encrypted_content", rs)
        self.assertEqual(msg["type"], "message")
        self.assertEqual(msg["content"][0]["text"], "The file says before.")
        u = r["usage"]
        self.assertEqual(u["output_tokens"], len(self.tok.encode(ANSWER)) + 1)        # + the end-of-turn token
        self.assertEqual(u["output_tokens_details"]["reasoning_tokens"], len("Read it.\n</think>"))
        self.assertEqual(u["total_tokens"], u["input_tokens"] + u["output_tokens"])
        self.assertEqual(r["store"], False)

    def test_stream_event_order(self):
        code, events = self.post({"model": "m", "input": "hi", "stream": True,
                                  "include": ["reasoning.encrypted_content"]})
        self.assertEqual(code, 200)
        types = [e["type"] for e in events]
        deltas_r = types.count("response.reasoning_text.delta")
        deltas_t = types.count("response.output_text.delta")
        self.assertGreater(deltas_r, 0)
        self.assertGreater(deltas_t, 0)
        self.assertEqual(types, ["response.created", "response.in_progress",
                                 "response.output_item.added", *["response.reasoning_text.delta"] * deltas_r,
                                 "response.reasoning_text.done", "response.output_item.done",
                                 "response.output_item.added", "response.content_part.added",
                                 *["response.output_text.delta"] * deltas_t,
                                 "response.output_text.done", "response.content_part.done",
                                 "response.output_item.done", "response.completed"])
        self.assertEqual([e["sequence_number"] for e in events], list(range(len(events))))
        final = events[-1]["response"]
        self.assertEqual(final["status"], "completed")
        rs, msg = final["output"]
        self.assertEqual([e["item"]["id"] for e in events if e["type"] == "response.output_item.done"],
                         [rs["id"], msg["id"]])
        self.assertEqual("".join(e["delta"] for e in events if e["type"] == "response.output_text.delta"),
                         msg["content"][0]["text"])
        self.assertTrue(rs["encrypted_content"].startswith(ENCRYPTED_PREFIX))
        # the encrypted_content alone brings the thinking back into the prompt
        replay = input_messages({"input": [{"role": "user", "content": "hi"},
                                           {"type": "reasoning", "summary": [], "encrypted_content":
                                            rs["encrypted_content"]}, msg]})
        self.assertEqual(replay[1]["reasoning_content"], "Read it.\n")

    def test_max_output_tokens_ends_incomplete(self):
        code, r = self.post({"model": "m", "input": "hi", "max_output_tokens": 5})
        self.assertEqual(code, 200)
        self.assertEqual(r["status"], "incomplete")
        self.assertEqual(r["incomplete_details"], {"reason": "max_output_tokens"})
        self.assertEqual(r["output"][0]["status"], "incomplete")
        code, events = self.post({"model": "m", "input": "hi", "max_output_tokens": 5, "stream": True})
        self.assertEqual(events[-1]["type"], "response.incomplete")

    def test_max_output_tokens_zero_and_minus_one_mean_no_cap(self):
        # #4036: the documented "no cap" values; the answer is complete, not cut at the cap
        for n in (0, -1):
            code, r = self.post({"model": "m", "input": "hi", "max_output_tokens": n})
            self.assertEqual((code, r["status"]), (200, "completed"), (n, r))
            self.assertIsNone(r["incomplete_details"])
            code, events = self.post({"model": "m", "input": "hi", "max_output_tokens": n, "stream": True})
            self.assertEqual((code, events[-1]["type"]), (200, "response.completed"), n)

    def test_max_output_tokens_bad_values_are_400(self):
        for n in (-2, -100, 1.5, True, "5"):
            code, r = self.post({"model": "m", "input": "hi", "max_output_tokens": n})
            self.assertEqual(code, 400, (n, r))
            self.assertEqual(r["error"]["param"], "max_output_tokens", n)

    def test_effort_none_does_not_think(self):
        self.engine.scripts = [self.tok.encode("Hello.<|im_end|>", parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        code, r = self.post({"model": "m", "input": "hi", "reasoning": {"effort": "none"}})
        self.assertEqual([o["type"] for o in r["output"]], ["message"])
        self.assertIn("<think>\n\n</think>", self.tok.decode(self.engine.last_prompt))

    def test_errors_use_the_responses_format(self):
        for body, param in (({"model": "m"}, "input"), ({"model": "m", "input": "x", "conversation": "c"},
                                                         "conversation"),
                            ({"model": "m", "input": "x", "reasoning": {"effort": "huge"}}, "reasoning.effort")):
            code, r = self.post(body)
            self.assertEqual(code, 400)
            self.assertEqual(set(r["error"]), {"message", "type", "param", "code"})
            self.assertEqual(r["error"]["param"], param)
        code, r = self.post({"model": "m", "input": "x", "previous_response_id": "r"})
        self.assertEqual((code, r["error"]["param"], r["error"]["code"]),
                         (404, "previous_response_id", "previous_response_not_found"))
        code, r = self.post({}, path="/v1/responses/resp_123/cancel")
        self.assertEqual(code, 404)
        self.assertEqual(r["error"]["code"], "not_found")
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request("POST", "/v1/responses", body=b"{not json", headers={"Content-Type": "application/json"})
        r = c.getresponse()
        err = json.loads(r.read())["error"]
        c.close()
        self.assertEqual((r.status, err["type"], err["param"]), (400, "invalid_request_error", None))

    def test_too_long_for_the_context(self):
        code, r = self.post({"model": "m", "input": "x" * 20000})
        self.assertEqual(code, 400)
        self.assertEqual(r["error"]["code"], "context_length_exceeded")

    def test_api_key_and_foreign_pages(self):
        self.svc.api_key = "s3cret"
        self.assertEqual(self.post({"model": "m", "input": "hi"})[0], 401)
        self.assertEqual(self.post({"model": "m", "input": "hi"}, headers={"Authorization": "Bearer s3cret"})[0], 200)
        self.svc.api_key = None
        code, r = self.post({"model": "m", "input": "hi"}, headers={"Origin": "https://evil.example.com"})
        self.assertEqual(code, 403)

    def test_a_foreign_page_cannot_name_a_file_as_an_image(self):
        """#553: the chat routes refuse a file image from another origin; so does /v1/responses."""
        def body(src):
            return {"model": "m", "input": [{"role": "user", "content": [
                {"type": "input_text", "text": "what is it?"}, {"type": "input_image", "image_url": src}]}]}
        self.svc.cors_origins = ["*"]                  # a page cors_origins lets in may send JSON, not name a file
        for src in (r"\\host\share\x.png", "/etc/passwd", "file:///C:/x.png"):
            with self.subTest(src=src):
                code, r = self.post(body(src), headers={"Origin": "https://evil.example.com"})
                self.assertEqual(code, 400, r)
                self.assertIn("another origin", r["error"]["message"])
        # data: and http(s) are the page's own to send: not refused by this check (no vision here, so a 400 of another kind)
        for src in ("data:image/png;base64,iVBORw0KGgo=", "https://example.com/x.png"):
            code, r = self.post(body(src), headers={"Origin": "https://evil.example.com"})
            self.assertNotIn("another origin", json.dumps(r))

    def test_json_schema_text_format(self):
        self.engine.scripts = [self.tok.encode("</think>\n\n{\"n\": 3}<|im_end|>", parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        fmt = {"type": "json_schema", "name": "num", "strict": True,
               "schema": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}}
        code, r = self.post({"model": "m", "input": "a number", "text": {"format": fmt}})
        self.assertEqual(code, 200, r)
        self.assertEqual(r["output"][-1]["content"][0]["text"], "{\"n\":3}")
        code, events = self.post({"model": "m", "input": "a number", "text": {"format": fmt}, "stream": True})
        self.assertEqual([e["delta"] for e in events if e["type"] == "response.output_text.delta"], ["{\"n\":3}"])
        self.assertEqual(events[-1]["type"], "response.completed")
        # an answer that fails the schema - only jsonschema can tell: it is optional (serve/structured.py), and
        # without it a json_schema answer is checked to be one JSON object, which {"n": 3} is
        try:
            import jsonschema  # noqa: F401
        except ImportError:
            return
        bad = {**fmt, "schema": {**fmt["schema"], "properties": {"n": {"type": "string"}}}}
        code, r = self.post({"model": "m", "input": "a number", "text": {"format": bad}})
        self.assertEqual((code, r["error"]["code"]), (502, "structured_output_failed"))
        code, events = self.post({"model": "m", "input": "a number", "text": {"format": bad}, "stream": True})
        self.assertEqual(events[-1]["type"], "response.failed")
        self.assertEqual(events[-1]["response"]["error"]["code"], "structured_output_failed")

    def say(self, text):
        self.engine.scripts = [self.tok.encode(text + "<|im_end|>", parse_special=True)]
        self.engine.script = self.engine.scripts[0]

    def test_json_format_cut_by_the_cap_ends_incomplete(self):
        answer = "{\"a\": \"bcdefghijklmnopqrstuvwxyz\"}"
        self.say(answer)
        ask = {"model": "m", "input": "json", "reasoning": {"effort": "none"}, "max_output_tokens": 8}
        code, plain = self.post(ask)
        self.assertEqual((code, plain["status"]), (200, "incomplete"))
        cut = plain["output"][-1]["content"][0]["text"]
        self.assertTrue(answer.startswith(cut) and cut != answer, cut)
        schema = {"type": "json_schema", "name": "x", "strict": True,
                  "schema": {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}}
        for fmt in ({"type": "json_object"}, schema):
            with self.subTest(fmt=fmt["type"]):
                body = {**ask, "text": {"format": fmt}}
                code, r = self.post(body)
                self.assertEqual((code, r.get("status")), (200, "incomplete"), r)
                self.assertEqual(r["incomplete_details"], {"reason": "max_output_tokens"})
                self.assertIsNone(r["error"])
                # as a plain answer is cut: the words so far, and the item says it is not whole
                self.assertEqual([o["type"] for o in r["output"]], ["message"])
                self.assertEqual(r["output"][0]["status"], "incomplete")
                self.assertEqual(r["output"][0]["content"][0]["text"], cut)
                code, events = self.post({**body, "stream": True})
                self.assertEqual(code, 200)
                self.assertEqual([e["type"] for e in events],
                                 ["response.created", "response.in_progress", "response.output_item.added",
                                  "response.content_part.added", "response.output_text.delta",
                                  "response.output_text.done", "response.content_part.done",
                                  "response.output_item.done", "response.incomplete"])
                self.assertEqual(events[-2]["item"]["status"], "incomplete")
                final = events[-1]["response"]
                self.assertEqual((final["status"], final["incomplete_details"], final["error"]),
                                 ("incomplete", {"reason": "max_output_tokens"}, None))
                self.assertEqual(final["output"][0]["status"], "incomplete")
                self.assertEqual(final["output"][0]["content"][0]["text"], cut)

    def test_json_format_cut_in_the_thinking_has_no_message(self):
        self.say("Thinking about it for a while.\n</think>\n\n{\"a\": 1}")
        body = {"model": "m", "input": "json", "max_output_tokens": 8, "text": {"format": {"type": "json_object"}}}
        code, r = self.post(body)
        self.assertEqual((code, r.get("status")), (200, "incomplete"), r)
        self.assertEqual([(o["type"], o["status"]) for o in r["output"]], [("reasoning", "incomplete")])
        code, events = self.post({**body, "stream": True})
        self.assertEqual((code, events[-1]["type"]), (200, "response.incomplete"))

    def test_json_format_finished_answer_is_still_checked(self):
        # only the cap skips the check: an answer the model finished is still JSON, or 502, under a cap it did not reach
        body = {"model": "m", "input": "json", "reasoning": {"effort": "none"}, "max_output_tokens": 200,
                "text": {"format": {"type": "json_object"}}}
        self.say("{\"a\": 1}")
        code, r = self.post(body)
        self.assertEqual(code, 200, r)
        self.assertEqual((r["status"], r["output"][0]["status"]), ("completed", "completed"))
        self.say("not json")
        code, r = self.post(body)
        self.assertEqual((code, r["error"]["code"]), (502, "structured_output_failed"))
        code, events = self.post({**body, "stream": True})
        self.assertEqual(events[-1]["type"], "response.failed")
        self.assertEqual(events[-1]["response"]["error"]["code"], "structured_output_failed")

    def assert_cut_short(self, body, text):
        code, r = self.post(body)
        self.assertEqual(code, 200, r)
        self.assertEqual((r["status"], r["incomplete_details"]), ("incomplete", {"reason": "max_output_tokens"}))
        self.assertEqual([(o["type"], o["status"]) for o in r["output"]], [("message", "incomplete")])
        self.assertEqual(r["output"][0]["content"][0]["text"], text)

    def test_json_format_cut_right_after_whole_json_is_still_incomplete(self):
        # the check takes only finish stop, so the text can be whole JSON and is still not called finished
        self.say("{\"a\":1}xxxxxxxx")
        self.assert_cut_short({"model": "m", "input": "json", "reasoning": {"effort": "none"}, "max_output_tokens": 7,
                               "text": {"format": {"type": "json_object"}}}, "{\"a\":1}")

    def test_json_format_cut_with_no_cap_ends_incomplete(self):
        # the other length finishes, with no max_output_tokens: the same end as a plain answer
        plain = {"model": "m", "input": "json", "reasoning": {"effort": "none"}}
        body = {**plain, "text": {"format": {"type": "json_object"}}}
        answer = "{\"a\": \"" + "".join(f"{i:04d}" for i in range(100)) + "\"}"
        self.say(answer)
        self.post(body)
        self.engine.max_context = len(self.engine.last_prompt) + 8 + 30      # CTX_SLACK, and room for 30 tokens
        with self.subTest("full context"):
            self.assert_cut_short(body, answer[:30])
        self.engine.max_context = 16384
        self.svc.repeat_stop_tokens = 20
        self.say("{\"a\": \"" + "b" * 100)
        with self.subTest("repeat stop"):
            code, r = self.post(plain)
            cut = r["output"][0]["content"][0]["text"]
            self.assertLess(len(cut), 40, r)
            self.assert_cut_short(body, cut)

    def test_chat_json_format_cut_is_still_502(self):
        self.say("{\"a\": \"bcdefghijklmnopqrstuvwxyz\"}")
        body = {"model": "m", "messages": [{"role": "user", "content": "json"}], "max_tokens": 8,
                "response_format": {"type": "json_object"}}
        code, r = self.post(body, path="/v1/chat/completions")
        self.assertEqual((code, r["error"]["code"]), (502, "structured_output_failed"))

    def test_monitor_and_status(self):
        self.svc.api_monitor = True
        self.post({"model": "m", "input": "hi", "stream": True})
        rec = self.svc.request_records()[0]
        self.assertEqual(rec["path"], "/v1/responses")
        full = self.svc.request_records(rec["id"])
        self.assertEqual(full["output"], "The file says before.")
        self.assertEqual(full["reasoning"], "Read it.\n")
        self.assertIn("/v1/responses", self.svc.v1_status()["dialects"])


class ToolRoundTrip(Server):
    script = [CALL, ANSWER]

    def test_function_call_round_trip(self):
        user = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "what is in a.txt?"}]}
        code, events = self.post({"model": "m", "instructions": "You are a coding agent.", "input": [user],
                                  "tools": TOOLS, "store": False, "stream": True,
                                  "include": ["reasoning.encrypted_content"], "reasoning": {"summary": "auto"},
                                  "parallel_tool_calls": True, "tool_choice": "auto"})
        self.assertEqual(code, 200)
        first_prompt = self.tok.decode(self.engine.last_prompt)
        types = [e["type"] for e in events]
        n_args = types.count("response.function_call_arguments.delta")
        self.assertGreater(n_args, 0)
        call_part = types[types.index("response.output_text.done") + 2:]
        self.assertEqual(call_part, ["response.output_item.done", "response.output_item.added",
                                     *["response.function_call_arguments.delta"] * n_args,
                                     "response.function_call_arguments.done", "response.output_item.done",
                                     "response.completed"])
        output = events[-1]["response"]["output"]
        self.assertEqual([o["type"] for o in output], ["reasoning", "message", "function_call"])
        fc = output[2]
        self.assertEqual((fc["name"], json.loads(fc["arguments"]), fc["status"]),
                         ("exec_command", {"cmd": "cat a.txt"}, "completed"))
        self.assertTrue(fc["call_id"])
        added = next(e for e in events if e["type"] == "response.output_item.added"
                     and e["item"]["type"] == "function_call")
        self.assertEqual((added["item"]["call_id"], added["item"]["arguments"]), (fc["call_id"], ""))
        # Codex sends everything back, plus the result: the prompt continues exactly where the model stopped
        code, r = self.post({"model": "m", "instructions": "You are a coding agent.", "tools": TOOLS, "store": False,
                             "input": [user, *output, {"type": "function_call_output", "call_id": fc["call_id"],
                                                       "output": "before"}]})
        self.assertEqual(code, 200, r)
        second_prompt = self.tok.decode(self.engine.last_prompt)
        self.assertTrue(second_prompt.startswith(first_prompt + CALL + "<|im_end|>"), second_prompt[-600:])
        self.assertIn("<tool_response>\nbefore\n</tool_response>", second_prompt)
        self.assertEqual(r["output"][-1]["content"][0]["text"], "The file says before.")

    def test_quoted_incomplete_wrapper_is_not_a_completed_call(self):
        text = "Format: " + CALL[CALL.index("<tool_call>"):].removesuffix("</tool_call>") + "and then I explain it."
        self.engine.scripts = [self.tok.encode("</think>\n\n" + text + "<|im_end|>", parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        for stream in (False, True):
            code, result = self.post({"model": "m", "input": "explain the format", "tools": TOOLS, "stream": stream})
            self.assertEqual(code, 200, result)
            final = result[-1]["response"] if stream else result
            calls = [item for item in final["output"] if item["type"] == "function_call"]
            self.assertFalse(any(item["status"] == "completed" for item in calls))
            for call in calls:
                with self.assertRaises(ValueError):
                    json.loads(call["arguments"])
            self.assertEqual("".join(item["content"][0]["text"] for item in final["output"]
                                     if item["type"] == "message"), text)

    def test_namespace_call_written_with_double_underscore(self):
        # Qwen writes Codex's MCP tools in their flat `mcp__server__tool` form; Codex only
        # runs the call when it comes back with its namespace.
        self.engine.scripts = [self.tok.encode(
            "</think>\n\n<tool_call>\n<function=mcp__websearch__web_search>\n<parameter=query>\nstrata\n"
            "</parameter>\n</function>\n</tool_call><|im_end|>", parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        tools = [{"type": "namespace", "name": "mcp__websearch", "description": "Search.", "tools": [
            {"type": "function", "name": "web_search",
             "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}]}]
        code, r = self.post({"model": "m", "input": "go", "tools": tools})
        self.assertEqual(code, 200, r)
        call, = r["output"]
        self.assertEqual((call["namespace"], call["name"], json.loads(call["arguments"])),
                         ("mcp__websearch", "web_search", {"query": "strata"}))

        # Two canonical names share this alias. It must not invoke the first namespace.
        self.engine.scripts = [self.tok.encode(
            "</think>\n\n<tool_call>\n<function=a__b__c>\n</function>\n</tool_call><|im_end|>",
            parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        tools = [{"type": "namespace", "name": "a", "tools": [{"type": "function", "name": "b__c"}]},
                 {"type": "namespace", "name": "a__b", "tools": [{"type": "function", "name": "c"}]}]
        for stream in (False, True):
            code, r = self.post({"model": "m", "input": "go", "tools": tools, "stream": stream})
            self.assertEqual(code, 200, r)
            output = r[-1]["response"]["output"] if stream else r["output"]
            # not an alias of either: with tools declared (the 0.2.2 rule, #3075) a call for an undeclared name stays text
            self.assertFalse([item for item in output if item.get("type") == "function_call"], output)
            self.assertIn("a__b__c", json.dumps(output))

        # A declared exact name wins over alias spellings and keeps its string schema.
        tools.append({"type": "function", "name": "a__b__c", "parameters": {
            "type": "object", "properties": {"path": {"type": "string"}}}})
        self.engine.scripts = [self.tok.encode(
            "</think>\n\n<tool_call>\n<function=a__b__c>\n<parameter=path>\n123\n</parameter>\n"
            "</function>\n</tool_call><|im_end|>", parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        for stream in (False, True):
            code, r = self.post({"model": "m", "input": "go", "tools": tools, "stream": stream})
            self.assertEqual(code, 200, r)
            output = r[-1]["response"]["output"] if stream else r["output"]
            call, = output
            self.assertNotIn("namespace", call)
            self.assertEqual((call["name"], json.loads(call["arguments"])), ("a__b__c", {"path": "123"}))

    def test_namespace_and_custom_calls_come_back_under_their_own_names(self):
        self.engine.scripts = [self.tok.encode(
            "</think>\n\n<tool_call>\n<function=multi_agent_v1.spawn_agent>\n<parameter=message>\nhi\n</parameter>\n"
            "</function>\n</tool_call>\n<tool_call>\n<function=apply_patch>\n<parameter=input>\n*** Begin Patch\n"
            "</parameter>\n</function>\n</tool_call><|im_end|>", parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        tools = [{"type": "namespace", "name": "multi_agent_v1", "description": "Agents.", "tools": [
            {"type": "function", "name": "spawn_agent", "strict": False,
             "parameters": {"type": "object", "properties": {"message": {"type": "string"}}}}]},
            {"type": "custom", "name": "apply_patch", "description": "Edit files."}]
        code, r = self.post({"model": "m", "input": "go", "tools": tools})
        self.assertEqual(code, 200, r)
        ns, custom = r["output"]
        self.assertEqual((ns["type"], ns["namespace"], ns["name"], json.loads(ns["arguments"])),
                         ("function_call", "multi_agent_v1", "spawn_agent", {"message": "hi"}))
        self.assertEqual((custom["type"], custom["name"], custom["input"]),
                         ("custom_tool_call", "apply_patch", "*** Begin Patch"))
        msgs = input_messages({"input": [{"role": "user", "content": "go"}, ns, custom,
                                         {"type": "function_call_output", "call_id": ns["call_id"], "output": "1"},
                                         {"type": "custom_tool_call_output", "call_id": custom["call_id"],
                                          "output": "2"}]})
        self.assertEqual([c["function"]["name"] for c in msgs[1]["tool_calls"]],
                         ["multi_agent_v1.spawn_agent", "apply_patch"])

    def test_tool_search_then_a_found_tool(self):
        """#1917 end to end: the model searches, the client answers with what it found, the model calls a found tool.
        The second prompt continues the first one exactly (the cache holds), and the finds stay out of the tool list."""
        search = ("Let me search.\n</think>\n\nSearching.\n\n<tool_call>\n<function=tool_search>\n<parameter=query>\n"
                  "read a file\n</parameter>\n</function>\n</tool_call>")
        read = ("Found it.\n</think>\n\nReading.\n\n<tool_call>\n<function=mcp__fs.read>\n<parameter=path>\na.txt\n"
                "</parameter>\n</function>\n</tool_call>")
        self.engine.scripts = [self.tok.encode(s + "<|im_end|>", parse_special=True) for s in (search, read)]
        self.engine.script = self.engine.scripts[0]
        user = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "read a.txt"}]}
        base = {"model": "m", "instructions": "You are a coding agent.", "tools": [*TOOLS, SEARCH_TOOL],
                "store": False, "include": ["reasoning.encrypted_content"]}
        code, events = self.post({**base, "input": [user], "stream": True})
        self.assertEqual(code, 200)
        first_prompt = self.tok.decode(self.engine.last_prompt)
        self.assertNotIn("response.function_call_arguments.delta", [e["type"] for e in events])
        output = events[-1]["response"]["output"]
        call = output[-1]
        self.assertEqual((call["type"], call["execution"], call["arguments"], call["status"]),
                         ("tool_search_call", "client", {"query": "read a file"}, "completed"))
        self.assertNotIn("name", call)
        code, r = self.post({**base, "input": [user, *output, {**FOUND, "call_id": call["call_id"]}]})
        self.assertEqual(code, 200, r)
        second_prompt = self.tok.decode(self.engine.last_prompt)
        self.assertTrue(second_prompt.startswith(first_prompt + search + "<|im_end|>"), second_prompt[-800:])
        self.assertNotIn("mcp__fs.read", first_prompt)
        # the parser and the response accept the found tool (request-scoped; the prompt above is unchanged)
        fc = r["output"][-1]
        self.assertEqual((fc["type"], fc["namespace"], fc["name"], json.loads(fc["arguments"])),
                         ("function_call", "mcp__fs", "read", {"path": "a.txt"}))
        # ... and only what the search returned in this request: without the search's output in the input the same
        # text is not read as the found tool (no mcp__fs / read call; nothing carries over from an earlier request)
        self.engine.scripts = [self.tok.encode(read + "<|im_end|>", parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        code, r = self.post({**base, "input": [user]})
        self.assertEqual(code, 200, r)
        self.assertFalse([o for o in r["output"] if o.get("type") == "function_call" and o.get("name") == "read"], r)


class JsonFormatWithTools(Server):
    """#782: Codex's review request carries an `additional_tools` item, tools, and `text.format` json_schema together.
    A tool call passes through; the schema is checked on the answer that ends in text."""
    FMT = {"type": "json_schema", "name": "guardian_review", "strict": True,
           "schema": {"type": "object", "properties": {"outcome": {"type": "string"}, "rationale": {"type": "string"}},
                      "required": ["outcome", "rationale"], "additionalProperties": False}}

    def request(self, **extra):
        user = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "review this call"}]}
        more = {"type": "additional_tools", "role": "developer", "tools": [
            {"type": "function", "name": "later_tool", "parameters": {"type": "object"}}]}
        return {"model": "m", "instructions": "You are a reviewer.", "input": [more, user], "tools": TOOLS,
                "tool_choice": "auto", "parallel_tool_calls": False, "store": False,
                "text": {"format": self.FMT}, **extra}

    def script_with(self, text):
        self.engine.scripts = [self.tok.encode(text, parse_special=True)]
        self.engine.script = self.engine.scripts[0]

    def test_a_tool_call_passes_through(self):
        self.script_with(CALL + "<|im_end|>")
        for stream in (False, True):
            code, r = self.post(self.request(stream=stream))
            self.assertEqual(code, 200, r)
            final = r if not stream else r[-1]["response"]
            self.assertEqual(final["status"], "completed")
            self.assertEqual([o["type"] for o in final["output"]][-2:], ["message", "function_call"])
            call, = [o for o in final["output"] if o["type"] == "function_call"]
            self.assertEqual((call["type"], call["name"], json.loads(call["arguments"])),
                             ("function_call", "exec_command", {"cmd": "cat a.txt"}))
        # the model is told the schema is for its final answer, not for a turn that calls a tool
        self.assertIn("applies only to your final answer", self.tok.decode(self.engine.last_prompt))

    def test_the_final_text_answer_is_the_schema_object(self):
        self.script_with('</think>\n\n{"outcome": "allow", "rationale": "read only"}<|im_end|>')
        code, r = self.post(self.request())
        self.assertEqual(code, 200, r)
        self.assertEqual(json.loads(r["output"][-1]["content"][0]["text"]),
                         {"outcome": "allow", "rationale": "read only"})
        code, events = self.post(self.request(stream=True))
        self.assertEqual(events[-1]["type"], "response.completed")
        self.assertEqual(len([e for e in events if e["type"] == "response.output_text.delta"]), 1)

    def test_a_text_answer_that_breaks_the_schema_fails_as_without_tools(self):
        try:
            import jsonschema  # noqa: F401
        except ImportError:
            self.skipTest("the schema check needs jsonschema")
        self.script_with('</think>\n\n{"outcome": 3}<|im_end|>')
        code, r = self.post(self.request())
        self.assertEqual((code, r["error"]["code"]), (502, "structured_output_failed"))


class ForcingEngine(MockEngine):
    """Thinks, then answers in text - unless its prompt already opens a call (a forced tool_choice): then it finishes
    that call.  Records every prompt it is given."""
    THOUGHT = "I could look this up. "
    ANSWER = "The answer is 4."
    ARGS = "<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>"
    first_name = "exec_command"                      # what the model writes after a bare "<tool_call>\n"

    def __init__(self, tok):
        super().__init__(tok, "x", max_context=16384)
        self.prompts = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        prompt = self.tok.decode(ids)
        if prompt.endswith("<tool_call>\n"):
            text = "<function=" + self.first_name + ">\n" + self.ARGS
        elif prompt.endswith(("<function=exec_command>\n", "<function=apply_patch>\n", "<function=mcp__fs.read>\n")):
            text = self.ARGS
        elif prompt.endswith("</think>\n\n"):
            text = self.ANSWER
        else:
            text = self.THOUGHT + "</think>\n\n" + self.ANSWER
        for t in (self.tok.encode(text) + self.tok.encode("<|im_end|>", parse_special=True))[:max_new]:
            if cancel.is_set():
                return
            yield t


class ForcedToolChoice(Server):
    """#790's follow-up: tool_choice "required" or a named function opens the call here too, as on the chat route."""
    TWO = TOOLS + [{"type": "function", "name": "other", "parameters": {"type": "object", "properties": {}}}]
    NAMED = {"type": "function", "name": "exec_command"}
    NO_THINKING = {"reasoning": {"effort": "none"}}

    def setUp(self):
        super().setUp()
        self.engine = self.svc.engine = ForcingEngine(self.tok)

    def request(self, **extra):
        return {"model": "m", "input": "hi", "tools": self.TWO, **extra}

    def final(self, body):
        """The finished response of a whole reply or of a stream."""
        code, r = self.post(body)
        self.assertEqual(code, 200, r)
        return r[-1]["response"] if body.get("stream") else r

    def test_required_and_named_after_the_thinking(self):
        for choice in ("required", self.NAMED):
            for stream in (False, True):
                with self.subTest(choice=choice, stream=stream):
                    self.engine.prompts = []
                    r = self.final(self.request(tool_choice=choice, stream=stream))
                    self.assertEqual(r["status"], "completed")
                    self.assertEqual([o["type"] for o in r["output"]], ["reasoning", "function_call"])
                    call = r["output"][-1]
                    self.assertEqual((call["name"], json.loads(call["arguments"])), ("exec_command", {"cmd": "ls"}))
                    self.assertEqual(r["tool_choice"], choice)
                    self.assertEqual(len(self.engine.prompts), 2, "the thinking, then the call")
                    first, second = self.engine.prompts
                    opening = "<tool_call>\n" + ("<function=exec_command>\n" if choice == self.NAMED else "")
                    self.assertEqual(second, first + self.tok.encode(ForcingEngine.THOUGHT + "</think>\n\n" + opening))

    def test_without_thinking_the_prompt_ends_with_the_opening(self):
        for choice in ("required", self.NAMED):
            for stream in (False, True):
                with self.subTest(choice=choice, stream=stream):
                    self.engine.prompts = []
                    r = self.final(self.request(tool_choice=choice, stream=stream, **self.NO_THINKING))
                    self.assertEqual([o["type"] for o in r["output"]], ["function_call"])
                    self.assertEqual(r["output"][0]["name"], "exec_command")
                    self.assertEqual(len(self.engine.prompts), 1)
                    opening = "<tool_call>\n" + ("<function=exec_command>\n" if choice == self.NAMED else "")
                    self.assertTrue(self.tok.decode(self.engine.prompts[0]).endswith("</think>\n\n" + opening))

    def test_the_stream_sends_the_call_as_its_events(self):
        code, events = self.post(self.request(tool_choice="required", stream=True, **self.NO_THINKING))
        self.assertEqual(code, 200)
        kinds = [e["type"] for e in events]
        self.assertIn("response.function_call_arguments.done", kinds)
        self.assertNotIn("response.output_text.delta", kinds)

    def test_required_lets_the_model_pick_among_the_tools(self):
        self.engine.first_name = "other"
        self.engine.ARGS = "</function>\n</tool_call>"
        r = self.final(self.request(tool_choice="required", **self.NO_THINKING))
        self.assertEqual([(o["type"], o.get("name")) for o in r["output"]], [("function_call", "other")])

    def test_a_custom_tool_and_a_namespaced_tool(self):
        self.engine.ARGS = "<parameter=input>\nx\n</parameter>\n</function>\n</tool_call>"
        self.engine.first_name = "apply_patch"
        r = self.final(self.request(tools=[{"type": "custom", "name": "apply_patch"}], tool_choice="required",
                                    **self.NO_THINKING))
        self.assertEqual([(o["type"], o.get("name"), o.get("input")) for o in r["output"]],
                         [("custom_tool_call", "apply_patch", "x")])
        self.engine.ARGS = "</function>\n</tool_call>"
        space = [{"type": "namespace", "name": "mcp__fs", "tools": [{"type": "function", "name": "read"}]}]
        r = self.final(self.request(tools=space, tool_choice={"type": "function", "name": "mcp__fs.read"},
                                    **self.NO_THINKING))
        self.assertEqual([(o["type"], o.get("namespace"), o.get("name")) for o in r["output"]],
                         [("function_call", "mcp__fs", "read")])

    def test_a_format_binds_the_answer_not_the_forced_call(self):
        r = self.final(self.request(tool_choice="required", text={"format": {"type": "json_object"}},
                                    **self.NO_THINKING))
        self.assertEqual([o["type"] for o in r["output"]], ["function_call"])

    def test_the_other_spellings_force_too(self):
        """tool_choice_of reads the chat route's and the Anthropic route's shapes as well."""
        for choice, opening in (({"type": "function", "function": {"name": "exec_command"}}, "<function=exec_command>\n"),
                                ({"type": "tool", "name": "exec_command"}, "<function=exec_command>\n"),
                                ({"type": "any"}, ""), ({"type": "required"}, "")):
            with self.subTest(choice=choice):
                self.engine.prompts = []
                r = self.final(self.request(tool_choice=choice, **self.NO_THINKING))
                self.assertEqual([o["type"] for o in r["output"]], ["function_call"])
                self.assertTrue(self.tok.decode(self.engine.prompts[0]).endswith("<tool_call>\n" + opening))

    def test_what_the_force_does_not_catch(self):
        """No grammar: the opening is all the server writes.  These replies are not a good call, and say so here."""
        self.engine.ARGS = "Sorry, I cannot."
        fmt = {"text": {"format": {"type": "json_object"}}}
        for extra in ({}, fmt):                      # a named call opened: the text is dropped, the call is unfinished
            with self.subTest(named=extra):
                r = self.final(self.request(tool_choice=self.NAMED, **extra, **self.NO_THINKING))
                self.assertEqual(r["status"], "completed")
                self.assertEqual([(o["type"], o["status"], o.get("arguments")) for o in r["output"]],
                                 [("function_call", "incomplete", "{")])
        self.engine.first_name = "nosuch"            # "required": a name that is no tool is text, which a format refuses
        r = self.final(self.request(tool_choice="required", **self.NO_THINKING))
        self.assertEqual([o["type"] for o in r["output"]], ["message"])
        code, r = self.post(self.request(tool_choice="required", **fmt, **self.NO_THINKING))
        self.assertEqual((code, r["error"]["code"]), (502, "structured_output_failed"))
        self.svc.engine = MockEngine(self.tok, "Still thinking", max_context=16384)   # the reply ends inside the thinking
        r = self.final(self.request(tool_choice=self.NAMED))
        self.assertEqual([o["type"] for o in r["output"]], ["reasoning"])

    def test_a_name_the_request_never_offered_stays_text(self):
        self.engine.first_name = "nosuch"
        r = self.final(self.request(tool_choice="required", **self.NO_THINKING))
        self.assertEqual([o["type"] for o in r["output"]], ["message"])
        self.assertIn("<function=nosuch>", r["output"][0]["content"][0]["text"])

    def test_auto_absent_and_none_leave_the_tools_to_the_model(self):
        for extra in ({}, {"tool_choice": "auto"}, {"tool_choice": "none"}):
            with self.subTest(extra=extra):
                self.engine.prompts = []
                log = io.StringIO()
                code, r = self.post(self.request(**extra), log=log)
                self.assertEqual(code, 200, r)
                self.assertNotIn("[strata] tool_choice", log.getvalue())
                self.assertEqual([o["type"] for o in r["output"]], ["reasoning", "message"])
                self.assertEqual(r["output"][-1]["content"][0]["text"], ForcingEngine.ANSWER)
                self.assertEqual(len(self.engine.prompts), 1)

    def test_a_choice_it_cannot_honour_acts_as_auto(self):
        """forced_call's rule: an odd choice is logged and must not stop the request."""
        allowed = {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "other"}]}
        space = [{"type": "namespace", "name": "mcp__fs", "tools": [{"type": "function", "name": "read"}]}]
        for extra in ({"tool_choice": {"type": "function", "name": "nosuch"}}, {"tool_choice": {"type": "web_search"}},
                      {"tool_choice": "sometimes"}, {"tool_choice": allowed},
                      {"tool_choice": {"type": "custom", "name": "other"}},
                      {"tool_choice": {"type": "function", "name": "read"}, "tools": space},
                      {"tool_choice": "required", "tools": []},
                      {"tool_choice": "required", "tools": [{"type": "web_search"}]}):
            with self.subTest(extra=extra):
                log = io.StringIO()
                code, r = self.post(self.request(**{**extra, **self.NO_THINKING}), log=log)
                self.assertEqual(code, 200, r)
                self.assertEqual([o["type"] for o in r["output"]], ["message"])
                self.assertEqual(log.getvalue().count("[strata] tool_choice"), 1, log.getvalue())

    def test_a_too_long_compaction_prompt_keeps_the_force_on_its_second_try(self):
        """The fallback of #924 renders the request again: the opening must be in that prompt too."""
        self.svc.codex_compaction_cache = True
        calls, prepare = [], self.svc.prepare

        def too_long_once(*args, **kw):
            calls.append(kw.get("force"))
            if len(calls) == 1:
                raise ValueError("too long for the context")
            return prepare(*args, **kw)
        self.svc.prepare = too_long_once
        shown = responses.prompt_tools
        responses.prompt_tools = lambda req, tools: list(tools)      # a list of its own: not the request's
        self.addCleanup(setattr, responses, "prompt_tools", shown)
        r = self.final(self.request(tool_choice=self.NAMED, **self.NO_THINKING))
        self.assertEqual(calls, ["<tool_call>\n<function=exec_command>\n"] * 2)
        self.assertEqual([o["type"] for o in r["output"]], ["function_call"])


class ThreadTitle(Server):
    def test_a_thread_title_is_answered_without_the_engine(self):
        self.svc.codex_thread_titles = True                      # opt-in: "codex_thread_titles": true in the config
        user = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "what is in a.txt?"}]}
        code, r = self.post({"model": "m", "instructions": "You are a coding agent.", "input": [user], "tools": TOOLS})
        self.assertEqual(code, 200, r)
        seen = list(self.engine.last_prompt)
        self.assertTrue(seen)
        meta = {"session_id": "019a-title", "thread_id": "019a-title", "request_kind": "turn",
                "thread_source": "thread_title"}
        code, r = self.post({
            "model": "m", "instructions": "You are Codex", "tools": [],
            "client_metadata": {"x-codex-turn-metadata": json.dumps(meta)},
            "input": [{"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "Generate a concise title.\n\nUser prompt:\n只回四個字然後停：傾印測試"}]}]})
        self.assertEqual(code, 200, r)
        self.assertEqual(self.engine.last_prompt, seen)
        self.assertEqual(json.loads(r["output"][0]["content"][0]["text"]), {"title": "只回四個字然後停：傾印測試"})
        long = {"model": "m", "instructions": "You are Codex", "tools": [],
                "client_metadata": {"x-codex-turn-metadata": json.dumps(meta)},
                "input": "User prompt:\n" + ("甲" * 40) + "。"}
        self.assertEqual(json.loads(collect(thread_title_events(long, "m"))["output"][0]["content"][0]["text"]),
                         {"title": "甲" * 36})

    def test_off_by_default_the_engine_answers(self):
        meta = {"thread_source": "thread_title"}
        code, r = self.post({"model": "m", "instructions": "You are Codex", "tools": [],
                             "client_metadata": {"x-codex-turn-metadata": json.dumps(meta)},
                             "input": "User prompt:" + chr(10) + "hello"})
        self.assertEqual(code, 200, r)
        self.assertTrue(self.engine.last_prompt)                  # it ran on the engine
        self.assertNotIn('"title"', json.dumps(r["output"]))


class CodexCompactionOverHttp(Server):
    # the compaction answer is tool calls the conversation's tools would make a namespace call and a custom call
    script = [CALL, "</think>\n\n<tool_call>\n<function=multi_agent_v1.spawn_agent>\n<parameter=message>\nhi\n"
                    "</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=apply_patch>\n<parameter=input>\n"
                    "*** Begin Patch\n</parameter>\n</function>\n</tool_call>"]
    tools = TOOLS + [{"type": "namespace", "name": "multi_agent_v1", "description": "Agents.", "tools": [
        {"type": "function", "name": "spawn_agent", "parameters": {"type": "object", "properties": {
            "message": {"type": "string"}}}}]}, {"type": "custom", "name": "apply_patch", "description": "Edit files."}]

    def setUp(self):
        super().setUp()
        responses._kept_prompt_tools = (None, None)
        self.svc.codex_compaction_cache = True       # opt-in (#924)
        self.parser_tools = []
        run = self.svc.run

        def recorded(ids, thinking, tools, *rest):
            self.parser_tools.append(tools)
            return run(ids, thinking, tools, *rest)
        self.svc.run = recorded

    def compaction(self, meta, output="before", between=None, **extra):
        """Codex's turn, (`between`,) then its compaction request: (the compaction prompt, its status and response)."""
        self.engine.turns, self.engine.script = 0, self.engine.scripts[0]
        user = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "what is in a.txt?"}]}
        turn = {"model": "m", "instructions": "You are a coding agent.", "input": [user], "tools": self.tools,
                "include": ["reasoning.encrypted_content"], "client_metadata": codex_meta("turn")}
        code, r = self.post(turn)
        self.assertEqual(code, 200, r)
        self.first_prompt = self.tok.decode(self.engine.last_prompt)
        call = r["output"][-1]
        if between:
            between()
        code, r = self.post({**turn, "tools": [], "parallel_tool_calls": False, "client_metadata": meta, "input": [
            user, *r["output"], {"type": "function_call_output", "call_id": call["call_id"], "output": output},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": COMPACT_PROMPT}]}],
            **extra})
        return self.tok.decode(self.engine.last_prompt), code, r

    def test_the_kept_tools_shape_only_the_prompt(self):
        prompt, code, r = self.compaction(codex_meta("compaction"))
        self.assertEqual(code, 200, r)
        self.assertTrue(prompt.startswith(self.first_prompt + CALL + "<|im_end|>"))   # the cached conversation
        self.assertIn("multi_agent_v1.spawn_agent", prompt[:prompt.index("<|im_end|>")])
        self.assertEqual(self.parser_tools[-1], None)    # the parser gets the request's tools: none
        self.assertEqual(r["tools"], [])
        # the calls come back as for any request without tools: no namespace, no custom tool
        outputs = [(o["type"], o["name"], o.get("namespace")) for o in r["output"]]
        self.assertEqual(outputs, [("function_call", "multi_agent_v1.spawn_agent", None),
                                   ("function_call", "apply_patch", None)])
        # the same request without Codex's metadata (upstream's behaviour): the same answer, but its prompt starts
        # differently, so the engine reads it from the start
        plain, code, r2 = self.compaction({})
        self.assertEqual(code, 200, r2)
        self.assertFalse(plain.startswith(self.first_prompt))
        self.assertNotIn("multi_agent_v1.spawn_agent", plain[:plain.index("<|im_end|>")])
        self.assertEqual(self.parser_tools[-1], None)
        self.assertEqual([(o["type"], o["name"], o.get("namespace")) for o in r2["output"]], outputs)

    def test_a_compaction_too_long_with_the_kept_tools_is_rendered_as_sent(self):
        long = "before\n" * 300                         # a long tool output: the turn fits, its compaction barely
        plain, code, r = self.compaction({}, long, max_output_tokens=64)
        self.assertEqual(code, 200, r)
        fits = len(self.engine.last_prompt) + 64 + 8     # the request as sent, its output, CTX_SLACK
        shown, code, r = self.compaction(codex_meta("compaction"), long, max_output_tokens=64)
        self.assertGreater(len(self.engine.last_prompt) + 64 + 8, fits)   # with the kept tools it would not fit
        self.engine.max_context = fits
        again, code, r = self.compaction(codex_meta("compaction"), long, max_output_tokens=64)
        self.assertEqual(code, 200, r)                   # as without the kept tools, not a context error
        self.assertEqual(again, plain)
        self.assertEqual(self.parser_tools[-1], None)


    def test_a_request_that_fails_leaves_the_kept_tools_as_they_were(self):
        before, code, r = self.compaction(codex_meta("compaction"))
        self.assertEqual(code, 200, r)

        def fails():                                     # B's turn is too long: its prompt never reaches the engine
            code, r = self.post({"model": "m", "input": "x" * 20000, "tools": TOOLS,
                                 "client_metadata": codex_meta("turn", B)})
            self.assertEqual((code, r["error"]["code"]), (400, "context_length_exceeded"))
        again, code, r = self.compaction(codex_meta("compaction"), between=fails)
        self.assertEqual(code, 200, r)
        self.assertEqual(again, before)                  # so A's compaction still starts as A's turn


class HeldEngine(MockEngine):
    """Says `tokens` of its script, then holds the answer open until the request is cancelled or released."""
    tokens = 5

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.holding, self.release = threading.Event(), threading.Event()

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        yield from self.script[:self.tokens]
        self.holding.set()
        while not (cancel.is_set() or self.release.is_set()):
            time.sleep(0.01)
        if not cancel.is_set():
            yield from self.script[self.tokens:]


class ServerCancel(Server):
    """A drain deadline (--shutdown-timeout) cancels requests whose clients are still connected: they are told the
    server is stopping, not that the request was malformed (KeyError 'response'), and a stream ends in response.failed."""
    script = "</think>\n\nThe file says before."
    body = {"input": "hi", "reasoning": {"effort": "none"}}

    def setUp(self):
        super().setUp()
        self.engine = self.svc.engine = HeldEngine(self.tok, self.script, max_context=16384)

    def stop_during(self, body):
        """post(body), and when the engine holds it run the shutdown's own steps, as at a drain deadline."""
        seen = {}

        def stop():
            self.engine.holding.wait(30)
            self.svc.begin_drain()
            seen["pending"] = self.svc.wait_for_drain(0)
            seen["cancelled"] = self.svc.cancel_owned_requests()
        t = threading.Thread(target=stop)
        t.start()
        try:
            result = self.post(body)
        finally:
            t.join()
        self.assertEqual(seen, {"pending": 1, "cancelled": 1})
        return result

    def assert_stopping(self, code, r):
        self.assertEqual(code, 503, r)
        self.assertEqual(r["error"]["type"], "server_error")
        self.assertEqual(r["error"]["code"], "server_draining")
        self.assertEqual(self.response.getheader("Retry-After"), "1")

    def assert_failed_stream(self, code, events):
        self.assertEqual(code, 200)
        self.assertEqual(events[-1]["type"], "response.failed")
        response = events[-1]["response"]
        self.assertEqual(response["status"], "failed")
        self.assertEqual(response["error"]["code"], "server_error")     # OpenAI's ResponseErrorCode is a closed list
        self.assertIn("draining", response["error"]["message"])

    def test_non_stream_cancelled_mid_answer(self):
        self.assert_stopping(*self.stop_during(self.body))

    def test_non_stream_cancelled_before_the_first_token(self):
        self.engine.tokens = 0                           # was a 200 with status "in_progress" and no output
        self.assert_stopping(*self.stop_during(self.body))

    def test_stream_cancelled_mid_answer(self):
        code, events = self.stop_during({**self.body, "stream": True})
        self.assert_failed_stream(code, events)
        self.assertIn("response.output_text.delta", [e["type"] for e in events])

    def test_stream_cancelled_before_the_first_token(self):
        self.engine.tokens = 0
        code, events = self.stop_during({**self.body, "stream": True})
        self.assert_failed_stream(code, events)
        self.assertNotIn("response.output_text.delta", [e["type"] for e in events])

    def test_a_request_that_ends_within_the_drain_is_answered(self):
        def stop():
            self.engine.holding.wait(30)
            self.svc.begin_drain()
            self.engine.release.set()
        t = threading.Thread(target=stop)
        t.start()
        code, r = self.post(self.body)
        t.join()
        self.assertEqual((code, r["status"]), (200, "completed"), r)

    def hang_up(self, draining):
        """A client sends a request and closes its socket while the engine holds it; the watcher cancels it within
        0.5 s.  -> (what the server logged, the state in the monitor)."""
        self.svc.api_monitor = True
        data = json.dumps(self.body).encode()
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            with socket.create_connection(("127.0.0.1", self.port), timeout=30) as s:
                s.sendall(b"POST /v1/responses HTTP/1.1\r\nContent-Type: application/json\r\n"
                          b"Content-Length: %d\r\n\r\n" % len(data) + data)
                self.assertTrue(self.engine.holding.wait(30))
                if draining:
                    self.svc.begin_drain()
            self.assertEqual(self.svc.wait_for_drain(30), 0)
            deadline = time.monotonic() + 30             # the record closes just after the call is released
            while "finished_at" not in self.svc.request_records()[0] and time.monotonic() < deadline:
                time.sleep(0.01)
        return log.getvalue(), self.svc.request_records()[0]["state"]

    def test_a_client_that_hangs_up_is_a_disconnect_not_a_malformed_request(self):
        log, state = self.hang_up(draining=False)
        self.assertNotIn("malformed", log)
        self.assertNotIn("Traceback", log)
        self.assertEqual(state, "disconnected")

    def test_a_client_that_hangs_up_during_a_drain(self):
        log, state = self.hang_up(draining=True)
        self.assertNotIn("malformed", log)
        self.assertNotIn("Traceback", log)
        self.assertEqual(state, "error")                 # the 503 nobody reads: known, and named in the pull request


class ResponsesStrataPrefix(Server):
    """POST /v1/responses strata_prefix (input_items / messages alias) mapping, vision pads, effort tracks & errors."""

    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self._vision_dir = Path(self._tmp.name)
        self._token_counts: dict[str, int] = {}

        outer = self

        class FakeVision:
            def __init__(self):
                self.dir = outer._vision_dir

            def encode(self, source):
                name = hashlib.sha256(str(source).encode("utf-8")).hexdigest()[:16]
                p = self.dir / f"{name}.sve"
                p.write_bytes(b"rows")
                return p, outer._token_counts.get(source, 6)

        self.svc.vision = FakeVision()
        self.recorded: list[tuple[list[int], dict]] = []
        orig_generate = self.engine.generate

        def spy_generate(ids, max_new, sampling, cancel, embeddings=None):
            self.recorded.append((list(ids), dict(sampling)))
            return orig_generate(ids, max_new, sampling, cancel, embeddings=embeddings)

        self.engine.generate = spy_generate

    def tearDown(self):
        super().tearDown()
        self._tmp.cleanup()

    def img_url(self, tag: str, tokens: int) -> str:
        url = f"data:image/png;base64,{base64.b64encode(tag.encode('utf-8')).decode('ascii')}"
        self._token_counts[url] = tokens
        return url

    def last_pin(self) -> tuple[list[int], int | None]:
        ids, sampling = self.recorded[-1]
        prefix = sampling.get("strata_prefix")
        pin = prefix.get("tokens") if isinstance(prefix, dict) else None
        return ids, pin

    def test_first_beat_input_items_zero_with_instructions_matches_chat_messages_one(self):
        img_a = self.img_url("l3_first_a", 12)
        img_b = self.img_url("l3_first_b", 15)
        body_a = {
            "model": "m",
            "instructions": "L1 desktop assistant system instructions.",
            "tools": TOOLS,
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": "Beat 1"},
                {"type": "input_image", "image_url": img_a},
            ]}],
            "strata_prefix": {"input_items": 0},
        }
        body_b = {**body_a, "input": [{"role": "user", "content": [
            {"type": "input_text", "text": "Beat 2 different"},
            {"type": "input_image", "image_url": img_b},
        ]}]}
        code_a, _ = self.post(body_a)
        self.assertEqual(code_a, 200)
        ids_a, pin_a = self.last_pin()
        code_b, _ = self.post(body_b)
        self.assertEqual(code_b, 200)
        ids_b, pin_b = self.last_pin()
        self.assertIsNotNone(pin_a)
        self.assertEqual(pin_a, pin_b)
        self.assertEqual(ids_a[:pin_a], ids_b[:pin_b])
        self.assertEqual(self.tok.decode(ids_a[pin_a:pin_a + 1]), "<|im_start|>")
        self.assertIn("L1 desktop assistant system instructions.", self.tok.decode(ids_a[:pin_a], errors="replace"))

        # Compare directly against /v1/chat/completions {"messages": 1} with the same system + tools.
        chat_req = {"strata_prefix": {"messages": 1}}
        chat_msgs = [
            {"role": "system", "content": "L1 desktop assistant system instructions."},
            {"role": "user", "content": [{"type": "text", "text": "Beat 1"}, {"type": "image", "source": img_a}]},
        ]
        chat_tools = [{"name": "exec_command", "description": "Runs a command.",
                       "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}]
        chat_ids, _, _ = self.svc.prepare(chat_msgs, chat_tools, {}, 16, req=chat_req)
        self.svc.drop_embeddings()
        self.assertEqual(pin_a, chat_req["strata_prefix"]["tokens"])
        self.assertEqual(ids_a[:pin_a], chat_ids[:chat_req["strata_prefix"]["tokens"]])

        # Without instructions, input_items: 0 produces no prefix message and is cleanly ignored (never 400).
        log = io.StringIO()
        code_c, _ = self.post({"model": "m", "input": "only user", "strata_prefix": {"input_items": 0}}, log=log)
        self.assertEqual(code_c, 200)
        self.assertIsNone(self.last_pin()[1])
        self.assertIn("ignored", log.getvalue())

    def test_input_items_and_messages_alias_with_instructions_merged_calls_and_tool_images(self):
        img_u1 = self.img_url("u1_576", 18)
        img_tool = self.img_url("tool_576", 20)
        img_u2 = self.img_url("u2_576", 19)
        img_l3_a = self.img_url("l3_1024_a", 54)
        img_l3_b = self.img_url("l3_1024_b", 60)
        frozen_items = [
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "Step 1"},
                {"type": "input_image", "image_url": img_u1},
            ]},
            {"type": "reasoning", "id": "rs_1", "summary": [],
             "content": [{"type": "reasoning_text", "text": "plan click"}]},
            {"type": "function_call", "call_id": "c1", "name": "exec_command", "arguments": "{\"cmd\":\"click 1\"}"},
            {"type": "function_call", "call_id": "c2", "name": "exec_command", "arguments": "{\"cmd\":\"click 2\"}"},
            {"type": "function_call_output", "call_id": "c1", "output": [
                {"type": "input_text", "text": "clicked 1"},
                {"type": "input_image", "image_url": img_tool},
            ]},
            {"type": "function_call_output", "call_id": "c2", "output": "clicked 2"},
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "Step 2"},
                {"type": "input_image", "image_url": img_u2},
            ]},
        ]
        l3_a = {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "LIVE A"},
            {"type": "input_image", "image_url": img_l3_a},
        ]}
        l3_b = {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "LIVE B changed"},
            {"type": "input_image", "image_url": img_l3_b},
        ]}
        pad = self.tok.encode("<|image_pad|>", parse_special=True)[0]

        for field in ("input_items", "messages"):
            with self.subTest(field=field):
                base = {"model": "m", "store": False, "instructions": "Sys L1", "tools": TOOLS,
                        "strata_prefix": {field: len(frozen_items)}}
                code_a, _ = self.post({**base, "input": frozen_items + [l3_a]})
                self.assertEqual(code_a, 200)
                ids_a, pin_a = self.last_pin()
                code_b, _ = self.post({**base, "input": frozen_items + [l3_b]})
                self.assertEqual(code_b, 200)
                ids_b, pin_b = self.last_pin()

                self.assertIsNotNone(pin_a)
                self.assertEqual(pin_a, pin_b)
                self.assertEqual(ids_a[:pin_a], ids_b[:pin_b])
                self.assertEqual(self.tok.decode(ids_a[pin_a:pin_a + 1]), "<|im_start|>")
                self.assertEqual(ids_a[:pin_a].count(pad), 18 + 20 + 19)
                self.assertEqual(ids_a[pin_a:].count(pad), 54)
                self.assertEqual(ids_b[pin_b:].count(pad), 60)
                self.assertIn(f"pin={pin_a}", StrataEngine.sampling_keys(self.recorded[-1][1]).split())

    def test_30_heterogeneous_images_zero_token_error(self):
        self.engine.max_context = 65536
        pad = self.tok.encode("<|image_pad|>", parse_special=True)[0]
        frozen = []
        expected_l2_pads = 0
        for i in range(24):
            u = self.img_url(f"resp_l2_576_{i}", 18)
            expected_l2_pads += 18
            frozen.append({"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": f"Frame {i}"},
                {"type": "input_image", "image_url": u},
            ]})
            frozen.append({"type": "function_call", "call_id": f"c_{i}", "name": "exec_command",
                           "arguments": f"{{\"cmd\":\"step {i}\"}}"})
            if i < 2:
                tu = self.img_url(f"resp_zoom_1000_{i}", 42 + i * 3)
                expected_l2_pads += 42 + i * 3
                frozen.append({"type": "function_call_output", "call_id": f"c_{i}", "output": [
                    {"type": "input_text", "text": f"zoom {i}"},
                    {"type": "input_image", "image_url": tu},
                ]})
            else:
                frozen.append({"type": "function_call_output", "call_id": f"c_{i}", "output": f"ok {i}"})
        l3_live_a, l3_crop_a = self.img_url("resp_l3_a", 54), self.img_url("resp_crop_a", 11)
        l3_live_b, l3_crop_b = self.img_url("resp_l3_b", 59), self.img_url("resp_crop_b", 14)
        l3_a = {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "LIVE A"},
            {"type": "input_image", "image_url": l3_live_a},
            {"type": "input_image", "image_url": l3_crop_a},
        ]}
        l3_b = {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "LIVE B"},
            {"type": "input_image", "image_url": l3_live_b},
            {"type": "input_image", "image_url": l3_crop_b},
        ]}
        base = {"model": "m", "instructions": "Sys", "tools": TOOLS, "strata_prefix": {"input_items": len(frozen)}}
        self.assertEqual(self.post({**base, "input": frozen + [l3_a]})[0], 200)
        ids_a, pin_a = self.last_pin()
        self.assertEqual(self.post({**base, "input": frozen + [l3_b]})[0], 200)
        ids_b, pin_b = self.last_pin()
        self.assertIsNotNone(pin_a)
        self.assertEqual(pin_a, pin_b)
        self.assertEqual(ids_a[:pin_a], ids_b[:pin_b])
        self.assertEqual(ids_a[:pin_a].count(pad), expected_l2_pads)
        self.assertEqual(ids_a[pin_a:].count(pad), 54 + 11)
        self.assertEqual(ids_b[pin_b:].count(pad), 59 + 14)

    def test_growing_cuts_batch_eviction_and_dual_track_effort(self):
        self.engine.max_context = 65536
        history = []
        pins = []
        for turn in range(12):
            u = self.img_url(f"grow_{turn}", 10 + (turn % 4))
            history.append({"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": f"Turn {turn}"},
                {"type": "input_image", "image_url": u},
            ]})
            history.append({"type": "message", "role": "assistant", "content": f"Ack {turn}"})
            l3 = {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": f"Live {turn}"},
                {"type": "input_image", "image_url": self.img_url(f"live_{turn}", 20)},
            ]}
            code, _ = self.post({"model": "m", "instructions": "Sys", "tools": TOOLS,
                                 "input": history + [l3],
                                 "reasoning": {"effort": "none" if turn % 2 == 0 else "low"},
                                 "strata_prefix": {"input_items": len(history)}})
            self.assertEqual(code, 200)
            ids, pin = self.last_pin()
            self.assertIsNotNone(pin)
            self.assertEqual(self.tok.decode(ids[pin:pin + 1]), "<|im_start|>")
            pins.append(pin)
        none_pins = pins[0::2]
        low_pins = pins[1::2]
        self.assertEqual(none_pins, sorted(none_pins))
        self.assertEqual(low_pins, sorted(low_pins))
        self.assertGreater(none_pins[-1], none_pins[0])
        self.assertGreater(low_pins[-1], low_pins[0])

        # Simulated batch eviction back to 3 turns.
        small = history[-6:]
        l3_after = {"type": "message", "role": "user", "content": "Live after evict"}
        code, _ = self.post({"model": "m", "instructions": "Sys", "tools": TOOLS,
                             "input": small + [l3_after], "reasoning": {"effort": "low"},
                             "strata_prefix": {"input_items": len(small)}})
        self.assertEqual(code, 200)
        _, small_pin = self.last_pin()
        self.assertIsNotNone(small_pin)
        self.assertLess(small_pin, pins[-1])

    def test_edge_cases_format_shift_malformed_and_no_ephemeral(self):
        # text.format without instructions inserts a system message (+1 shift) and keeps exact prefix cut.
        self.engine.scripts = [self.tok.encode("{\"ok\": true}<|im_end|>", parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        items = [{"role": "user", "content": "Frozen doc"}, {"role": "user", "content": "Live A"}]
        code, _ = self.post({"model": "m", "input": items, "reasoning": {"effort": "none"},
                             "text": {"format": {"type": "json_object"}},
                             "strata_prefix": {"input_items": 1}})
        self.assertEqual(code, 200)
        ids_a, pin_a = self.last_pin()
        code, _ = self.post({"model": "m", "input": [items[0], {"role": "user", "content": "Live B"}],
                             "reasoning": {"effort": "none"},
                             "text": {"format": {"type": "json_object"}},
                             "strata_prefix": {"input_items": 1}})
        self.assertEqual(code, 200)
        ids_b, pin_b = self.last_pin()
        self.assertIsNotNone(pin_a)
        self.assertEqual(pin_a, pin_b)
        self.assertEqual(ids_a[:pin_a], ids_b[:pin_b])
        self.assertIn("Frozen doc", self.tok.decode(ids_a[:pin_a], errors="replace"))
        self.assertNotIn("Live A", self.tok.decode(ids_a[:pin_a], errors="replace"))

        # Cut splitting two merged function_calls of the same assistant turn is logged and ignored (never wrong cut).
        split_items = [
            {"role": "user", "content": "hi"},
            {"type": "function_call", "call_id": "c1", "name": "exec_command", "arguments": "{\"cmd\":\"a\"}"},
            {"type": "function_call", "call_id": "c2", "name": "exec_command", "arguments": "{\"cmd\":\"b\"}"},
            {"type": "function_call_output", "call_id": "c1", "output": "1"},
            {"type": "function_call_output", "call_id": "c2", "output": "2"},
            {"role": "user", "content": "live"},
        ]
        log = io.StringIO()
        code, _ = self.post({"model": "m", "input": split_items, "strata_prefix": {"input_items": 2}}, log=log)
        self.assertEqual(code, 200)
        self.assertIsNone(self.last_pin()[1])
        self.assertIn("ignored", log.getvalue())

        # Out-of-range cut is logged and ignored, never 400.
        log = io.StringIO()
        code, _ = self.post({"model": "m", "input": items, "strata_prefix": {"input_items": 2}}, log=log)
        self.assertEqual(code, 200)
        self.assertIsNone(self.last_pin()[1])
        self.assertIn("ignored", log.getvalue())

        # Malformed strata_prefix specs return HTTP 400 in Responses error shape.
        for bad in ({}, "x", [], {"input_items": -1}, {"input_items": True}, {"messages": 0},
                    {"input_items": 1, "messages": 1}, {"input_items": 1, "prefill_only": True}):
            with self.subTest(bad=bad):
                code, r = self.post({"model": "m", "input": items, "strata_prefix": bad})
                self.assertEqual(code, 400, (bad, r))
                self.assertTrue((r["error"]["param"] or "").startswith("strata_prefix"), (bad, r))

        # cache_control: ephemeral is NOT supported as a prefix cut on /v1/responses.
        code, _ = self.post({"model": "m", "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "doc", "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": "live"},
        ]})
        self.assertEqual(code, 200)
        self.assertIsNone(self.last_pin()[1])

        # Unknown previous_response_id returns 404 previous_response_not_found when prefix store is on,
        # and 400 unsupported_parameter when prefix store is disabled.
        code, r = self.post({"model": "m", "input": items, "previous_response_id": "resp_1",
                             "strata_prefix": {"input_items": 1}})
        self.assertEqual((code, r["error"]["param"], r["error"]["code"]),
                         (404, "previous_response_id", "previous_response_not_found"))
        self.svc.prefix_store.enabled = False
        try:
            code, r = self.post({"model": "m", "input": items, "previous_response_id": "resp_1",
                                 "strata_prefix": {"input_items": 1}})
            self.assertEqual((code, r["error"]["param"], r["error"]["code"]),
                             (400, "previous_response_id", "unsupported_parameter"))
        finally:
            self.svc.prefix_store.enabled = True


class ResponsesPrefixStore(Server):
    """POST /v1/responses strata_prefix + store:true frozen-prefix stateful delta protocol."""

    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self._vision_dir = Path(self._tmp.name)
        self._token_counts: dict[str, int] = {}
        self._encode_calls: dict[str, int] = {}

        outer = self

        class FakeVision:
            def __init__(self):
                self.dir = outer._vision_dir
                self.cache: dict[str, tuple[Path, int]] = {}

            def encode(self, source):
                if source in self.cache:
                    return self.cache[source]
                outer._encode_calls[source] = outer._encode_calls.get(source, 0) + 1
                name = hashlib.sha256(str(source).encode("utf-8")).hexdigest()[:16]
                p = self.dir / f"{name}.sve"
                p.write_bytes(b"rows")
                res = (p, outer._token_counts.get(source, 6))
                self.cache[source] = res
                return res

        self.svc.vision = FakeVision()
        self.recorded: list[tuple[list[int], dict]] = []
        self._reused_next: int | None = None
        orig_generate = self.engine.generate

        def spy_generate(ids, max_new, sampling, cancel, embeddings=None):
            self.recorded.append((list(ids), dict(sampling)))
            emitted = 0
            try:
                for t in orig_generate(ids, max_new, sampling, cancel, embeddings=embeddings):
                    emitted += 1
                    yield t
            finally:
                if self._reused_next is not None:
                    self.engine.last = {
                        **(self.engine.last if isinstance(getattr(self.engine, "last", None), dict) else {}),
                        "prompt_tokens": len(ids), "generated": emitted, "prompt_ms": 1.0, "decode_ms": 1.0,
                        "finish": "stop", "reused": self._reused_next,
                    }

        self.engine.generate = spy_generate

    def tearDown(self):
        super().tearDown()
        self._tmp.cleanup()

    def img_url(self, tag: str, tokens: int) -> str:
        url = f"data:image/png;base64,{base64.b64encode(tag.encode('utf-8')).decode('ascii')}"
        self._token_counts[url] = tokens
        return url

    def last_call(self) -> tuple[list[int], int | None, str]:
        ids, sampling = self.recorded[-1]
        prefix = sampling.get("strata_prefix")
        pin = prefix.get("tokens") if isinstance(prefix, dict) else None
        return ids, pin, self.tok.decode(ids, errors="replace")

    def test_truncation_chain_and_bitwise_equivalence_with_stateless(self):
        # T1: freeze item 0 (ALPHA), keep item 1 (BETA) + output (OK1) out of snapshot.
        self.engine.scripts = [self.tok.encode("OK1<|im_end|>", parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        code1, r1 = self.post({
            "model": "m",
            "store": True,
            "reasoning": {"effort": "none"},
            "input": [
                {"role": "user", "content": "code=ALPHA"},
                {"role": "user", "content": "L3 temp=BETA, say OK1"},
            ],
            "strata_prefix": {"input_items": 1},
        })
        self.assertEqual(code1, 200, r1)
        self.assertTrue(r1["store"])
        self.assertIsNone(r1["previous_response_id"])
        resp_1 = r1["id"]
        ids1, pin1, text1 = self.last_call()
        self.assertIsNotNone(pin1)
        self.assertIn("code=ALPHA", text1)
        self.assertIn("temp=BETA", text1)

        # T2: append GAMMA to frozen prefix + temporary DELTA; must see ALPHA, GAMMA, DELTA and NOT BETA or OK1.
        self._reused_next = pin1
        code2, r2 = self.post({
            "model": "m",
            "store": True,
            "previous_response_id": resp_1,
            "reasoning": {"effort": "none"},
            "input": [
                {"role": "user", "content": "code=GAMMA"},
                {"role": "user", "content": "L3 temp=DELTA, list all codes you see"},
            ],
            "strata_prefix": {"input_items": 1},
        })
        self.assertEqual(code2, 200, r2)
        self.assertTrue(r2["store"])
        self.assertEqual(r2["previous_response_id"], resp_1)
        resp_2 = r2["id"]
        ids2, pin2, text2 = self.last_call()
        self.assertIn("code=ALPHA", text2)
        self.assertIn("code=GAMMA", text2)
        self.assertIn("temp=DELTA", text2)
        self.assertNotIn("temp=BETA", text2)
        self.assertNotIn("OK1", text2)
        self.assertEqual(r2["usage"]["input_tokens"], len(ids2))
        self.assertGreater(r2["usage"]["input_tokens_details"]["cached_tokens"], 0)
        self.assertEqual(r2["usage"]["input_tokens_details"]["cached_tokens"], pin1)

        # Bitwise equivalence with stateless full request.
        code_sl, _ = self.post({
            "model": "m",
            "store": False,
            "reasoning": {"effort": "none"},
            "input": [
                {"role": "user", "content": "code=ALPHA"},
                {"role": "user", "content": "code=GAMMA"},
                {"role": "user", "content": "L3 temp=DELTA, list all codes you see"},
            ],
            "strata_prefix": {"input_items": 2},
        })
        self.assertEqual(code_sl, 200)
        ids_sl, pin_sl, _ = self.last_call()
        self.assertEqual(ids2, ids_sl)
        self.assertEqual(pin2, pin_sl)

        # T3: K=0 (no new frozen items), must see ALPHA and GAMMA, NOT BETA or DELTA; shares frozen_items tuple.
        code3, r3 = self.post({
            "model": "m",
            "store": True,
            "previous_response_id": resp_2,
            "reasoning": {"effort": "none"},
            "input": [{"role": "user", "content": "list all codes"}],
            "strata_prefix": {"input_items": 0},
        })
        self.assertEqual(code3, 200, r3)
        self.assertTrue(r3["store"])
        ids3, pin3, text3 = self.last_call()
        self.assertIn("code=ALPHA", text3)
        self.assertIn("code=GAMMA", text3)
        self.assertIn("list all codes", text3)
        self.assertNotIn("temp=BETA", text3)
        self.assertNotIn("temp=DELTA", text3)
        self.assertEqual(pin3, pin2)
        self.assertEqual(ids3[:pin3], ids2[:pin2])
        snap2 = self.svc.prefix_store.get(resp_2)
        snap3 = self.svc.prefix_store.get(r3["id"])
        self.assertIs(snap3.frozen_items, snap2.frozen_items)

    def test_multimodal_function_call_delta_and_vision_cache_reuse(self):
        img_l3_1 = self.img_url("l3_1024_1", 50)
        img_512 = self.img_url("tool_512", 18)
        img_l3_2 = self.img_url("l3_1024_2", 52)
        img_l3_3 = self.img_url("l3_1024_3", 55)
        pad = self.tok.encode("<|image_pad|>", parse_special=True)[0]

        # T1: freeze instructions + tools only (input_items: 0).
        code1, r1 = self.post({
            "model": "m",
            "store": True,
            "instructions": "L1 system prompt",
            "tools": TOOLS,
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": "Live 1"},
                {"type": "input_image", "image_url": img_l3_1},
            ]}],
            "strata_prefix": {"input_items": 0},
        })
        self.assertEqual(code1, 200, r1)
        self.assertTrue(r1["store"])
        resp_1 = r1["id"]

        # T2: omit instructions + tools (inherited), append reasoning + function_call + function_call_output(512px) + L3.
        delta2_frozen = [
            {"type": "reasoning", "id": "rs_1", "summary": [],
             "content": [{"type": "reasoning_text", "text": "inspect screen"}]},
            {"type": "function_call", "call_id": "c1", "name": "exec_command", "arguments": "{\"cmd\":\"snap\"}"},
            {"type": "function_call_output", "call_id": "c1", "output": [
                {"type": "input_text", "text": "captured"},
                {"type": "input_image", "image_url": img_512},
            ]},
        ]
        l3_2 = {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "Live 2"},
            {"type": "input_image", "image_url": img_l3_2},
        ]}
        code2, r2 = self.post({
            "model": "m",
            "store": True,
            "previous_response_id": resp_1,
            "input": delta2_frozen + [l3_2],
            "strata_prefix": {"input_items": 3},
        })
        self.assertEqual(code2, 200, r2)
        self.assertTrue(r2["store"])
        resp_2 = r2["id"]
        ids2, pin2, text2 = self.last_call()
        self.assertEqual(ids2[:pin2].count(pad), 18)
        self.assertEqual(ids2[pin2:].count(pad), 52)
        self.assertNotIn("Live 1", text2)
        self.assertEqual(self._encode_calls[img_512], 1)

        # T3: reuse resp_2 with only new L3; img_512 is still in frozen prefix, NOT re-encoded, bitwise identical to stateless.
        l3_3 = {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "Live 3"},
            {"type": "input_image", "image_url": img_l3_3},
        ]}
        code3, r3 = self.post({
            "model": "m",
            "store": True,
            "previous_response_id": resp_2,
            "input": [l3_3],
            "strata_prefix": {"input_items": 0},
        })
        self.assertEqual(code3, 200, r3)
        self.assertTrue(r3["store"])
        ids3, pin3, text3 = self.last_call()
        self.assertEqual(pin3, pin2)
        self.assertEqual(ids3[:pin3], ids2[:pin2])
        self.assertEqual(ids3[:pin3].count(pad), 18)
        self.assertEqual(ids3[pin3:].count(pad), 55)
        self.assertNotIn("Live 2", text3)
        self.assertEqual(self._encode_calls[img_512], 1)

        # Direct bitwise check against stateless full request.
        code_sl, _ = self.post({
            "model": "m",
            "store": False,
            "instructions": "L1 system prompt",
            "tools": TOOLS,
            "input": delta2_frozen + [l3_3],
            "strata_prefix": {"input_items": 3},
        })
        self.assertEqual(code_sl, 200)
        ids_sl, pin_sl, _ = self.last_call()
        self.assertEqual(ids3, ids_sl)
        self.assertEqual(pin3, pin_sl)

    def test_dual_thinking_effort_switch_and_readonly_branch(self):
        self.engine.scripts = [self.tok.encode("Ack.<|im_end|>", parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        code1, r1 = self.post({
            "model": "m",
            "store": True,
            "instructions": "Dual thinking sys",
            "tools": TOOLS,
            "reasoning": {"effort": "low"},
            "input": [
                {"role": "user", "content": "History item 1"},
                {"role": "user", "content": "Temp L3 root"},
            ],
            "strata_prefix": {"input_items": 1},
        })
        self.assertEqual(code1, 200, r1)
        resp_1 = r1["id"]
        self.assertEqual(len(self.svc.prefix_store), 1)

        # Read-only branch (store: false, omits strata_prefix -> K=0) with effort=none.
        code_fast, r_fast = self.post({
            "model": "m",
            "store": False,
            "previous_response_id": resp_1,
            "reasoning": {"effort": "none"},
            "input": "Fast lane probe",
        })
        self.assertEqual(code_fast, 200, r_fast)
        self.assertFalse(r_fast["store"])
        self.assertEqual(r_fast["previous_response_id"], resp_1)
        _, pin_fast, text_fast = self.last_call()
        self.assertIsNotNone(pin_fast)
        self.assertIn("<think>\n\n</think>", text_fast)
        self.assertIn("History item 1", text_fast)
        self.assertNotIn("Temp L3 root", text_fast)
        self.assertEqual(len(self.svc.prefix_store), 1)       # read-only branch did not add an entry

        # Slow lane branch with effort=low from the exact same resp_1.
        code_slow, r_slow = self.post({
            "model": "m",
            "store": True,
            "previous_response_id": resp_1,
            "reasoning": {"effort": "low"},
            "input": [
                {"role": "user", "content": "Slow lane delta"},
                {"role": "user", "content": "Slow lane L3"},
            ],
            "strata_prefix": {"input_items": 1},
        })
        self.assertEqual(code_slow, 200, r_slow)
        self.assertTrue(r_slow["store"])
        _, pin_slow, text_slow = self.last_call()
        self.assertIsNotNone(pin_slow)
        self.assertNotIn("<think>\n\n</think>", text_slow)
        self.assertIn("History item 1", text_slow)
        self.assertNotIn("Fast lane probe", text_slow)
        self.assertEqual(len(self.svc.prefix_store), 2)

    def test_stream_prewarm_incomplete_commits_and_failed_does_not_commit(self):
        # Streaming normal completion: response.created and response.completed both report store: true.
        code1, ev1 = self.post({
            "model": "m",
            "stream": True,
            "store": True,
            "input": [{"role": "user", "content": "Frozen stream"}, {"role": "user", "content": "L3 stream"}],
            "strata_prefix": {"input_items": 1},
        })
        self.assertEqual(code1, 200)
        created1 = next(e["response"] for e in ev1 if e["type"] == "response.created")
        done1 = ev1[-1]["response"]
        self.assertEqual(ev1[-1]["type"], "response.completed")
        self.assertTrue(created1["store"])
        self.assertTrue(done1["store"])
        self.assertEqual(created1["id"], done1["id"])
        self.assertIsNotNone(self.svc.prefix_store.get(done1["id"]))

        # Streaming prewarm (max_output_tokens=1 -> response.incomplete): commits snapshot & usable on next turn.
        self.engine.scripts = [self.tok.encode("one two three four<|im_end|>", parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        code_pw, ev_pw = self.post({
            "model": "m",
            "stream": True,
            "store": True,
            "max_output_tokens": 1,
            "reasoning": {"effort": "none"},
            "input": [{"role": "user", "content": "Prewarm frozen"}, {"role": "user", "content": "Prewarm tail"}],
            "strata_prefix": {"input_items": 1},
        })
        self.assertEqual(code_pw, 200)
        created_pw = next(e["response"] for e in ev_pw if e["type"] == "response.created")
        done_pw = ev_pw[-1]["response"]
        self.assertEqual(ev_pw[-1]["type"], "response.incomplete")
        self.assertTrue(created_pw["store"])
        self.assertTrue(done_pw["store"])
        self.assertEqual(created_pw["id"], done_pw["id"])

        code_next, r_next = self.post({
            "model": "m",
            "store": True,
            "previous_response_id": done_pw["id"],
            "reasoning": {"effort": "none"},
            "input": [{"role": "user", "content": "Foreground live"}],
            "strata_prefix": {"input_items": 0},
        })
        self.assertEqual(code_next, 200, r_next)
        _, _, text_next = self.last_call()
        self.assertIn("Prewarm frozen", text_next)
        self.assertNotIn("Prewarm tail", text_next)

        # Failed structured output must NOT commit a snapshot.
        before_count = len(self.svc.prefix_store)
        self.engine.scripts = [self.tok.encode("not valid json<|im_end|>", parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        code_fail, r_fail = self.post({
            "model": "m",
            "store": True,
            "reasoning": {"effort": "none"},
            "text": {"format": {"type": "json_object"}},
            "input": [{"role": "user", "content": "Broken frozen"}, {"role": "user", "content": "Broken L3"}],
            "strata_prefix": {"input_items": 1},
        })
        self.assertEqual((code_fail, r_fail["error"]["code"]), (502, "structured_output_failed"))
        self.assertEqual(len(self.svc.prefix_store), before_count)

    def test_miss_eviction_ttl_unload_disabled_and_consistency_errors(self):
        # 1. Backward compatibility: store: true without strata_prefix (or non-item cut) -> store: false.
        code, r = self.post({"model": "m", "store": True, "input": "hi"})
        self.assertEqual((code, r["store"]), (200, False))
        code, r = self.post({"model": "m", "store": True,
                             "input": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
                             "strata_prefix": {"tokens": 3}})
        self.assertEqual((code, r["store"]), (200, False))
        self.assertEqual(len(self.svc.prefix_store), 0)

        # 2. Root snapshot with instructions + tools.
        code1, r1 = self.post({
            "model": "m",
            "store": True,
            "instructions": "Sys A",
            "tools": TOOLS,
            "input": [{"role": "user", "content": "F1"}, {"role": "user", "content": "L3"}],
            "strata_prefix": {"input_items": 1},
        })
        self.assertEqual((code1, r1["store"]), (200, True))
        resp_1 = r1["id"]

        # Matching explicit instructions & tools are accepted.
        code_ok, r_ok = self.post({
            "model": "m",
            "store": False,
            "previous_response_id": resp_1,
            "instructions": "Sys A",
            "tools": TOOLS,
            "input": [{"role": "user", "content": "L3 again"}],
            "strata_prefix": {"input_items": 0},
        })
        self.assertEqual(code_ok, 200, r_ok)

        # Mismatched instructions or tools -> HTTP 400.
        for bad_patch, param in (
            ({"instructions": "Sys B"}, "instructions"),
            ({"instructions": ""}, "instructions"),
            ({"tools": []}, "tools"),
            ({"tools": OTHER_TOOLS}, "tools"),
        ):
            with self.subTest(bad_patch=bad_patch):
                code, r = self.post({
                    "model": "m",
                    "store": True,
                    "previous_response_id": resp_1,
                    "input": [{"role": "user", "content": "x"}],
                    "strata_prefix": {"input_items": 0},
                    **bad_patch,
                })
                self.assertEqual((code, r["error"]["param"]), (400, param))

        # Invalid delta strata_prefix (missing when store=true, out of range, non-item, or splitting merged turn) -> 400.
        split_delta = [
            {"type": "function_call", "call_id": "c1", "name": "exec_command", "arguments": "{\"cmd\":\"a\"}"},
            {"type": "function_call", "call_id": "c2", "name": "exec_command", "arguments": "{\"cmd\":\"b\"}"},
            {"type": "function_call_output", "call_id": "c1", "output": "1"},
            {"type": "function_call_output", "call_id": "c2", "output": "2"},
            {"role": "user", "content": "live"},
        ]
        for body in (
            {"model": "m", "store": True, "previous_response_id": resp_1, "input": [{"role": "user", "content": "x"}]},
            {"model": "m", "store": True, "previous_response_id": resp_1, "input": [{"role": "user", "content": "x"}],
             "strata_prefix": {"input_items": 1}},
            {"model": "m", "store": True, "previous_response_id": resp_1, "input": [{"role": "user", "content": "x"}],
             "strata_prefix": {"tokens": 5}},
            {"model": "m", "store": True, "previous_response_id": resp_1, "input": split_delta,
             "strata_prefix": {"input_items": 1}},
        ):
            with self.subTest(body=body):
                code, r = self.post(body)
                self.assertEqual(code, 400, (body, r))
                self.assertTrue((r["error"]["param"] or "").startswith("strata_prefix"), (body, r))

        # 3. Unknown previous_response_id -> 404 previous_response_not_found.
        code, r = self.post({"model": "m", "input": "x", "previous_response_id": "resp_missing"})
        self.assertEqual((code, r["error"]["code"]), (404, "previous_response_not_found"))

        # 4. LRU eviction & TTL expiration & unload clear -> 404 previous_response_not_found.
        now = [1000.0]
        self.svc.prefix_store = responses.PrefixSnapshotStore(
            enabled=True, max_entries=2, max_bytes=1024 * 1024, ttl_s=60.0, clock=lambda: now[0]
        )
        ids_created = []
        for idx in range(3):
            code, r = self.post({
                "model": "m",
                "store": True,
                "input": [{"role": "user", "content": f"root-{idx}"}, {"role": "user", "content": "tail"}],
                "strata_prefix": {"input_items": 1},
            })
            self.assertEqual((code, r["store"]), (200, True))
            ids_created.append(r["id"])
        # Oldest (root-0) was evicted by max_entries=2.
        code, r = self.post({"model": "m", "input": "x", "previous_response_id": ids_created[0]})
        self.assertEqual((code, r["error"]["code"]), (404, "previous_response_not_found"))
        # root-2 still hits before TTL.
        code, _ = self.post({"model": "m", "store": False, "input": "x", "previous_response_id": ids_created[2]})
        self.assertEqual(code, 200)
        # Advance clock past TTL -> expires to 404.
        now[0] += 61.0
        code, r = self.post({"model": "m", "input": "x", "previous_response_id": ids_created[2]})
        self.assertEqual((code, r["error"]["code"]), (404, "previous_response_not_found"))
        self.assertEqual(self.svc.prefix_store.total_bytes, 0)

        # Unload / _clear_prompt_caches clears store.
        code, r = self.post({
            "model": "m",
            "store": True,
            "input": [{"role": "user", "content": "before-unload"}, {"role": "user", "content": "tail"}],
            "strata_prefix": {"input_items": 1},
        })
        self.assertEqual((code, r["store"]), (200, True))
        self.svc._clear_prompt_caches()
        code, r = self.post({"model": "m", "input": "x", "previous_response_id": r["id"]})
        self.assertEqual((code, r["error"]["code"]), (404, "previous_response_not_found"))

        # 5. Store disabled -> previous_response_id returns 400 unsupported_parameter; root store=true -> store: false.
        self.svc.prefix_store.enabled = False
        code, r = self.post({
            "model": "m",
            "store": True,
            "input": [{"role": "user", "content": "disabled"}, {"role": "user", "content": "tail"}],
            "strata_prefix": {"input_items": 1},
        })
        self.assertEqual((code, r["store"]), (200, False))
        code, r = self.post({"model": "m", "input": "x", "previous_response_id": "resp_any"})
        self.assertEqual((code, r["error"]["code"]), (400, "unsupported_parameter"))

    def test_store_deduplicated_bytes_and_max_bytes_eviction(self):
        store = responses.PrefixSnapshotStore(enabled=True, max_entries=16, max_bytes=3000, ttl_s=60.0)
        shared_item = {"role": "user", "content": "A" * 1000}
        snap1 = responses.PrefixSnapshot("resp_1", "m", "Sys", (), (shared_item,), store.now())
        self.assertTrue(store.put(snap1))
        bytes_after_1 = store.total_bytes
        self.assertGreater(bytes_after_1, 1000)
        # Child snapshot sharing `shared_item` and adding a small item does NOT double-count `shared_item`.
        small_item = {"role": "user", "content": "B" * 100}
        snap2 = responses.PrefixSnapshot("resp_2", "m", snap1.instructions, snap1.tools,
                                         snap1.frozen_items + (small_item,), store.now())
        self.assertTrue(store.put(snap2, keep_id="resp_1"))
        self.assertLess(store.total_bytes - bytes_after_1, 500)
        # Unrelated large snapshot forces eviction of oldest (resp_1), while keeping resp_2 if within cap.
        other_item = {"role": "user", "content": "C" * 1500}
        snap3 = responses.PrefixSnapshot("resp_3", "m", "Sys2", (), (other_item,), store.now())
        self.assertTrue(store.put(snap3))
        self.assertLessEqual(store.total_bytes, 3000)
        # Single snapshot larger than max_bytes is rejected cleanly without corrupting store.
        huge = responses.PrefixSnapshot("resp_huge", "m", None, (), ({"role": "user", "content": "Z" * 5000},), store.now())
        self.assertFalse(store.can_fit(huge))
        self.assertFalse(store.put(huge))
        self.assertIsNone(store.get("resp_huge"))
        store.clear()
        self.assertEqual(store.total_bytes, 0)

    def test_prefix_snapshot_skips_redecoding_frozen_images_across_delta_turns(self):
        from types import SimpleNamespace
        from unittest import mock
        from serve import server

        # Replace FakeVision with a real Vision instance backed by an in-memory ENC pipe.
        v = server.Vision.__new__(server.Vision)
        v.dir, v.lock, v.cache, v.cache_batches = self._vision_dir, threading.RLock(), {}, 0
        v.cache_max = 64
        v.stopped = False
        v.elastic = False
        enc_calls = []

        class Pipe:
            def __init__(self):
                self.ans = ""

            def write(self, line):
                _, image, out = line.split()
                enc_calls.append(image)
                (v.dir / out).write_bytes(b"sve")
                self.ans = "OK 4 2 2 0\n"

            def flush(self):
                pass

            def readline(self):
                return self.ans

        pipe = Pipe()
        v.proc = SimpleNamespace(stdin=pipe, stdout=pipe, poll=lambda: None)
        self.svc.vision = v
        self.engine.info = {"sve_list": 1}

        def png_data_url(tag: int) -> str:
            raw = b"\x89PNG\r\n\x1a\n" + tag.to_bytes(4, "big")
            return f"data:image/png;base64,{base64.b64encode(raw).decode('ascii')}"

        f0, f1, f2 = png_data_url(0), png_data_url(1), png_data_url(2)
        live1, live2, live3 = png_data_url(10), png_data_url(11), png_data_url(12)

        load_calls = []
        real_load = server.Vision.load

        def spy_load(src):
            load_calls.append(src)
            return real_load(src)

        with mock.patch.object(v, "load", side_effect=spy_load):
            # Turn 1: freeze 3 L2 images + 1 trailing LIVE image.
            code, r1 = self.post({
                "model": "m",
                "instructions": "Sys",
                "store": True,
                "strata_prefix": {"input_items": 2},
                "input": [
                    {"role": "user", "content": [{"type": "input_text", "text": "L2-A"},
                                                 {"type": "input_image", "image_url": f0},
                                                 {"type": "input_image", "image_url": f1}]},
                    {"role": "user", "content": [{"type": "input_text", "text": "L2-B"},
                                                 {"type": "input_image", "image_url": f2}]},
                    {"role": "user", "content": [{"type": "input_text", "text": "LIVE-1"},
                                                 {"type": "input_image", "image_url": live1}]},
                ],
            })
            self.assertEqual((code, r1["store"]), (200, True))
            self.assertEqual(len(load_calls), 4)
            self.assertEqual(len(enc_calls), 4)

            # Turn 2: delta with previous_response_id + 1 new LIVE image -> 0 loads for the 3 frozen images!
            load_calls.clear()
            code, r2 = self.post({
                "model": "m",
                "store": True,
                "previous_response_id": r1["id"],
                "strata_prefix": {"input_items": 0},
                "input": [
                    {"role": "user", "content": [{"type": "input_text", "text": "LIVE-2"},
                                                 {"type": "input_image", "image_url": live2}]},
                ],
            })
            self.assertEqual((code, r2["store"]), (200, True))
            self.assertEqual(load_calls, [live2], "frozen parent images must not be base64-decoded again")
            self.assertEqual(len(enc_calls), 5)

            # Turn 3: chain from Turn 2, still 0 loads for the 3 frozen images.
            load_calls.clear()
            code, r3 = self.post({
                "model": "m",
                "store": False,
                "previous_response_id": r2["id"],
                "input": [
                    {"role": "user", "content": [{"type": "input_text", "text": "LIVE-3"},
                                                 {"type": "input_image", "image_url": live3}]},
                ],
            })
            self.assertEqual(code, 200)
            self.assertEqual(load_calls, [live3])
            self.assertEqual(len(enc_calls), 6)


class LiveResponsesV1(Server):
    """Live Responses Extension v1 (`prompt_cache`, `kv_compression`, `GET /v1/capabilities`)."""

    def test_capabilities_endpoint_and_headers(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request("GET", "/v1/capabilities")
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.getheader("X-Live-Responses-Spec"), "1")
            self.assertEqual(body["spec"], "live-responses/v1")
            self.assertEqual(body["endpoint"], "/v1/responses")
            self.assertTrue(body["capabilities"]["prefix_only_store"])
            self.assertTrue(body["capabilities"]["prefix_boundary_hint"])
            self.assertTrue(body["capabilities"]["request_gzip"])
            self.assertTrue(body["capabilities"]["kv_compression"])
            self.assertTrue(body["capabilities"]["omit_inherited_preamble"])
            self.assertEqual(body["backend"]["engine"], "strata")
            self.assertEqual(body["recommended_context"]["eviction_mode"], "engine_managed")
        finally:
            conn.close()

    def test_prompt_cache_root_delta_and_store_scope(self):
        # Turn 1: canonical prompt_cache with store_scope=prefix_only
        code, r1 = self.post({
            "model": "m",
            "store": True,
            "instructions": "System L1",
            "input": [
                {"role": "user", "content": "Frozen turn 1"},
                {"role": "user", "content": "Volatile L3-1"},
            ],
            "prompt_cache": {
                "key": "sess-v1",
                "prefix_items": 1,
                "store_scope": "prefix_only",
            },
        })
        self.assertEqual((code, r1["store"]), (200, True))
        self.assertEqual(r1["prompt_cache_status"]["store_scope"], "prefix_only")
        self.assertEqual(r1["prompt_cache_status"]["stored_prefix_items"], 1)
        self.assertEqual(r1["prompt_cache_status"]["inherited_items"], 0)

        # Turn 2: delta omitting instructions, inheriting from Turn 1
        code, r2 = self.post({
            "model": "m",
            "store": True,
            "previous_response_id": r1["id"],
            "input": [
                {"role": "user", "content": "Frozen turn 2"},
                {"role": "user", "content": "Volatile L3-2"},
            ],
            "prompt_cache": {
                "prefix_items": 1,
                "store_scope": "prefix_only",
            },
        })
        self.assertEqual((code, r2["store"]), (200, True))
        self.assertEqual(r2["previous_response_id"], r1["id"])
        self.assertEqual(r2["prompt_cache_status"]["inherited_items"], 1)
        self.assertEqual(r2["prompt_cache_status"]["stored_prefix_items"], 2)

        # store_scope="full" on root does NOT create a prefix_only snapshot
        code, r_full = self.post({
            "model": "m",
            "store": True,
            "instructions": "System L1",
            "input": [
                {"role": "user", "content": "Frozen"},
                {"role": "user", "content": "Live"},
            ],
            "prompt_cache": {"prefix_items": 1, "store_scope": "full"},
        })
        self.assertEqual((code, r_full["store"]), (200, False))

        # store_scope="full" rejected when chaining with store=true
        code, r_bad = self.post({
            "model": "m",
            "store": True,
            "previous_response_id": r1["id"],
            "input": [{"role": "user", "content": "Live"}],
            "prompt_cache": {"prefix_items": 0, "store_scope": "full"},
        })
        self.assertEqual(code, 400)
        self.assertEqual(r_bad["error"]["param"], "prompt_cache.store_scope")


if __name__ == "__main__":
    unittest.main()
