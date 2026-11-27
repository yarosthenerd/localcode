"""Run: python3 -m unittest discover tests   (no model needed; a fake server stands in)."""
import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import localcode as lc  # noqa: E402


class Fake(BaseHTTPRequestHandler):
    """OpenAI-compatible server that replays a script of (delta, finish_reason)."""
    def log_message(self, *a):
        pass

    def send(self, code, body):
        self.send_response(code)
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self):
        if self.path.endswith("/models"):
            return self.send(200, json.dumps({"data": [{"id": self.server.model, "context_length": 262144}]}))
        self.send(404, "")

    def do_POST(self):
        srv = self.server
        srv.seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        step = srv.script.pop(0) if srv.script else ({"content": "done"}, "stop")
        if step == "drop":
            return self.send(200, 'data: {"choices": []}\n\n')  # no [DONE]
        if step == "overflow":
            return self.send(400, json.dumps({"error": {"message": "request exceeds the context window"}}))
        delta, why = step
        self.send(200, "data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": why}]}) + "\n\ndata: [DONE]\n\n")


def start(model="fake"):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    srv.model, srv.script, srv.seen = model, [], []
    srv.url = f"http://127.0.0.1:{srv.server_port}/v1"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def tool_call(name, args, why="tool_calls"):
    return {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": name, "arguments": args}}]}, why


def say(text, why="stop"):
    return {"content": text}, why


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.srv = start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.out = io.StringIO()
        for patch in (contextlib.redirect_stdout(self.out), mock.patch.object(lc.time, "sleep"),
                      mock.patch.object(lc, "SESSION_DIR", os.path.join(self.dir, "sessions"))):
            patch.__enter__()
            self.addCleanup(patch.__exit__, None, None, None)

    def agent(self, ctx=None):
        a = lc.Agent(lc.Backend.detect(self.srv.url), "fake", argparse.Namespace(
            yolo=True, prompt="x", ctx=ctx, no_think=False, fallbacks=[], temperature=0.3))
        a.tools.cwd = self.dir
        return a

    def run_turn(self, *script, text="go"):
        self.srv.script[:], self.srv.seen[:] = script, []
        a = self.agent()
        a.turn(text)
        return a

    @staticmethod
    def tool_results(a):
        return [m["content"] for m in a.messages if m["role"] == "tool"]


class ToolCalls(Base):
    def test_broken_arguments_stay_out_of_history(self):
        a = self.run_turn(tool_call("read_file", '{"path": "x'))
        self.assertIn("not valid JSON", self.tool_results(a)[0])
        sent = [c["function"]["arguments"] for m in self.srv.seen[1]["messages"] for c in m.get("tool_calls", [])]
        self.assertEqual(sent, ["{}"])
        self.assertEqual(self.srv.seen[0]["temperature"], 0.3)

    def test_cut_off_call_is_not_run(self):
        a = self.run_turn(tool_call("bash", '{"command": "touch ran"}', "length"))
        self.assertIn("NOT executed", self.tool_results(a)[0])
        self.assertFalse(os.path.exists(os.path.join(self.dir, "ran")))

    def test_retries_are_limited(self):
        self.run_turn(*[say("<tool_call>{oops")] * 9)
        self.assertEqual(len(self.srv.seen), 1 + lc.MAX_NUDGES)

    def test_quoted_examples_are_not_run(self):
        call = '<tool_call>{"name": "bash", "arguments": {"command": "touch ran"}}</tool_call>'
        for reply in (f"Like this:\n```\n{call}\n```\nDo not run it.", f"Like this: `{call}`",
                      f"Example:\n{call}\nDo not run it.", "The `<tool_call>` tag wraps `<function=name>` calls."):
            a = self.run_turn(say(reply))
            self.assertEqual((self.tool_results(a), len(self.srv.seen)), ([], 1), reply)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "ran")))

    def test_fenced_call_at_the_end_asks_again(self):
        self.run_turn(say('Running it:\n```\n<tool_call>{"name": "bash", "arguments": {}}</tool_call>\n```'))
        self.assertEqual(self.srv.seen[1]["messages"][-1]["content"], lc.BAD_CALL_TEXT)

    def test_real_text_calls_still_run(self):
        for reply in ('Sure.\n<tool_call>\n{"name": "bash", "arguments": {"command": "echo ok"}}\n</tool_call>',
                      '<tool_call>\n<function=bash>\n<parameter=command>echo ok</parameter>\n</function>\n</tool_call>',
                      '<lc_tool>{"name": "bash", "arguments": {"command": "echo ok"}}'):
            a = self.run_turn(say(reply))
            self.assertEqual(self.tool_results(a), ["ok"], reply)


class Files(Base):
    def write(self, data):
        p = os.path.join(self.dir, "f.txt")
        with open(p, "wb") as f:
            f.write(data)
        return p

    def read(self, p):
        with open(p, "rb") as f:
            return f.read()

    def test_crlf_is_kept(self):
        t = lc.Tools()
        p = self.write(b"one\r\ntwo\r\n")
        t.t_edit_file(p, "one\ntwo", "1\n2")
        self.assertEqual(self.read(p), b"1\r\n2\r\n")
        t.t_write_file(p, "a\nb\n")
        self.assertEqual(self.read(p), b"a\r\nb\r\n")

    def test_lf_and_mixed_endings_are_untouched(self):
        for before, after in ((b"one\ntwo\n", b"one\n2\n"), (b"one\r\ntwo\nx\r\n", b"one\r\n2\nx\r\n")):
            p = self.write(before)
            lc.Tools().t_edit_file(p, "two", "2")
            self.assertEqual(self.read(p), after)


class Servers(Base):
    def test_named_model_picks_the_server_that_has_it(self):
        other = start("my-abliterated")
        self.addCleanup(other.server_close)
        self.addCleanup(other.shutdown)
        with mock.patch.object(lc, "CANDIDATE_SERVERS", [self.srv.url, other.url]):
            backend, name = lc.connect(None, None, "abliterated", {})
            self.assertEqual((backend.base, name), (other.url, "my-abliterated"))
            backend, _ = lc.connect(None, None, None, {"server": other.url})
            self.assertEqual(backend.base, other.url)
            with self.assertRaises(lc.BackendError):
                lc.connect(None, None, "nope", {})

    def test_dropped_stream_is_retried(self):
        a = self.run_turn("drop", say("recovered"))
        self.assertEqual(a.messages[-1]["content"], "recovered")

    def test_context_overflow_compacts_and_retries(self):
        a = self.run_turn("overflow", say("recovered"))
        self.assertEqual(a.messages[-1]["content"], "recovered")


def step(i, result, name="bash", args=None):
    return [{"role": "assistant", "content": "", "tool_calls": [{"id": str(i), "name": name, "args": args or {"command": "x"}}]},
            {"role": "tool", "id": str(i), "name": name, "content": result}]


class LongSessions(Base):
    def long_chat(self, steps=40):
        a = self.agent(ctx=8000)
        a.messages = [{"role": "user", "content": "THE ORIGINAL TASK"}]
        a.messages += step(0, "ok", "write_file", {"path": "made.py", "content": "z" * 5000})
        for i in range(1, steps):
            a.messages += step(i, "y" * 2000)
        return a

    def assert_valid(self, a):
        self.assertLess(a.estimate_tokens(), a.num_ctx * lc.COMPACT_AT)
        ids = set()
        for m in a.messages:
            ids |= {c["id"] for c in m.get("tool_calls") or []}
            if m["role"] == "tool":
                self.assertIn(m["id"], ids, "tool result without its call")

    def test_one_long_turn_is_summarised_and_keeps_the_task(self):
        a = self.long_chat()
        self.srv.script[:] = [say("NOTES FROM MODEL")]
        a.compact()
        self.assert_valid(a)
        for expected in ("THE ORIGINAL TASK", "made.py", "NOTES FROM MODEL"):
            self.assertIn(expected, a.messages[0]["content"])

    def test_task_survives_repeated_compaction_and_failed_summaries(self):
        a = self.long_chat()
        for round_ in range(3):
            a.messages.append({"role": "user", "content": "(empty reply)", "auto": True})
            for i in range(30):
                a.messages += step(f"{round_}-{i}", "y" * 2000)
            self.srv.script[:] = ["overflow"]  # the summary request itself fails
            a.compact()
            self.assert_valid(a)
        self.assertIn("THE ORIGINAL TASK", a.messages[0]["content"])
        self.assertEqual(a.messages[0]["requests"], ["THE ORIGINAL TASK"])
        self.assertIn("made.py", a.messages[0]["files"])

    def test_huge_last_results_are_trimmed(self):
        a = self.agent(ctx=8000)
        a.messages = [{"role": "user", "content": "task"}] + step(1, "y" * 40000)
        a.compact()
        self.assert_valid(a)

    def test_save_and_resume(self):
        a = self.agent()
        a.use_session(self.dir)
        a.messages = [{"role": "user", "content": "first chat"}] + step(1, "ok")[:1]  # killed mid-tool
        a.save_session()
        self.assertEqual(os.stat(a.session).st_mode & 0o777, 0o600)
        b = self.agent()
        b.use_session(self.dir)
        self.assertEqual(b.resume_session(), 3)
        self.assertEqual(b.messages[-1]["role"], "tool")

        c = self.agent()  # a new chat must not destroy the saved one
        c.use_session(self.dir)
        c.messages = [{"role": "user", "content": "second chat"}]
        c.save_session()
        self.assertGreater(c.resume_session(), 0)
        self.assertEqual(c.messages[0]["content"], "first chat")


if __name__ == "__main__":
    unittest.main()
