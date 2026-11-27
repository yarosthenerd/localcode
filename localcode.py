#!/usr/bin/env python3
"""localcode - a small Claude-Code-style coding agent for local models.

Zero config: finds Ollama (or any OpenAI-compatible server like LM Studio,
llama.cpp, vLLM) on localhost, picks a model, and gives it file + shell tools.
Standard library only.
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.client import HTTPException

try:
    import readline
except ImportError:  # pragma: no cover
    readline = None

CONFIG_DIR = os.path.expanduser("~/.config/localcode")
STATE_FILE = os.path.join(CONFIG_DIR, "state.json")
HISTORY_FILE = os.path.join(CONFIG_DIR, "history")
SESSION_DIR = os.path.join(CONFIG_DIR, "sessions")

DEFAULT_CTX = 32768
MAGNITUDE_CTX = 131072
DEFAULT_TEMPERATURE = 0.3  # low: fewer malformed tool calls
MAX_STEPS = 200
COMPACT_AT, COMPACT_TO = 0.75, 0.5  # compact when this full, down to this (the gap protects the prompt cache)
MAX_TOOL_OUTPUT = 12000
MAX_OUTPUT_TOKENS = 16384  # stops a looping model from generating forever
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".next", "dist", "build", ".cache", ".mypy_cache", ".pytest_cache", "target"}

CANDIDATE_SERVERS = [
    "http://localhost:11434",      # Ollama
    "http://localhost:10100/inference/v1",  # Magnitude
    "http://localhost:1234/v1",    # LM Studio
    "http://localhost:8080/v1",    # llama.cpp server
    "http://localhost:8000/v1",    # vLLM
    "http://localhost:5000/v1",    # text-generation-webui
    "http://localhost:8008/v1",    # vLLM (alternative port)
    "http://localhost:3000/v1",    # Custom server
]

# ---------------------------------------------------------------- terminal

TTY = sys.stdout.isatty()


def color(code, s):
    return f"\033[{code}m{s}\033[0m" if TTY else s


def dim(s): return color("2", s)
def bold(s): return color("1", s)
def red(s): return color("31", s)
def green(s): return color("32", s)
def yellow(s): return color("33", s)
def cyan(s): return color("36", s)
def magenta(s): return color("35", s)


def out(s="", end="\n"):
    sys.stdout.write(s + end)
    sys.stdout.flush()


def short(s, n=100):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"


ANSI_RE = re.compile(r"\033\[[0-9;]*m")


class Markdown:
    """Line-buffered Markdown -> ANSI for streamed replies: headings, emphasis, inline/fenced code,
    lists, quotes, rules, links and aligned tables. Passes text through untouched when not a TTY."""

    def __init__(self):
        self.buf = ""
        self.in_code = False
        self.table = []

    def feed(self, s):
        if not TTY:
            return s
        self.buf += s
        *lines, self.buf = self.buf.split("\n")
        return "".join(self._line(l) for l in lines)

    def flush(self):
        if not TTY:
            return ""
        rest = self._line(self.buf) if self.buf else ""
        self.buf = ""
        return rest + self._end_table()

    @staticmethod
    def inline(s):
        parts = re.split(r"(`[^`]+`)", s)
        for i, p in enumerate(parts):
            if i % 2:
                parts[i] = color("36", p[1:-1])
                continue
            p = re.sub(r"\[([^\]]+)\]\((\S+?)\)", lambda m: m[1] + dim(f" ({m[2]})"), p)
            p = re.sub(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", lambda m: color("1", m[2]), p)
            p = re.sub(r"(?<![\w*])([*_])(?=\S)(.+?)(?<=\S)\1(?![\w*])", lambda m: color("3", m[2]), p)
            parts[i] = re.sub(r"~~(.+?)~~", lambda m: color("9", m[1]), p)
        return "".join(parts)

    def _end_table(self):
        rows, self.table = self.table, []
        if not rows:
            return ""
        rows = [[self.inline(c.strip()) for c in r.strip().strip("|").split("|")] for r in rows
                if not re.fullmatch(r"\s*\|?[\s:|-]+\|?\s*", r)]
        n = max(len(r) for r in rows)
        rows = [r + [""] * (n - len(r)) for r in rows]
        width = [max(len(ANSI_RE.sub("", r[i])) for r in rows) for i in range(n)]
        cell = lambda c, i: c + " " * (width[i] - len(ANSI_RE.sub("", c)))
        line = lambda r: "  " + dim("│ ").join(cell(c, i) + " " for i, c in enumerate(r)) + "\n"
        rule = "  " + dim("┼".join("─" * (w + 1) + ("─" if i else "") for i, w in enumerate(width))) + "\n"
        return line([color("1", ANSI_RE.sub("", c)) for c in rows[0]]) + rule + "".join(line(r) for r in rows[1:])

    def _line(self, l):
        if re.match(r"\s*(```|~~~)", l):
            self.in_code = not self.in_code
            lang = l.strip().strip("`~")
            return self._end_table() + (dim(f"  ┌ {lang}") + "\n" if self.in_code and lang else "")
        if self.in_code:
            return "  " + dim("│ ") + color("36", l) + "\n"
        if l.lstrip().startswith("|"):
            self.table.append(l)
            return ""
        pre = self._end_table()
        if m := re.match(r"(#{1,6})\s+(.*)", l):
            h = ANSI_RE.sub("", self.inline(m[2]))
            return pre + (color("1;4", h) if len(m[1]) <= 2 else color("1", h)) + "\n"
        if re.fullmatch(r"\s*([-*_])(\s*\1){2,}\s*", l):
            return pre + dim("─" * min(60, shutil.get_terminal_size().columns)) + "\n"
        if m := re.match(r"(\s*)>\s?(.*)", l):
            return pre + m[1] + dim("│ ") + self.inline(m[2]) + "\n"
        if m := re.match(r"(\s*)[-*+]\s+(?:\[([ xX])\]\s+)?(.*)", l):
            box = "" if m[2] is None else ("☑ " if m[2] in "xX" else "☐ ")
            return pre + m[1] + "• " + box + self.inline(m[3]) + "\n"
        return pre + self.inline(l) + "\n"


def truncate_middle(s, limit=MAX_TOOL_OUTPUT):
    if len(s) <= limit:
        return s
    head, tail = int(limit * 0.65), int(limit * 0.3)
    return f"{s[:head]}\n\n... [{len(s) - head - tail} chars truncated] ...\n\n{s[-tail:]}"


class Waiter:
    """While the model shows nothing (loading, queued, or building a tool call), show '⋯ Ns'.
    All streamed output goes through write() so the indicator never garbles text."""

    def __init__(self, diagnose=None):
        self.lock = threading.Lock()
        self.last = time.time()
        self.started = self.last
        self.at_line_start = True
        self.shown = False
        self.note = ""
        self.diagnose = diagnose
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        if TTY:
            self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        with self.lock:
            self._clear()

    def _clear(self):
        if self.shown:
            sys.stdout.write("\r\033[2K")
            sys.stdout.flush()
            self.shown = False

    def write(self, s):
        with self.lock:
            self._clear()
            sys.stdout.write(s)
            sys.stdout.flush()
            if s:
                self.at_line_start = s.endswith("\n")
            self.last = time.time()
            self.note = ""  # a diagnosis like "loading" is stale once output arrives

    def _run(self):
        diagnosed = False
        while not self.done.wait(0.5):
            idle = time.time() - self.last
            if idle < 2 or not self.at_line_start:
                continue
            if idle > 8 and not diagnosed and self.diagnose:
                diagnosed = True
                self.note = self.diagnose() or ""
            with self.lock:
                if self.done.is_set() or not self.at_line_start:
                    continue
                sys.stdout.write("\r\033[2K" + dim(f"  ⋯ {idle:.0f}s{self.note}  (Ctrl-C to stop)"))
                sys.stdout.flush()
                self.shown = True


# ---------------------------------------------------------------- state

def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_state(state):
    try:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        with open(STATE_FILE, "w") as f:
            json.dump(state, f, indent=2)
    except OSError:
        pass


# ---------------------------------------------------------------- backends

class BackendError(Exception):
    pass


def http(url, payload=None, timeout=10, stream=False, headers=None):
    data = json.dumps(payload).encode() if payload is not None else None
    # Explicit User-Agent: Cloudflare-fronted APIs (e.g. Groq) reject urllib's default with 403 / error 1010.
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", "User-Agent": "localcode",
                                                          **(headers or {})})
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        try:
            body = json.loads(body).get("error", body)
            if isinstance(body, dict):
                body = body.get("message", json.dumps(body))
        except ValueError:
            pass
        raise BackendError(f"HTTP {e.code}: {body}") from None
    except (urllib.error.URLError, OSError) as e:
        raise BackendError(str(getattr(e, "reason", e))) from None
    if stream:
        return resp
    with resp:
        return json.load(resp)


class ThinkSplitter:
    """Routes text between <think>...</think> (or other) tags to a separate channel."""

    def __init__(self, tag="think", channel="think"):
        self.open, self.close, self.channel = f"<{tag}>", f"</{tag}>", channel
        self.buf = ""
        self.inside = False

    def feed(self, s):
        self.buf += s
        events = []
        while True:
            tag = self.close if self.inside else self.open
            i = self.buf.find(tag)
            kind = self.channel if self.inside else "text"
            if i >= 0:
                if i:
                    events.append((kind, self.buf[:i]))
                self.buf = self.buf[i + len(tag):]
                self.inside = not self.inside
                continue
            keep = 0
            for k in range(min(len(tag) - 1, len(self.buf)), 0, -1):
                if tag.startswith(self.buf[-k:]):
                    keep = k
                    break
            emit = self.buf[: len(self.buf) - keep]
            if emit:
                events.append((kind, emit))
            self.buf = self.buf[len(self.buf) - keep:]
            return events

    def flush(self):
        rest, self.buf = self.buf, ""
        return [(self.channel if self.inside else "text", rest)] if rest else []


class Backend:
    def __init__(self, base, api_key=None):
        self.base = base.rstrip("/")
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.kind = None

    @staticmethod
    def detect(url=None, api_key=None):
        tried = [url] if url else CANDIDATE_SERVERS
        for base in tried:
            b = Backend(base, api_key)
            if b._probe():
                return b
        raise BackendError("no local model server found (tried " + ", ".join(tried) + ")")

    def _probe(self):
        root = re.sub(r"/v1$", "", self.base)
        try:
            data = http(root + "/api/tags", timeout=2, headers=self.headers)
            if isinstance(data, dict) and "models" in data:
                self.kind, self.base = "ollama", root
                return True
        except (BackendError, ValueError):
            pass
        for base in ([self.base] if self.base.endswith("/v1") else [self.base + "/v1", self.base]):
            try:
                data = http(base + "/models", timeout=2, headers=self.headers)
                if isinstance(data, dict) and "data" in data:
                    self.kind, self.base = "openai", base
                    return True
            except (BackendError, ValueError):
                pass
        return False

    def label(self):
        return f"{'Ollama' if self.kind == 'ollama' else 'OpenAI-compatible'} @ {self.base}"

    def models(self):
        """List of dicts: name, ctx (int|None), tools (bool|None), thinking (bool)."""
        if self.kind == "ollama":
            res = []
            for m in http(self.base + "/api/tags", headers=self.headers).get("models", []):
                caps = m.get("capabilities")
                if caps is None:
                    caps = self._ollama_show(m["name"]).get("capabilities")
                if caps is not None and "embedding" in caps and "completion" not in caps:
                    continue
                res.append({
                    "name": m["name"],
                    "ctx": (m.get("details") or {}).get("context_length"),
                    "tools": None if caps is None else "tools" in caps,
                    "thinking": bool(caps and "thinking" in caps),
                    "size": (m.get("details") or {}).get("parameter_size", ""),
                })
            return res
        data = http(self.base + "/models", headers=self.headers).get("data", [])
        return [{"name": m["id"], "ctx": m.get("context_length") or m.get("max_model_len") or m.get("context_window"),
                 "tools": None, "thinking": False, "size": ""} for m in data
                if "embed" not in m["id"].lower()]

    def _ollama_show(self, name):
        try:
            return http(self.base + "/api/show", {"model": name}, headers=self.headers)
        except BackendError:
            return {}

    def loaded(self):
        """Models Ollama currently holds in memory: {name: context_length}."""
        if self.kind != "ollama":
            return {}
        try:
            return {m["name"]: m.get("context_length") for m in http(self.base + "/api/ps", timeout=3, headers=self.headers).get("models", [])}
        except (BackendError, ValueError):
            return {}

    def model_ctx(self, name):
        if self.kind != "ollama":
            return None
        info = self._ollama_show(name).get("model_info") or {}
        for k, v in info.items():
            if k.endswith(".context_length"):
                return v
        return None

    # -- chat -------------------------------------------------------------
    def chat(self, model, messages, tools, num_ctx, think, temperature=DEFAULT_TEMPERATURE):
        """Yields ("think", s) / ("text", s) events; finally ("done", calls, stats)."""
        try:
            if self.kind == "ollama":
                yield from self._chat_ollama(model, messages, tools, num_ctx, think, temperature)
            else:
                yield from self._chat_openai(model, messages, tools, think, temperature)
        except (OSError, HTTPException, ValueError) as e:
            raise BackendError(f"stream interrupted: {type(e).__name__}: {e}") from None

    def _chat_ollama(self, model, messages, tools, num_ctx, think, temperature):
        payload = {"model": model, "messages": messages, "stream": True,
                   "options": {"num_ctx": num_ctx, "num_predict": MAX_OUTPUT_TOKENS, "temperature": temperature},
                   "keep_alive": "30m"}
        if tools:
            payload["tools"] = tools
        if think is not None:
            payload["think"] = think
        resp = http(self.base + "/api/chat", payload, timeout=900, stream=True, headers=self.headers)
        calls, stats, splitter = [], {}, ThinkSplitter()
        done_received = False
        with resp:
            for line in resp:
                if not line.strip():
                    continue
                chunk = json.loads(line)
                if "error" in chunk:
                    raise BackendError(chunk["error"])
                if chunk.get("done"):
                    done_received = True
                msg = chunk.get("message") or {}
                if msg.get("thinking"):
                    yield ("think", msg["thinking"])
                if msg.get("content"):
                    yield from splitter.feed(msg["content"])
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    calls.append({"id": tc.get("id"), "name": fn.get("name", ""), "args": fn.get("arguments", {})})
                if chunk.get("done"):
                    done_received = True
                    stats = {"truncated": chunk.get("done_reason") == "length",
                             "prompt_tokens": chunk.get("prompt_eval_count", 0),
                             "output_tokens": chunk.get("eval_count", 0),
                             "seconds": (chunk.get("eval_duration") or 0) / 1e9}
        yield from splitter.flush()
        if not done_received:
            raise BackendError("Stream interrupted prematurely (model may have been unloaded by another process)")
        yield ("done", calls, stats)

    def _chat_openai(self, model, messages, tools, think, temperature):
        payload = {"model": model, "messages": messages, "stream": True, "max_tokens": MAX_OUTPUT_TOKENS,
                   "temperature": temperature}
        if tools:
            payload["tools"] = tools
        if think is False:
            payload["reasoning_effort"] = "none"
        resp = http(self.base + "/chat/completions", payload, timeout=900, stream=True, headers=self.headers)
        partial, stats, splitter = {}, {}, ThinkSplitter()
        done_received = False
        with resp:
            for raw in resp:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done_received = True
                    break
                chunk = json.loads(data)
                if chunk.get("error"):
                    raise BackendError(str(chunk["error"]))
                if chunk.get("usage"):
                    stats["prompt_tokens"] = chunk["usage"].get("prompt_tokens", 0)
                    stats["output_tokens"] = chunk["usage"].get("completion_tokens", 0)
                for choice in chunk.get("choices") or []:
                    if choice.get("finish_reason") == "length":
                        stats["truncated"] = True
                    delta = choice.get("delta") or {}
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                    if reasoning:
                        yield ("think", reasoning)
                    if delta.get("content"):
                        yield from splitter.feed(delta["content"])
                    for tc in delta.get("tool_calls") or []:
                        slot = partial.setdefault(tc.get("index", len(partial)), {"id": None, "name": "", "args": ""})
                        slot["id"] = tc.get("id") or slot["id"]
                        fn = tc.get("function") or {}
                        slot["name"] += fn.get("name") or ""
                        slot["args"] += fn.get("arguments") or ""
        yield from splitter.flush()
        if not done_received:
            raise BackendError("Stream interrupted prematurely (connection dropped or model unloaded)")
        yield ("done", [partial[k] for k in sorted(partial)], stats)


# ---------------------------------------------------------------- tool-call repair

def parse_args(args):
    """Tool arguments arrive as dicts, JSON strings, or broken JSON. Return dict or raise ValueError."""
    if isinstance(args, dict):
        return args
    if args is None or (isinstance(args, str) and not args.strip()):
        return {}
    s = str(args).strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    for attempt in (s, re.sub(r",\s*([}\]])", r"\1", s)):
        try:
            v = json.loads(attempt)
            if isinstance(v, str):
                v = json.loads(v)
            if isinstance(v, dict):
                return v
        except ValueError:
            continue
    try:  # valid object followed by junk, e.g. a stray extra "}"
        v, _ = json.JSONDecoder().raw_decode(s[s.find("{"):])
        if isinstance(v, dict):
            return v
    except ValueError:
        pass
    raise ValueError(f"arguments are not valid JSON: {short(s, 200)}")


def parse_call_block(body):
    """One tool call from the inside of a <lc_tool>/<tool_call> block, in whatever shape the model chose."""
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", body.strip())
    # <name>grep</name><arguments>{...}</arguments>
    name = re.search(r"<name>\s*([\w.-]+)\s*</name>", body)
    if name:
        args = re.search(r"<(arguments|parameters)>\s*(.*?)\s*(?:</\1>|$)", body, re.S)
        return {"id": None, "name": name.group(1), "args": args.group(2) if args else {}}
    # {"name": ..., "arguments": {...}}, possibly with junk around it
    start = body.find("{")
    if start >= 0:
        try:
            obj, _ = json.JSONDecoder().raw_decode(body[start:])
        except ValueError:
            return None
        if isinstance(obj, dict) and obj.get("name"):
            return {"id": None, "name": obj["name"], "args": obj.get("arguments", obj.get("parameters", {}))}
    return None


CALL_BLOCK_RE = re.compile(r"<(tool_call|lc_tool)>(.*?)(?:</\1>|\Z)|<function=([\w.-]+)>(.*?)(?:(</function>)|\Z)", re.S)
# What a clearly attempted call looks like, as opposed to a tag that is only mentioned.
ATTEMPTED_CALL_RE = re.compile(r"<(?:tool_call|lc_tool)>\s*(?:```(?:json)?\s*)?(?:\{|<name>|<function=)|<function=[\w.-]+>\s*<parameter=")
FUNCTION_RE = re.compile(r"<function=([\w.-]+)>(.*?)</function>", re.S)


def call_blocks(text):
    """[(match, quoted)] for each call block; quoted means inside a code fence or inline backticks."""
    res, prose, last = [], "", 0
    for m in CALL_BLOCK_RE.finditer(text):
        prose += text[last:m.start()]
        last = m.end()
        fenced = len(re.findall(r"^[ \t]*(?:```|~~~)", prose, re.M)) % 2 == 1
        res.append((m, fenced or prose.rsplit("\n", 1)[-1].count("`") % 2 == 1))
    return res


def ends_with_block(text, blocks):
    """True if nothing but closing tags and fences follows the last call block."""
    return bool(blocks) and not re.sub(r"</?tool_call>|```|~~~|\s", "", text[blocks[-1][0].end():])


def failed_call(text):
    """The reply ends in what was meant to be a call (unreadable, or wrapped in a code fence)."""
    blocks = call_blocks(text)
    return ends_with_block(text, blocks) and bool(ATTEMPTED_CALL_RE.match(blocks[-1][0].group()))


def _function_call(name, body):
    params = {k: v.strip("\n") for k, v in re.findall(r"<parameter=([\w.-]+)>(.*?)</parameter>", body, re.S)}
    return {"id": None, "name": name, "args": params}


def extract_text_tool_calls(text, tool_names):
    """Find tool calls a model wrote as plain text instead of native tool calls.
    Quoted examples don't count, and neither does a call the reply goes on talking after:
    a model that means to run a tool stops and waits."""
    calls = []
    blocks = call_blocks(text)
    if ends_with_block(text, blocks):
        for m, quoted in blocks:
            if quoted:
                continue
            if m.group(3):  # Qwen3-Coder XML style: <function=name><parameter=k>v</parameter></function>
                if m.group(5):
                    calls.append(_function_call(m.group(3), m.group(4)))
            elif FUNCTION_RE.search(m.group(2)):
                calls += [_function_call(f[1], f[2]) for f in FUNCTION_RE.finditer(m.group(2))]
            elif call := parse_call_block(m.group(2)):
                calls.append(call)
    if not calls and not blocks:
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict) and obj.get("name") in tool_names:
                    calls.append({"id": None, "name": obj["name"], "args": obj.get("arguments", obj.get("parameters", {}))})
            except ValueError:
                pass
    return calls


def strip_text_tool_calls(text):
    text = re.sub(r"<(tool_call|lc_tool)>.*?(?:</\1>|$)", "", text, flags=re.S)
    text = re.sub(r"<function=[\w.-]+>.*?</function>", "", text, flags=re.S)
    return text.strip()


# ---------------------------------------------------------------- tools

TOOLS = [
    {"name": "bash",
     "description": "Run a bash command in the current working directory and return stdout+stderr. "
                    "The working directory persists between calls (cd works). Non-interactive: stdin is closed. "
                    "For long-running servers use `nohup cmd > /tmp/log 2>&1 &`.",
     "parameters": {"type": "object", "properties": {
         "command": {"type": "string", "description": "The command to run"},
         "timeout": {"type": "integer", "description": "Seconds before the command is killed (default 120, max 600)"}},
         "required": ["command"]}},
    {"name": "read_file",
     "description": "Read a text file. Returns numbered lines. Use offset/limit for big files.",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string"},
         "offset": {"type": "integer", "description": "1-based line to start at"},
         "limit": {"type": "integer", "description": "Max lines to return (default 500)"}},
         "required": ["path"]}},
    {"name": "write_file",
     "description": "Create or completely overwrite a file with the given content. Parent dirs are created.",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string"}, "content": {"type": "string"}},
         "required": ["path", "content"]}},
    {"name": "edit_file",
     "description": "Replace an exact string in a file. old_string must match the file exactly (including indentation) "
                    "and be unique unless replace_all is true. Read the file first.",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string"},
         "old_string": {"type": "string"},
         "new_string": {"type": "string"},
         "replace_all": {"type": "boolean"}},
         "required": ["path", "old_string", "new_string"]}},
    {"name": "list_files",
     "description": "List files recursively, optionally filtered by a glob like '*.py' or 'src/**/*.ts'. Skips .git, node_modules etc.",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string", "description": "Directory (default: cwd)"},
         "pattern": {"type": "string", "description": "Glob filter"}}}},
    {"name": "grep",
     "description": "Search file contents with a regex. Returns file:line:text matches.",
     "parameters": {"type": "object", "properties": {
         "pattern": {"type": "string"},
         "path": {"type": "string", "description": "File or directory (default: cwd)"},
         "glob": {"type": "string", "description": "Only search files matching this glob, e.g. '*.py'"}},
         "required": ["pattern"]}},
]
TOOL_NAMES = {t["name"] for t in TOOLS}
# There's no TTY in the bash tool: fail fast instead of hanging on an editor, pager or password prompt.
NONINTERACTIVE_ENV = {**os.environ, "GIT_EDITOR": "true", "GIT_SEQUENCE_EDITOR": "true", "GIT_TERMINAL_PROMPT": "0",
                      "GIT_PAGER": "cat", "PAGER": "cat", "GH_PAGER": "cat", "GH_PROMPT_DISABLED": "1",
                      "GIT_SSH_COMMAND": "ssh -o BatchMode=yes"}
# Models often send null for optional args; strict validators (Groq) reject the call unless the schema allows it.
NULLABLE_TOOLS = [{**t, "parameters": {**t["parameters"], "properties": {
    k: v if k in t["parameters"].get("required", []) else {**v, "type": [v["type"], "null"]}
    for k, v in t["parameters"]["properties"].items()}}} for t in TOOLS]
NEEDS_APPROVAL = {"bash", "write_file", "edit_file"}
CUT_OFF = ("Error: your reply hit the output limit and was cut off, so this call was NOT executed. "
           "Do it in smaller pieces: write a short file first, then add to it with several edit_file calls.")
CUT_OFF_TEXT = ("(Your last reply hit the output limit and was cut off. Continue, in smaller pieces: "
                "keep each reply and each tool call short.)")
BAD_CALL_TEXT = ("(Your last reply ended with a tool call that was not run: it was unreadable or inside a code block. "
                 "If you meant to run it, send it again as one complete, valid call. If it was only an example, say so.)")
MAX_NUDGES = 2  # per turn, for cut-off or unreadable replies
DECLINED = ("DENIED by the user: this action was NOT executed and produced no output. "
            "Never claim it ran or guess its result.")


class Tools:
    def __init__(self):
        self.cwd = os.getcwd()

    def path(self, p):
        p = os.path.expanduser(str(p or "."))
        return os.path.normpath(p if os.path.isabs(p) else os.path.join(self.cwd, p))

    def run(self, name, args):
        fn = getattr(self, "t_" + name, None)
        if fn is None:
            return f"Error: unknown tool '{name}'. Available tools: {', '.join(sorted(TOOL_NAMES))}"
        try:
            return fn(**{k: v for k, v in args.items() if v is not None})
        except TypeError as e:
            return f"Error: bad arguments for {name}: {e}"
        except Exception as e:  # tools must never crash the agent
            return f"Error: {type(e).__name__}: {e}"

    def t_bash(self, command, timeout=120):
        timeout = max(1, min(int(timeout or 120), 600))
        marker = "__LOCALCODE_CWD__"
        script = f"{command}\n__lc_ec=$?\nprintf '\\n{marker}%s' \"$PWD\"\nexit $__lc_ec"
        # Output goes to a temp file, not a pipe: a backgrounded child (`server &`) would hold a
        # pipe open and hang us until the timeout. We only wait for bash itself.
        with tempfile.TemporaryFile() as buf:
            proc = subprocess.Popen(["bash", "-c", script], cwd=self.cwd, stdin=subprocess.DEVNULL, env=NONINTERACTIVE_ENV,
                                    stdout=buf, stderr=subprocess.STDOUT, start_new_session=True)
            note = ""
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self._kill(proc)
                proc.wait()
                note = f"[killed: timed out after {timeout}s]"
            except KeyboardInterrupt:
                self._kill(proc)
                proc.wait()
                raise
            buf.seek(0)
            text = buf.read().decode(errors="replace")
        if marker in text:
            text, _, new_cwd = text.rpartition(marker)
            if os.path.isdir(new_cwd.strip()):
                self.cwd = new_cwd.strip()
        text = truncate_middle(text.rstrip("\n"))
        if note:
            return f"{text}\n{note}".strip()
        if proc.returncode:
            return f"{text}\n[exit code {proc.returncode}]".strip()
        return text or "(no output)"

    @staticmethod
    def _kill(proc):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()

    def t_read_file(self, path, offset=1, limit=500):
        p = self.path(path)
        if os.path.isdir(p):
            return f"Error: {p} is a directory. Use list_files."
        with open(p, "rb") as f:
            raw = f.read()
        if b"\0" in raw[:8000]:
            return f"Error: {p} looks like a binary file ({len(raw)} bytes)."
        lines = raw.decode(errors="replace").splitlines()
        offset, limit = max(1, int(offset or 1)), max(1, int(limit or 500))
        chunk = lines[offset - 1: offset - 1 + limit]
        body = "\n".join(f"{i:>5}\t{l}" for i, l in enumerate(chunk, offset))
        more = len(lines) - (offset - 1 + len(chunk))
        if more > 0:
            body += f"\n... ({more} more lines; use offset={offset + len(chunk)})"
        return truncate_middle(body, 40000) or "(empty file)"

    def t_write_file(self, path, content):
        p = self.path(path)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        existed = os.path.exists(p)
        crlf = existed and self._is_crlf(p)
        with open(p, "w", encoding="utf-8", newline="\r\n" if crlf else None) as f:
            f.write(content.replace("\r\n", "\n") if crlf else content)
        return f"{'Overwrote' if existed else 'Created'} {p} ({len(content.splitlines())} lines)"

    @staticmethod
    def _is_crlf(p):
        """True if every line break in the file is CRLF."""
        with open(p, "rb") as f:
            raw = f.read()
        return b"\r\n" in raw and raw.count(b"\r\n") == raw.count(b"\n")

    def t_edit_file(self, path, old_string, new_string, replace_all=False):
        p = self.path(path)
        # Match on \n and write the file's own endings back; newline="" leaves mixed files untouched.
        newline = "\r\n" if self._is_crlf(p) else ""
        with open(p, encoding="utf-8", newline="") as f:
            text = f.read()
        if newline:
            text, old_string, new_string = (x.replace("\r\n", "\n") for x in (text, old_string, new_string))
        if old_string == new_string:
            return "Error: old_string and new_string are identical."
        n = text.count(old_string) if old_string else 0
        if n == 0:
            # forgive trailing-whitespace / CRLF differences, a classic local-model failure
            pat = r"[ \t]*\r?\n".join(re.escape(l.rstrip()) for l in old_string.strip("\n").split("\n")) + r"[ \t]*"
            matches = list(re.finditer(pat, text)) if old_string.strip() else []
            if len(matches) == 1:
                m = matches[0]
                text = text[:m.start()] + new_string.strip("\n") + text[m.end():]
                with open(p, "w", encoding="utf-8", newline=newline) as f:
                    f.write(text)
                return f"Edited {p} (matched ignoring whitespace differences).\nWARNING: Your old_string did not match exactly. Next time, copy the exact text from read_file."
            return (f"Error: old_string not found in {p}. Re-read the file with read_file and copy the exact text "
                    "(without the line-number prefix).")
        if n > 1 and not replace_all:
            return f"Error: old_string occurs {n} times in {p}. Add surrounding lines to make it unique, or set replace_all=true."
        text = text.replace(old_string, new_string) if replace_all else text.replace(old_string, new_string, 1)
        with open(p, "w", encoding="utf-8", newline=newline) as f:
            f.write(text)
        return f"Edited {p} ({n if replace_all else 1} replacement{'s' if replace_all and n > 1 else ''})"

    def _walk(self, root):
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for fn in sorted(filenames):
                yield os.path.join(dirpath, fn)

    @staticmethod
    def _glob_match(rel, pattern):
        import fnmatch
        if "/" not in pattern:
            return fnmatch.fnmatch(os.path.basename(rel), pattern)
        return fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(rel, pattern.replace("**/", ""))

    def t_list_files(self, path=".", pattern=None):
        root = self.path(path)
        if not os.path.isdir(root):
            return f"Error: {root} is not a directory"
        res = []
        for f in self._walk(root):
            rel = os.path.relpath(f, root)
            if pattern and not self._glob_match(rel, pattern):
                continue
            res.append(rel)
            if len(res) >= 400:
                res.append("... (truncated at 400 entries; narrow with pattern)")
                break
        return "\n".join(res) or "(no files)"

    def t_grep(self, pattern, path=".", glob=None):
        root = self.path(path)
        if shutil.which("rg"):
            cmd = ["rg", "-n", "--no-heading", "-S", "--max-columns", "300", "-e", pattern, root]
            if glob:
                cmd[1:1] = ["-g", glob]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            lines = r.stdout.splitlines()
            if r.returncode > 1:
                return f"Error: {r.stderr.strip()}"
        else:
            rx = re.compile(pattern)
            lines = []
            files = [root] if os.path.isfile(root) else self._walk(root)
            for f in files:
                if glob and not self._glob_match(os.path.relpath(f, root), glob):
                    continue
                try:
                    with open(f, errors="strict") as fh:
                        for i, line in enumerate(fh, 1):
                            if rx.search(line):
                                lines.append(f"{f}:{i}:{line.rstrip()[:300]}")
                except (UnicodeDecodeError, OSError):
                    continue
                if len(lines) > 300:
                    break
        lines = [l.replace(self.cwd + "/", "", 1) for l in lines]
        if len(lines) > 200:
            lines = lines[:200] + [f"... ({len(lines) - 200} more matches)"]
        return "\n".join(lines) or "No matches."


# ---------------------------------------------------------------- agent

SYSTEM_PROMPT = """You are localcode, a coding agent running in the user's terminal on their own machine.
You help with software engineering tasks: reading, writing and fixing code, running commands, explaining things.

Environment:
- Working directory: {cwd}
- OS: {os}
- Date: {date}

How to work:
- Use the tools to look before you act: list_files/grep/read_file to understand code, then edit_file or write_file.
- Prefer edit_file for changing existing files; read the file first so old_string matches exactly.
- Run code/tests with bash to verify your changes when that makes sense.
- Call tools directly; do not describe what you would do. Make several tool calls in one step when they are independent.
- When the task is done, reply with a short summary of what you did. Be concise; no filler.
- If something fails, read the error and fix it rather than repeating the same call.

Git and GitHub (via bash; git is authenticated to GitHub through the `gh` CLI):
- Commit, push, open PRs or create repos only when the user asks. Check `git status` and `git diff` first.
- Always pass the message inline (`git commit -m "..."`); there is no editor. Stage specific files, not secrets or build output.
- Never force-push, rewrite published history, or delete branches unless the user explicitly asks.
- Use `gh` for GitHub work: `gh pr create --title ... --body ...`, `gh pr list`, `gh issue list`, `gh repo create`, `gh run list`.
  Always pass titles/bodies as flags - interactive prompts are disabled.
{extra}"""

# Deliberately not <tool_call>: servers like Ollama run their own parser on that tag and choke on it.
TEXT_TOOLS_PROMPT = """
Tools available (call them by writing exactly this, one block per call, then stop and wait for results):
<lc_tool>{{"name": "TOOL_NAME", "arguments": {{...}}}}</lc_tool>

{tools}
"""


def project_instructions(cwd):
    for name in ("AGENTS.md", "LOCALCODE.md", "CLAUDE.md"):
        p = os.path.join(cwd, name)
        if os.path.isfile(p):
            try:
                with open(p, encoding="utf-8") as f:
                    return f"\nProject instructions from {name}:\n{f.read()[:6000]}\n"
            except OSError:
                pass
    return ""


class Agent:
    def __init__(self, backend, model, args):
        self.backend = backend
        self.tools = Tools()
        self.messages = []
        self.session = None  # file the conversation is saved to; None = don't save
        self.session_started = False
        self.stats = {}
        self.yolo = args.yolo
        self.interactive = not args.prompt
        self.always_allow = set()
        self.native_tools = True
        self.last_prompt_tokens = 0
        self.ctx_override = args.ctx
        self.temperature = args.temperature
        self.no_think = args.no_think
        self.think = False if args.no_think else None
        self.fallbacks = list(args.fallbacks)
        self.set_model(model)

    def use_fallback(self, reason):
        """Switch to the next reachable fallback server/model. Returns False when none are left."""
        try:
            backend, name = connect_fallback(self.fallbacks)
        except BackendError:
            return False
        out(yellow(f"  [{reason} - switching to fallback {name} @ {backend.base}]"))
        self.backend = backend
        self.set_model(name)
        return True

    # -- model ------------------------------------------------------------
    def set_model(self, name):
        info = next((m for m in self.backend.models() if m["name"] == name), {"name": name})
        self.model = name
        self.model_info = info
        self.native_tools = info.get("tools") is not False
        if self.backend.kind == "ollama":
            self.think = (self.think is not False) if info.get("thinking") else None
            max_ctx = info.get("ctx") or self.backend.model_ctx(name) or DEFAULT_CTX
        else:
            # Magnitude reasons at its highest effort unless told not to, so default it to off there.
            magnitude = ":10100/inference" in self.backend.base
            self.think = False if magnitude or self.no_think else None
            max_ctx = info.get("ctx") or DEFAULT_CTX
        # If the model is already loaded (e.g. by another app), match its context size:
        # a different num_ctx makes Ollama reload the whole model.
        loaded_ctx = self.backend.loaded().get(name)
        # --ctx is capped at what the model supports, so a big override doesn't break a small fallback model.
        override = self.ctx_override and min(self.ctx_override, info.get("ctx") or max_ctx or self.ctx_override)
        default = MAGNITUDE_CTX if ":10100/inference" in self.backend.base else DEFAULT_CTX
        self.num_ctx = override or loaded_ctx or min(max_ctx, default)

    def swap_warning(self):
        others = [n for n in self.backend.loaded() if n != self.model]
        if others:
            return (f"Ollama has {', '.join(others)} loaded; using {self.model} will unload it (slow, and "
                    f"anything else using it has to reload). /model {others[0]} shares it instead.")
        return None

    def system_prompt(self):
        extra = project_instructions(self.tools.cwd)
        if not self.native_tools:
            extra += TEXT_TOOLS_PROMPT.format(tools=json.dumps(TOOLS, indent=1))
        return SYSTEM_PROMPT.format(cwd=self.tools.cwd, os=f"{platform.system()} {platform.release()}",
                                    date=datetime.date.today().isoformat(), extra=extra)

    def tool_schemas(self):
        return [{"type": "function", "function": t} for t in NULLABLE_TOOLS] if self.native_tools else None

    # -- message conversion -----------------------------------------------
    def wire_messages(self):
        msgs = [{"role": "system", "content": self.system_prompt()}]
        ollama = self.backend.kind == "ollama"
        for m in self.messages:
            if m["role"] == "assistant":
                if not self.native_tools:
                    msgs.append({"role": "assistant", "content": m.get("raw") or m["content"]})
                    continue
                d = {"role": "assistant", "content": m["content"] or ""}
                if m.get("tool_calls"):
                    d["tool_calls"] = [
                        {"function": {"name": c["name"], "arguments": c["args"]}} if ollama else
                        {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["args"])}}
                        for c in m["tool_calls"]]
                msgs.append(d)
            elif m["role"] == "tool":
                if not self.native_tools:
                    content = f'<tool_result name="{m["name"]}">\n{m["content"]}\n</tool_result>'
                    if msgs[-1]["role"] == "user":
                        msgs[-1]["content"] += "\n" + content
                    else:
                        msgs.append({"role": "user", "content": content})
                elif ollama:
                    msgs.append({"role": "tool", "content": m["content"], "tool_name": m["name"]})
                else:
                    msgs.append({"role": "tool", "tool_call_id": m["id"], "content": m["content"]})
            else:
                msgs.append({"role": m["role"], "content": m["content"]})
        return msgs

    # -- context management -----------------------------------------------
    def estimate_tokens(self):
        return len(json.dumps(self.wire_messages())) // 3 + 1500

    @staticmethod
    def _msg_tokens(m):
        return len(json.dumps([m.get("content"), m.get("tool_calls")])) // 3

    @staticmethod
    def _shrink(messages, limit):
        """Cut long tool results and long tool arguments (file contents) down to about `limit` chars."""
        for m in messages:
            if m["role"] == "tool" and len(m["content"]) > limit + 100:
                m["content"] = m["content"][:limit] + "\n... [old output truncated to save context]"
            elif m["role"] == "assistant":
                for c in m.get("tool_calls") or []:
                    for k, v in c["args"].items():
                        if isinstance(v, str) and len(v) > limit + 100:
                            c["args"][k] = f"{v[:limit // 2]}... [{len(v) - limit // 2} chars omitted from history]"
                if len(m.get("raw") or "") > limit * 3:
                    m["raw"] = truncate_middle(m["raw"], limit * 3)

    def compact(self, force=False):
        estimate = self.estimate_tokens()
        if not force and max(self.last_prompt_tokens, estimate) < self.num_ctx * COMPACT_AT:
            return
        # The estimate can run low; scale the target by what the server actually counted.
        target = int(self.num_ctx * COMPACT_TO / max(1.0, self.last_prompt_tokens / estimate))
        before = len(self.messages)
        # 1) shrink old tool traffic
        self._shrink(self.messages[:-6], 400)
        # 2) replace older messages with a summary, keeping a recent tail
        if force or self.estimate_tokens() > target:
            sizes = [self._msg_tokens(m) for m in self.messages]
            fixed = estimate - sum(sizes)
            tail = max(0, target - fixed) * 0.6
            if force:
                tail = min(tail, sum(sizes) * 0.3)
            # a tail may start anywhere except on a tool result, which needs its call
            starts = [i for i, m in enumerate(self.messages) if m["role"] != "tool"]
            cut = next((i for i in starts if sum(sizes[i:]) <= tail), starts[-1] if starts else 0)
            head = self.messages[:cut]
            if head and not (len(head) == 1 and head[0].get("summary")):
                self.messages[:cut] = [self._summarise(head)]
        # 3) the recent tail alone can be too big
        for limit, keep in ((400, 2), (4000, 0)):
            if self.estimate_tokens() > target:
                self._shrink(self.messages[:len(self.messages) - keep], limit)
        self.last_prompt_tokens = 0
        gone = before - len(self.messages)
        out(dim(f"  [context compacted{f', {gone} older messages summarised' if gone > 0 else ''}]"))

    def _summarise(self, head):
        """One message standing in for `head`. The user's requests are kept verbatim, so the task
        survives even when the model's summary is poor or fails."""
        requests, files, log = [], [], []
        for m in head:
            if m.get("summary"):
                requests += m["requests"]
                files += m["files"]
                log.append(m["content"])
            elif m["role"] == "user" and not m.get("auto"):
                requests.append(truncate_middle(m["content"], 2000))
                log.append("USER: " + requests[-1])
            elif m["role"] == "assistant":
                if m["content"]:
                    log.append("ASSISTANT: " + short(m["content"], 600))
                for c in m.get("tool_calls") or []:
                    log.append(f"CALL {c['name']}: {short(self.describe(c['name'], c['args']), 300)}")
                    if c["name"] in ("write_file", "edit_file") and c["args"].get("path"):
                        files.append(c["args"]["path"])
            elif m["role"] == "tool":
                log.append("RESULT: " + short(m["content"], 500))
        if len(requests) > 10:
            requests = requests[:2] + requests[-8:]
        files = list(dict.fromkeys(files))[-40:]

        out(dim("  [compacting: summarising older messages…]"))
        ask = [{"role": "system", "content": "You write handover notes for a coding agent. Be factual and brief."},
               {"role": "user", "content": "Summarise this work log in under 400 words: what was asked, what is done, "
                "what was learned (paths, names, commands, errors), and what remains. Do not invent anything.\n\n"
                + truncate_middle("\n".join(log), min(60000, self.num_ctx))}]
        notes = ""
        try:
            think = None if self.think is None else False
            for ev in self.backend.chat(self.model, ask, None, self.num_ctx, think, self.temperature):
                if ev[0] == "text":
                    notes += ev[1]
        except BackendError as e:
            out(yellow(f"  [summary failed: {short(str(e), 100)}]"))
        notes = truncate_middle(notes.strip(), 4000) or "\n".join(l for l in log if l.startswith("CALL "))[-2000:]

        content = ("[Earlier conversation was compacted to save context. Continue from here; re-read files "
                   "before editing them.]\n\nThe user's requests so far, oldest first:\n"
                   + "\n".join(f"- {r}" for r in requests)
                   + (f"\n\nFiles changed so far: {', '.join(files)}" if files else "")
                   + f"\n\nNotes on the work so far:\n{notes}")
        return {"role": "user", "content": content, "auto": True, "summary": True, "requests": requests, "files": files}

    # -- saved sessions ---------------------------------------------------
    def use_session(self, cwd):
        self.session = os.path.join(SESSION_DIR, hashlib.sha1(cwd.encode()).hexdigest()[:16] + ".json")

    def save_session(self):
        if not self.session or not self.messages:
            return
        try:
            os.makedirs(SESSION_DIR, mode=0o700, exist_ok=True)
            if not self.session_started and os.path.exists(self.session):
                os.replace(self.session, self.session + ".prev")  # don't lose the last one to a new chat
            self.session_started = True
            tmp = self.session + ".tmp"
            # 0600: tool output in a transcript can contain secrets
            with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
                json.dump({"cwd": self.tools.cwd, "messages": self.messages}, f)
            os.replace(tmp, self.session)
        except OSError as e:
            out(yellow(f"  [could not save the session: {e}]"))

    def resume_session(self):
        """Load the saved conversation for this folder; returns the number of messages (0 = none)."""
        if not self.session:
            return 0
        # once this chat has been saved, the earlier one is in .prev
        try:
            with open(self.session + (".prev" if self.session_started else ""), encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return 0
        self.messages = data.get("messages") or []
        # killed mid-tool: every call still needs a result
        done = {m.get("id") for m in self.messages if m["role"] == "tool"}
        for m in list(self.messages[-1:]):
            for c in m.get("tool_calls") or []:
                if c["id"] not in done:
                    self.messages.append({"role": "tool", "id": c["id"], "name": c["name"], "content": "Interrupted: no result."})
        if os.path.isdir(data.get("cwd") or ""):
            self.tools.cwd = data["cwd"]
        self.session_started = True
        self.last_prompt_tokens = 0
        return len(self.messages)

    # -- one model call ---------------------------------------------------
    def call_model(self):
        retries = dropped = 0
        overflowed = False
        while True:
            try:
                return self._stream_once()
            except BackendError as e:
                msg = str(e).lower()
                m = re.search(r"retry in (\d+(?:\.\d+)?)s", msg)
                if m and retries < 3:  # 429: wait out the rate-limit window instead of burning a fallback
                    retries += 1
                    wait = min(float(m.group(1)) + 1, 60)
                    out(yellow(f"  [rate limited - waiting {wait:.0f}s (retry {retries}/3)]"))
                    time.sleep(wait)
                    continue
                retries = 0
                if not overflowed and re.search(r"context.{0,40}(exceed|too (long|large)|overflow)|exceed.{0,40}context|prompt is too long|maximum context", msg):
                    overflowed = True
                    out(yellow("  [prompt too big for the server - compacting]"))
                    self.compact(force=True)
                    continue
                if dropped < 2 and re.search(r"interrupted|timed out|connection|reset by peer|broken pipe|http 50[234]", msg):
                    dropped += 1
                    out(yellow(f"  [{short(str(e), 100)} - retrying ({dropped}/2)]"))
                    time.sleep(5 * dropped)
                    continue
                if self.native_tools and "does not support tools" in msg:
                    out(yellow(f"  [{self.model} has no native tool calling - switching to text tool calls]"))
                    self.native_tools = False
                    continue
                if self.think is not None and ("reasoning_effort" in msg or ("think" in msg and "support" in msg)):
                    self.think = None
                    continue
                if self.use_fallback(f"{self.model} failed: {short(str(e), 120)}"):
                    continue
                raise

    def diagnose_wait(self):
        if self.backend.kind != "ollama":
            return " waiting for the model"
        loaded = self.backend.loaded()
        if self.model not in loaded:
            return f" loading {self.model}" + (f" (unloading {', '.join(loaded)} first)" if loaded else "")
        return " waiting - Ollama may be busy with another app's request, or the model is writing a long tool call"

    def events(self, hide_calls):
        for ev in self.backend.chat(self.model, self.wire_messages(), self.tool_schemas(), self.num_ctx, self.think,
                                    self.temperature):
            if ev[0] == "done":
                yield from hide_calls.flush()
                yield ev
            elif ev[0] == "text" and not self.native_tools:
                yield from hide_calls.feed(ev[1])
            else:
                yield ev

    def _stream_once(self):
        text, calls, stats = "", [], {}
        mode = None  # "think" | "text"
        hide_calls = ThinkSplitter("lc_tool", "tool")  # text-mode tool calls: keep, but don't print
        md = Markdown()
        in_call = False
        with Waiter(self.diagnose_wait) as w:
            try:
                for ev in self.events(hide_calls):
                    if ev[0] == "done":
                        calls, stats = ev[1], ev[2]
                        break
                    kind, chunk = ev
                    if (kind == "tool") != in_call:
                        text += "<lc_tool>" if kind == "tool" else "</lc_tool>"
                        in_call = kind == "tool"
                    if kind == "tool":
                        text += chunk
                    elif kind == "think":
                        if mode != "think":
                            w.write(md.flush())
                            if not w.at_line_start:
                                w.write("\n")
                            w.write(dim("  ✻ thinking") + "\n")
                            mode = "think"
                        w.write(dim(chunk))
                    else:
                        if mode == "think":
                            w.write("\n\n")
                        elif mode is None:
                            chunk = chunk.lstrip("\n")
                            if not chunk:
                                continue
                        mode = "text"
                        text += chunk
                        w.write(md.feed(chunk))
                w.write(md.flush())
                if mode and not w.at_line_start:
                    w.write("\n")
            except KeyboardInterrupt:
                w.write(md.flush() + "\n")
                self.messages.append({"role": "assistant", "content": text + "\n[interrupted by user]", "tool_calls": []})
                raise

        raw = text
        if not calls:
            calls = extract_text_tool_calls(text, TOOL_NAMES)
            if calls:
                text = strip_text_tool_calls(text)
        for i, c in enumerate(calls):
            c["id"] = c.get("id") or f"call_{len(self.messages)}_{i}"
            # History must only hold dict arguments: a raw broken string gets re-encoded on the next
            # request and the server can then reject every request after it.
            try:
                c["args"] = parse_args(c["args"])
            except ValueError as e:
                c["args"], c["error"] = {}, f"Error: {e}. Call the tool again with a valid JSON object."
        if calls and stats.get("truncated"):
            calls[-1]["error"] = CUT_OFF  # only the last call can be the incomplete one
        if stats.get("prompt_tokens"):
            self.last_prompt_tokens = stats["prompt_tokens"] + stats.get("output_tokens", 0)
        self.stats = stats
        return text, raw, calls

    # -- tool execution ---------------------------------------------------
    def describe(self, name, args):
        if name == "bash":
            return args.get("command", "")
        if name in ("read_file", "write_file", "edit_file"):
            return args.get("path", "")
        if name == "list_files":
            return " ".join(filter(None, [args.get("path"), args.get("pattern")])) or "."
        if name == "grep":
            return f"{args.get('pattern')} {args.get('path') or ''}".strip()
        return short(json.dumps(args))

    def approve(self, name, args):
        if self.yolo or name not in NEEDS_APPROVAL or name in self.always_allow:
            return True, None
        if not self.interactive:
            return False, DECLINED + " (Not allowed in non-interactive mode without --yolo.)"
        if name == "edit_file":
            for l in str(args.get("old_string", "")).splitlines()[:12]:
                out(red(f"    - {l}"))
            for l in str(args.get("new_string", "")).splitlines()[:12]:
                out(green(f"    + {l}"))
        elif name == "write_file":
            content = str(args.get("content", ""))
            out(dim(f"    ({content.count(chr(10)) + 1} lines) " + short(content, 160)))
        try:
            ans = input(yellow(f"  Allow {name}? [y]es / [n]o / [a]lways {name} / or type feedback: ")).strip()
        except EOFError:
            return False, DECLINED
        if ans.lower() in ("", "y", "yes"):
            return True, None
        if ans.lower() in ("a", "always"):
            self.always_allow.add(name)
            return True, None
        if ans.lower() in ("n", "no"):
            return False, DECLINED + " Do not retry it. Tell the user what you wanted to do and ask how to proceed."
        return False, f"{DECLINED} The user said: {ans}"

    def run_tool(self, call):
        name, args = call["name"], call["args"]
        if call.get("error"):
            out(red(f"  ● {name}: {short(call['error'], 200)}"))
            return call["error"]
        if name not in TOOL_NAMES:
            out(red(f"  ● unknown tool {name}"))
            return f"Error: unknown tool '{name}'. Available: {', '.join(sorted(TOOL_NAMES))}"
        out(cyan(f"  ● {name}") + " " + short(self.describe(name, args), 110))
        ok, why = self.approve(name, args)
        if not ok:
            out(dim(f"    ⎿ declined"))
            return why
        result = self.tools.run(name, args)
        lines = result.splitlines() or [""]
        preview = lines[:4] if name in ("bash", "grep") else lines[:1]
        for l in preview:
            out(dim("    ⎿ " + short(l, 110)))
        if len(lines) > len(preview):
            out(dim(f"      … {len(lines) - len(preview)} more lines"))
        return result

    # -- turn loop --------------------------------------------------------
    def turn(self, user_text):
        self.messages.append({"role": "user", "content": user_text})
        recent = []
        nudged = False
        nudges = 0
        try:
            for _ in range(MAX_STEPS):
                self.compact()
                text, raw, calls = self.call_model()
                self.messages.append({"role": "assistant", "content": text, "raw": raw, "tool_calls": calls})
                if not calls:
                    problem = (CUT_OFF_TEXT if self.stats.get("truncated") else
                               BAD_CALL_TEXT if failed_call(text) else None)
                    if not problem and call_blocks(text):
                        out(dim("  [a tool call quoted in the reply was not run]"))
                    if problem and nudges < MAX_NUDGES:
                        nudges += 1
                        out(yellow(f"  [{'reply cut off' if problem == CUT_OFF_TEXT else 'tool call not run'} - asking the model to retry]"))
                        self.messages.append({"role": "user", "content": problem, "auto": True})
                        continue
                    if problem:
                        out(yellow("  [the model's reply is still cut off or its call unusable - stopping]"))
                    elif not text.strip() and not nudged:
                        nudged = True
                        self.messages.append({"role": "user", "auto": True, "content": "(Your last reply was empty. Continue with the task: call a tool or give your answer.)"})
                        continue
                    break
                for call in calls:
                    result = self.run_tool(call)
                    sig = call["name"] + json.dumps(call["args"], sort_keys=True)
                    recent = (recent + [sig])[-3:]
                    if len(recent) == 3 and len(set(recent)) == 1:
                        result += "\n[note: you have made this exact call 3 times in a row. Change your approach.]"
                    self.messages.append({"role": "tool", "id": call["id"], "name": call["name"], "content": result})
                self.save_session()
            else:
                out(yellow(f"  [stopped after {MAX_STEPS} steps - say 'continue' to keep going]"))
        except KeyboardInterrupt:
            if self.messages[-1]["role"] == "assistant" and self.messages[-1].get("tool_calls"):
                done = {m["id"] for m in self.messages if m["role"] == "tool"}
                for c in self.messages[-1]["tool_calls"]:
                    if c["id"] not in done:
                        self.messages.append({"role": "tool", "id": c["id"], "name": c["name"], "content": "Interrupted by user."})
            out(yellow("  [interrupted - you can type a new message]"))
        except BackendError as e:
            out(red(f"  [model server error: {e}]"))
        self.save_session()
        self.status_line()

    def status_line(self):
        st = getattr(self, "stats", {}) or {}
        used = self.last_prompt_tokens or self.estimate_tokens()
        bits = [f"{used / 1000:.1f}k/{self.num_ctx // 1000}k ctx"]
        if st.get("seconds") and st.get("output_tokens"):
            bits.append(f"{st['output_tokens'] / st['seconds']:.0f} tok/s")
        out(dim("  " + " · ".join(bits)))


# ---------------------------------------------------------------- CLI

HELP = """Commands:
  /model [name|number]  show or switch model     /models     list models
  /think                toggle model reasoning    /yolo       toggle auto-approve tools
  /ctx [tokens]         show or set context size  /compact    shrink conversation now
  /clear                start a new conversation  /cd <dir>   change working directory
  /resume               reload the saved chat for the folder you started in
  /exit                 quit (or Ctrl-D)
Ctrl-C interrupts the model. End a line with \\ for multi-line input; pasting multi-line text works too."""


def pick_model(backend, requested, state):
    models = backend.models()
    if not models:
        raise BackendError("the server has no models. Pull one first, e.g. `ollama pull qwen3:8b`")
    names = [m["name"] for m in models]
    if requested:
        match = [n for n in names if n == requested] or [n for n in names if requested.lower() in n.lower()]
        if match:
            return match[0]
        raise BackendError(f"model '{requested}' not found. Available: {', '.join(names)}")
    last = state.get("models", {}).get(backend.base)
    if last in names:
        return last
    if len(models) == 1 or not sys.stdin.isatty():
        return sorted(models, key=lambda m: m["tools"] is False)[0]["name"]
    return choose_model(models)


def connect(url, api_key, requested, state):
    """(backend, model). Without a URL, try the last local server used first, and when a model is
    named, take the server that actually has it."""
    if url:
        backend = Backend.detect(url, api_key)
        return backend, pick_model(backend, requested, state)
    last = state.get("server")
    order = sorted(CANDIDATE_SERVERS, key=lambda s: s != last)
    found = []
    for base in order:
        try:
            backend = Backend.detect(base, api_key)
            if not requested:
                return backend, pick_model(backend, None, state)
            found.append((backend, [m["name"] for m in backend.models()]))
        except BackendError:
            continue
    if not found:
        raise BackendError("no local model server found (tried " + ", ".join(order) + ")")
    for matches in (lambda n: n == requested, lambda n: requested.lower() in n.lower()):
        for backend, names in found:
            if name := next((n for n in names if matches(n)), None):
                return backend, name
    raise BackendError(f"model '{requested}' not found. Available: {', '.join(n for _, names in found for n in names)}")


def fallbacks_from_env(args):
    """Ordered (url, key, model) fallbacks: --fallback-* / LOCALCODE_FALLBACK_*, then LOCALCODE_FALLBACK2_* .. 9."""
    chain = [(args.fallback_url, args.fallback_api_key, args.fallback_model)]
    for i in range(2, 10):
        env = lambda k: os.environ.get(f"LOCALCODE_FALLBACK{i}_{k}")
        chain.append((env("URL"), env("API_KEY"), env("MODEL")))
    return [f for f in chain if f[0]]


def connect_fallback(fallbacks):
    """Pop fallbacks off the front until one connects; returns (backend, model). Raises if none do."""
    while fallbacks:
        url, key, model = fallbacks.pop(0)
        try:
            backend = Backend.detect(url, key)
            return backend, pick_model(backend, model, {})
        except BackendError as e:
            out(red(f"  [fallback {url} unavailable: {e}]"))
    raise BackendError("no fallback server reachable")


def model_table(models, current=None):
    for i, m in enumerate(models, 1):
        tags = []
        if m["tools"]:
            tags.append("tools")
        if m["thinking"]:
            tags.append("thinking")
        mark = green("*") if m["name"] == current else " "
        out(f" {mark}{i:>2}. {m['name']}  {dim(' '.join(filter(None, [m['size'], ','.join(tags)])))}")


def choose_model(models):
    out(bold("Pick a model:"))
    model_table(models)
    while True:
        try:
            ans = input("number> ").strip()
        except EOFError:
            sys.exit(0)
        if ans.isdigit() and 1 <= int(ans) <= len(models):
            return models[int(ans) - 1]["name"]


def read_user_input():
    prompt = "\001\033[1;36m\002› \001\033[0m\002" if TTY else "> "
    lines = [input(prompt)]
    while True:
        if lines[-1].endswith("\\"):
            lines[-1] = lines[-1][:-1]
            lines.append(input(dim("  ")))
        elif sys.stdin.isatty() and select.select([sys.stdin], [], [], 0.03)[0]:
            lines.append(input())  # rest of a multi-line paste
        else:
            break
    return "\n".join(lines).strip()


def handle_command(agent, line, state):
    cmd, _, arg = line.partition(" ")
    arg = arg.strip()
    if cmd in ("/exit", "/quit", "/q"):
        raise EOFError
    if cmd == "/help":
        out(HELP)
    elif cmd == "/clear":
        agent.messages.clear()
        agent.last_prompt_tokens = 0
        agent.session_started = False
        out(dim("  conversation cleared"))
    elif cmd == "/models":
        model_table(agent.backend.models(), agent.model)
    elif cmd == "/model":
        if not arg:
            out(f"  {agent.model}  {dim(f'ctx {agent.num_ctx}, think {agent.think}, native tools {agent.native_tools}')}")
            return
        models = agent.backend.models()
        name = models[int(arg) - 1]["name"] if arg.isdigit() and 1 <= int(arg) <= len(models) else \
            next((m["name"] for m in models if m["name"] == arg), None) or \
            next((m["name"] for m in models if arg.lower() in m["name"].lower()), None)
        if not name:
            out(red(f"  no model matching '{arg}'"))
            return
        agent.set_model(name)
        state.setdefault("models", {})[agent.backend.base] = name
        save_state(state)
        out(green(f"  switched to {name}") + dim(f" (ctx {agent.num_ctx})"))
        if agent.swap_warning():
            out(yellow("  " + agent.swap_warning()))
    elif cmd == "/think":
        if agent.think is None:
            out(dim("  this model has no reasoning toggle"))
        else:
            agent.think = not agent.think
            out(dim(f"  reasoning {'on' if agent.think else 'off'}"))
    elif cmd == "/yolo":
        agent.yolo = not agent.yolo
        out(yellow("  auto-approving all tools") if agent.yolo else dim("  asking before bash/write/edit"))
    elif cmd == "/ctx":
        if arg.isdigit():
            agent.ctx_override = agent.num_ctx = int(arg)
        out(dim(f"  context window: {agent.num_ctx} tokens"))
    elif cmd == "/compact":
        try:
            agent.compact(force=True)
            agent.save_session()
        except KeyboardInterrupt:
            out(yellow("  [interrupted - nothing summarised]"))
    elif cmd == "/resume":
        n = agent.resume_session()
        out(dim(f"  resumed {n} messages · cwd {agent.tools.cwd}" if n else "  no saved chat for this folder"))
    elif cmd == "/cd":
        p = agent.tools.path(arg or "~")
        if os.path.isdir(p):
            agent.tools.cwd = p
            out(dim(f"  cwd: {p}"))
        else:
            out(red(f"  not a directory: {p}"))
    else:
        out(red(f"  unknown command {cmd}") + dim(" (/help)"))


def main():
    ap = argparse.ArgumentParser(description="Coding agent for local models (Ollama / OpenAI-compatible).")
    ap.add_argument("prompt", nargs="*", help="run this prompt non-interactively and exit")
    ap.add_argument("-m", "--model", help="model name (substring ok)")
    ap.add_argument("-u", "--url", default=os.environ.get("LOCALCODE_URL"), help="server URL (default: auto-detect)")
    ap.add_argument("--api-key", default=os.environ.get("LOCALCODE_API_KEY"))
    ap.add_argument("--ctx", type=int, default=int(os.environ.get("LOCALCODE_CTX", 0)) or None, help=f"context window (default {DEFAULT_CTX}; {MAGNITUDE_CTX} on Magnitude)")
    ap.add_argument("--temperature", type=float, default=float(os.environ.get("LOCALCODE_TEMPERATURE") or DEFAULT_TEMPERATURE),
                    help=f"sampling temperature (default {DEFAULT_TEMPERATURE})")
    ap.add_argument("--resume", action="store_true", help="continue the saved chat for this folder")
    ap.add_argument("--yolo", action="store_true", help="don't ask before running commands or editing files")
    ap.add_argument("--no-think", action="store_true", help="disable model reasoning")
    ap.add_argument("--fallback-url", default=os.environ.get("LOCALCODE_FALLBACK_URL"), help="server to switch to if the main one errors")
    ap.add_argument("--fallback-api-key", default=os.environ.get("LOCALCODE_FALLBACK_API_KEY"))
    ap.add_argument("--fallback-model", default=os.environ.get("LOCALCODE_FALLBACK_MODEL"))
    ap.add_argument("--serve", type=int, metavar="PORT", help="serve a password-protected web UI on 127.0.0.1:PORT "
                                                              "(password from LOCALCODE_REMOTE_PASSWORD)")
    args = ap.parse_args()
    args.prompt = " ".join(args.prompt)
    args.fallbacks = fallbacks_from_env(args)

    state = load_state()
    try:
        try:
            backend, model = connect(args.url, args.api_key, args.model or os.environ.get("LOCALCODE_MODEL"), state)
        except BackendError as e:
            if not args.fallbacks:
                raise
            out(yellow(f"  [main server failed: {e} - trying fallbacks]"))
            backend, model = connect_fallback(args.fallbacks)
    except BackendError as e:
        out(red(f"localcode: {e}"))
        out(dim("Start Ollama (`ollama serve`) or LM Studio / llama.cpp, or pass --url."))
        sys.exit(1)
    state.setdefault("models", {})[backend.base] = model
    if backend.base in CANDIDATE_SERVERS:  # local only: never default to a remote server later
        state["server"] = backend.base
    save_state(state)

    if args.serve:
        return serve(args, backend, model)

    agent = Agent(backend, model, args)

    resumed = 0
    if args.resume or not args.prompt:  # one-shot runs only touch the saved chat when asked to
        agent.use_session(agent.tools.cwd)
    if args.resume:
        resumed = agent.resume_session()

    if args.prompt:
        agent.turn(args.prompt)
        return

    if readline:
        try:
            readline.read_history_file(HISTORY_FILE)
        except OSError:
            pass
        readline.set_history_length(1000)

    out(bold("localcode") + dim(f"  {model} · {backend.label()} · ctx {agent.num_ctx}"
                                + (" · thinking" if agent.think else "") + (" · yolo" if agent.yolo else "")))
    out(dim(f"  {agent.tools.cwd}  ·  /help for commands"))
    if resumed:
        out(dim(f"  resumed {resumed} messages"))
    elif os.path.exists(agent.session):
        out(dim("  a saved chat exists for this folder: /resume to continue it"))
    if agent.swap_warning():
        out(yellow("  " + agent.swap_warning()))
    while True:
        try:
            out("")
            line = read_user_input()
        except KeyboardInterrupt:
            out(dim("\n  (Ctrl-D or /exit to quit)"))
            continue
        except EOFError:
            out("")
            break
        if not line:
            continue
        if line.startswith("/") and not line.startswith("//"):
            try:
                handle_command(agent, line, state)
            except EOFError:
                break
            except BackendError as e:
                out(red(f"  {e}"))
            continue
        agent.turn(line)

    if readline:
        try:
            os.makedirs(CONFIG_DIR, exist_ok=True)
            readline.write_history_file(HISTORY_FILE)
        except OSError:
            pass


# ---------------------------------------------------------------- remote web UI

REMOTE_PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>localcode</title><style>
body{font:15px system-ui;margin:0;padding:10px;background:#111;color:#ddd}
input,select,textarea,button{font:inherit;background:#222;color:#ddd;border:1px solid #444;border-radius:6px;padding:8px}
pre{white-space:pre-wrap;word-break:break-word;font:13px ui-monospace,monospace;background:#000;padding:8px;
border-radius:6px;height:calc(100vh - 210px);overflow:auto;margin:8px 0}
textarea{width:100%;box-sizing:border-box;height:70px}.row{display:flex;gap:6px;flex-wrap:wrap;align-items:center}
</style>
<div id=login class=row><input id=pw type=password placeholder=password><button onclick=login()>Log in</button></div>
<div id=app hidden>
 <div class=row><select id=chat onchange="n=0;log.textContent='';poll()"></select>
  <input id=dir placeholder="folder (default: home)" size=14><label><input id=yolo type=checkbox>yolo</label>
  <button onclick=newChat()>New chat</button></div>
 <pre id=log></pre>
 <textarea id=msg placeholder="message"></textarea><button onclick=send() id=sendb>Send</button> <span id=st></span>
</div><script>
let n=0,timer;const $=id=>document.getElementById(id),log=$('log');
async function api(p,b){const r=await fetch('api/'+p,b?{method:'POST',body:JSON.stringify(b)}:{});
 if(r.status==401){$('login').hidden=false;$('app').hidden=true;throw 0}return r.json()}
async function login(){await fetch('api/login',{method:'POST',body:JSON.stringify({password:$('pw').value})});load()}
async function load(){const c=await api('chats');$('login').hidden=true;$('app').hidden=false;
 const cur=$('chat').value;$('chat').innerHTML=c.map(x=>`<option value=${x.id}>${x.title}</option>`).join('');
 if(cur)$('chat').value=cur;poll()}
async function newChat(){const r=await api('new',{dir:$('dir').value,yolo:$('yolo').checked});await load();
 $('chat').value=r.id;n=0;log.textContent='';poll()}
async function send(){if(!$('chat').value)await newChat();const t=$('msg').value.trim();if(!t)return;
 $('msg').value='';await api('send',{id:$('chat').value,text:t});poll()}
async function poll(){clearTimeout(timer);const id=$('chat').value;if(!id)return;
 const r=await api('chat?id='+id+'&since='+n);if(r.out){const end=log.scrollTop+log.clientHeight>=log.scrollHeight-20;
 log.textContent+=r.out;if(end)log.scrollTop=log.scrollHeight}n=r.n;$('st').textContent=r.running?'working…':'';
 $('sendb').disabled=r.running;if(r.running)timer=setTimeout(poll,1000)}
load().catch(()=>{});
</script>"""


class OutputSink:
    """Stands in for sys.stdout during a remote turn; collects plain text for the web UI."""

    def __init__(self, chat):
        self.chat = chat

    def write(self, s):
        self.chat["out"] += ANSI_RE.sub("", s).replace("\r", "")

    def flush(self):
        pass

    def isatty(self):
        return False


def serve(args, backend, model):
    import hmac
    import secrets
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    password = os.environ.get("LOCALCODE_REMOTE_PASSWORD")
    if not password:
        sys.exit("localcode: set LOCALCODE_REMOTE_PASSWORD to use --serve")
    global TTY
    TTY = False  # plain text for the browser; also keeps the Waiter spinner off
    tokens, chats = set(), {}
    turn_lock = threading.Lock()  # agents print to the shared sys.stdout, so one turn at a time

    def run_turn(chat, text):
        with turn_lock:
            real, sys.stdout = sys.stdout, OutputSink(chat)
            try:
                out(f"\n> {text}\n")
                chat["agent"].turn(text)
            except Exception as e:  # keep the server alive whatever the agent does
                out(f"[error: {e}]")
            finally:
                sys.stdout = real
                chat["running"] = False

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, code, body, ctype="application/json", headers=()):
            data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            for h in headers:
                self.send_header(*h)
            self.end_headers()
            self.wfile.write(data)

        def authed(self):
            m = re.search(r"lc_token=(\w+)", self.headers.get("Cookie", ""))
            return bool(m and m[1] in tokens)

        def do_GET(self):
            path, _, query = self.path.partition("?")
            q = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
            if path == "/":
                return self.reply(200, REMOTE_PAGE, "text/html; charset=utf-8")
            if not self.authed():
                return self.reply(401, {})
            if path == "/api/chats":
                return self.reply(200, [{"id": k, "title": c["title"]} for k, c in reversed(chats.items())])
            if path == "/api/chat" and q.get("id") in chats:
                c, since = chats[q["id"]], int(q.get("since", 0))
                return self.reply(200, {"out": c["out"][since:], "n": len(c["out"]), "running": c["running"]})
            self.reply(404, {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path == "/api/login":
                if hmac.compare_digest(str(body.get("password", "")).encode(), password.encode()):
                    tokens.add(t := secrets.token_hex(16))
                    return self.reply(200, {}, headers=[("Set-Cookie", f"lc_token={t}; HttpOnly; SameSite=Strict; "
                                                                       "Path=/; Max-Age=2592000")])
                time.sleep(1)  # slow down guessing
                return self.reply(401, {})
            if not self.authed():
                return self.reply(401, {})
            if self.path == "/api/new":
                folder = os.path.expanduser(body.get("dir") or "~")
                if not os.path.isdir(folder):
                    return self.reply(400, {"error": f"not a directory: {folder}"})
                a = argparse.Namespace(**{**vars(args), "prompt": "remote", "yolo": bool(body.get("yolo"))})
                agent = Agent(backend, model, a)
                agent.tools.cwd = folder
                cid = secrets.token_hex(4)
                title = f"{time.strftime('%H:%M')} {os.path.basename(folder) or folder}{' (yolo)' if a.yolo else ''}"
                chats[cid] = {"agent": agent, "title": title, "out": f"[{model} in {folder}]\n", "running": False}
                return self.reply(200, {"id": cid})
            if self.path == "/api/send" and body.get("id") in chats:
                c = chats[body["id"]]
                if c["running"]:
                    return self.reply(409, {})
                c["running"] = True
                threading.Thread(target=run_turn, args=(c, str(body.get("text", ""))), daemon=True).start()
                return self.reply(200, {})
            self.reply(404, {})

    srv = ThreadingHTTPServer(("127.0.0.1", args.serve), Handler)
    print(f"localcode web UI on http://127.0.0.1:{args.serve}  ({model})", file=sys.stderr, flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
