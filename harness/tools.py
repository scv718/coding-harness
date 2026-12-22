"""Built-in agent tools: files, search, patching, shell, git."""
import codecs
import fnmatch
import json
import locale
import os
import re
import signal
import subprocess
import sys
import time

from .policy import CommandPolicy  # noqa: F401  (re-exported for convenience)
from .providers import ToolCall
from .sandbox import Sandbox, SandboxViolation

SKIP_DIRS = {".git", ".hg", ".svn", "node_modules", "__pycache__",
             ".venv", "venv", ".tox", "dist", "build"}

DEFAULT_OUTPUT_CHARS = 16000
MAX_TOOL_OUTPUT_CHARS = 60000
DEFAULT_COMMAND_TIMEOUT = 120
MAX_COMMAND_TIMEOUT = 600
MAX_READ_BYTES = 20 * 1024 * 1024

IS_WINDOWS = os.name == "nt"
PLATFORM_NAME = "Windows" if IS_WINDOWS else (
    "macOS" if sys.platform == "darwin" else "Linux")
SHELL_NAME = "cmd.exe on Windows" if IS_WINDOWS else "/bin/sh"

# Byte-order marks that pin a file's encoding; kept as-is when writing back.
_BOMS = (
    (codecs.BOM_UTF8, "utf-8"),
    (codecs.BOM_UTF16_LE, "utf-16-le"),
    (codecs.BOM_UTF16_BE, "utf-16-be"),
)
# Tried in order when a file is not valid UTF-8 (override per project with
# fallback_encodings in .project-agent.toml).
DEFAULT_FALLBACK_ENCODINGS = ("cp949",)


def _truncate(text, limit):
    if len(text) <= limit:
        return text
    head = limit * 3 // 4
    tail = max(0, limit - head - 120)
    marker = "\n...[output truncated: {} of {} chars shown]...\n".format(
        head + tail, len(text))
    return text[:head] + marker + (text[-tail:] if tail else "")


class ToolContext:
    def __init__(self, sandbox, max_output_chars=DEFAULT_OUTPUT_CHARS,
                 default_command_timeout=DEFAULT_COMMAND_TIMEOUT):
        self.sandbox = sandbox
        self.max_output_chars = max(500, min(int(max_output_chars),
                                             MAX_TOOL_OUTPUT_CHARS))
        self.default_command_timeout = int(default_command_timeout)
        self.policy = None
        self.profile = None
        self.deadline = None  # wall-clock limit of the running loop, if any
        self.written_paths = []  # files this run created or changed


class UndecodableText(Exception):
    pass


def _fallback_encodings(ctx):
    profile = getattr(ctx, "profile", None)
    names = list(getattr(profile, "fallback_encodings", None) or
                 DEFAULT_FALLBACK_ENCODINGS)
    names.append(locale.getpreferredencoding(False))
    out = []
    for name in names:
        try:
            canonical = codecs.lookup(name).name
        except LookupError:
            continue
        if canonical not in out and canonical not in ("utf-8", "ascii"):
            out.append(canonical)
    return out


def _decode_text(raw, ctx):
    """Decode file bytes without losing any: returns (text, codec, bom).

    Raises UndecodableText for binary data or bytes no known encoding fits,
    so callers never write back a file they could only read approximately."""
    for bom, codec in _BOMS:
        if raw.startswith(bom):
            try:
                return raw[len(bom):].decode(codec), codec, bom
            except UnicodeDecodeError:
                raise UndecodableText("invalid {} data".format(codec))
    if b"\x00" in raw[:8192]:
        raise UndecodableText("binary file")
    try:
        return raw.decode("utf-8"), "utf-8", b""
    except UnicodeDecodeError:
        pass
    for codec in _fallback_encodings(ctx):
        try:
            return raw.decode(codec), codec, b""
        except UnicodeDecodeError:
            continue
    raise UndecodableText("not valid UTF-8 or {}".format(
        "/".join(_fallback_encodings(ctx)) or "any fallback encoding"))


def _encode_text(text, codec, bom, what):
    try:
        return bom + text.encode(codec)
    except UnicodeEncodeError as exc:
        raise ToolFailure(
            "{} has characters that cannot be stored in this file's encoding "
            "({}): {!r}. Use only characters that encoding supports.".format(
                what, codec, text[exc.start:exc.end][:20]))


def _dominant_newline(text):
    crlf = text.count("\r\n")
    return "\r\n" if crlf > text.count("\n") - crlf else "\n"


def _with_newline(text, newline):
    text = text.replace("\r\n", "\n")
    return text.replace("\n", "\r\n") if newline == "\r\n" else text


def _decode_output(data):
    """Command output: UTF-8 when valid, else the console code page."""
    if not data:
        return ""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    for codec in (("oem", "mbcs") if IS_WINDOWS
                  else (locale.getpreferredencoding(False),)):
        try:
            return data.decode(codec)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


class ToolSpec:
    def __init__(self, name, description, parameters, func):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.func = func


TOOL_REGISTRY = {}


def tool(name, description, parameters):
    def decorator(func):
        TOOL_REGISTRY[name] = ToolSpec(name, description, parameters, func)
        return func
    return decorator


def get_tool_specs():
    return [
        {"name": spec.name, "description": spec.description,
         "parameters": spec.parameters}
        for spec in TOOL_REGISTRY.values()
    ]


def execute_tool(ctx, call):
    spec = TOOL_REGISTRY.get(call.name)
    if spec is None:
        return "ERROR: unknown tool {!r}. Available tools: {}".format(
            call.name, ", ".join(sorted(TOOL_REGISTRY)))
    if getattr(call, "parse_error", False):
        return ("ERROR: your previous arguments were not valid JSON. "
                "Re-send the tool call with properly escaped JSON arguments.")
    try:
        result = spec.func(ctx, **call.arguments)
        return _truncate(str(result), ctx.max_output_chars)
    except SandboxViolation as exc:
        return "ERROR: {}".format(exc)
    except ToolFailure as exc:
        return "ERROR: {}".format(exc)
    except TypeError as exc:
        return ("ERROR: bad arguments for {}: {}. Check the parameter "
                "schema and retry.".format(call.name, exc))
    except Exception as exc:
        return "ERROR: {}: {}".format(type(exc).__name__, exc)


def dispatch_tool(ctx, name, arguments=None):
    """Accepts either a ToolCall or (name, dict|json-string) arguments."""
    if isinstance(name, ToolCall):
        return execute_tool(ctx, name)
    return dispatch_tool_by_name(ctx, name, arguments)


def dispatch_tool_by_name(ctx, name, arguments):
    """Legacy-style dispatch: dispatch_tool_by_name(ctx, 'tool', {..} | json-str)."""
    if isinstance(arguments, str):
        stripped = arguments.strip()
        try:
            parsed = json.loads(stripped) if stripped else {}
        except ValueError as exc:
            return "ERROR: arguments are not valid JSON: {}".format(exc)
    else:
        parsed = arguments
    return execute_tool(ctx, ToolCall("local-{}".format(name), name, parsed))


class ToolFailure(Exception):
    pass


_PATH_SCHEMA = {
    "type": "string",
    "description": "Relative path inside the working directory "
                   "(absolute paths inside it are also accepted).",
}

_REPO_SCHEMA = {
    "type": "string",
    "description": "Optional registered repository name from the workspace "
                   "config; omit for the primary working directory.",
}


@tool("read_file",
      "Read a text file inside the working directory. Returns numbered lines.",
      {
          "type": "object",
          "properties": {
              "path": _PATH_SCHEMA,
              "offset": {"type": "integer",
                         "description": "1-based line to start from."},
              "limit": {"type": "integer",
                        "description": "Max lines to return (default 800, cap 2000)."},
              "repo": _REPO_SCHEMA,
          },
          "required": ["path"],
      })
def read_file(ctx, path, offset=None, limit=None, repo=None):
    abs_path = ctx.sandbox.resolve(path, must_exist=True, repo=repo)
    if os.path.isdir(abs_path):
        raise ToolFailure("{} is a directory; use list_files.".format(path))
    try:
        size = os.path.getsize(abs_path)
        if size > MAX_READ_BYTES:
            raise ToolFailure("file too large for read_file ({} bytes); "
                              "use search_files or a command instead.".format(size))
        with open(abs_path, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        raise ToolFailure("cannot read {}: {}".format(path, exc))

    note = ""
    try:
        text, codec, bom = _decode_text(data, ctx)
        if codec != "utf-8" or bom:
            note = " | {}{}".format(codec, " with BOM" if bom else "")
    except UndecodableText as exc:
        if b"\x00" in data[:8192]:
            raise ToolFailure("binary file; refusing to display.")
        text = data.decode("utf-8", errors="replace")
        note = " | {}; shown with replacement characters".format(exc)
    lines = text.splitlines()
    total = len(lines)
    start = max(1, int(offset) if offset else 1)
    limit_val = int(limit) if limit else 800
    limit_val = max(1, min(limit_val, 2000))
    window = lines[start - 1:start - 1 + limit_val]
    if not window:
        raise ToolFailure("line range is empty (file has {} lines)".format(total))
    header = "[{} | {} total lines | showing {}-{}{}]".format(
        _rel(ctx, abs_path), total, start, start + len(window) - 1, note)
    body = "\n".join("{:>5}: {}".format(i, ln)
                     for i, ln in enumerate(window, start=start))
    footer = "" if start + len(window) > total else \
        "\n[...more lines; call again with offset={}]".format(start + len(window))
    ctx.sandbox.note_read(abs_path)
    return header + "\n" + body + footer


@tool("list_files",
      "List files/directories under a path inside the working directory.",
      {
          "type": "object",
          "properties": {
              "path": {"type": "string",
                       "description": "Directory to list (default '.')."},
              "recursive": {"type": "boolean",
                            "description": "Walk subdirectories (default false)."},
              "glob": {"type": "string",
                       "description": "fnmatch filter on filenames, e.g. '*.py'."},
              "repo": _REPO_SCHEMA,
          },
      })
def list_files(ctx, path=".", recursive=False, glob=None, repo=None):
    base = ctx.sandbox.resolve(path or ".", must_exist=True, repo=repo)
    if not os.path.isdir(base):
        raise ToolFailure("not a directory: {}".format(path))
    out = []
    cap = 2000
    if recursive:
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for fname in sorted(filenames):
                full = os.path.join(dirpath, fname)
                if glob and not fnmatch.fnmatch(fname, glob):
                    continue
                rel = os.path.relpath(full, base)
                out.append(rel.replace(os.sep, "/"))
                if len(out) >= cap:
                    break
            if len(out) >= cap:
                out.append("[truncated at {} entries]".format(cap))
                break
    else:
        for entry in sorted(os.listdir(base)):
            full = os.path.join(base, entry)
            label = entry + ("/" if os.path.isdir(full) and entry not in SKIP_DIRS else "")
            if glob and not fnmatch.fnmatch(entry, glob):
                continue
            out.append(label)
    if not out:
        return "(no matches)"
    return "\n".join(out)


@tool("search_files",
      "Regex-search text files under a path. Returns 'path:line: match'.",
      {
          "type": "object",
          "properties": {
              "pattern": {"type": "string",
                          "description": "Python regular expression."},
              "path": {"type": "string", "description": "Where to search (default '.')."},
              "glob": {"type": "string",
                       "description": "Only files matching this wildcard, e.g. '*.py'."},
              "ignore_case": {"type": "boolean"},
              "repo": _REPO_SCHEMA,
          },
          "required": ["pattern"],
      })
def search_files(ctx, pattern, path=".", glob=None, ignore_case=False, repo=None):
    flags = re.IGNORECASE if ignore_case else 0
    try:
        rx = re.compile(pattern, flags)
    except re.error as exc:
        raise ToolFailure("invalid regex: {}".format(exc))
    base = ctx.sandbox.resolve(path or ".", must_exist=True, repo=repo)
    hits = []
    scanned = 0
    hit_cap = 150
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fname in sorted(filenames):
            if glob and not fnmatch.fnmatch(fname, glob):
                continue
            full = os.path.join(dirpath, fname)
            scanned += 1
            if scanned > 20000:
                return "\n".join(hits + ["[stopped: scanned 20000 files]"])
            try:
                if os.path.getsize(full) > 1_000_000:
                    continue
                with open(full, "rb") as fh:
                    raw = fh.read()
            except OSError:
                continue
            try:
                text = _decode_text(raw, ctx)[0]
            except UndecodableText:
                if b"\x00" in raw:
                    continue
                text = raw.decode("utf-8", errors="replace")
            rel = os.path.relpath(full, base).replace(os.sep, "/")
            for lineno, line in enumerate(text.splitlines(), 1):
                if rx.search(line):
                    line = line.strip()
                    if len(line) > 300:
                        line = line[:300] + "..."
                    hits.append("{}:{}: {}".format(rel, lineno, line))
                    if len(hits) >= hit_cap:
                        return "\n".join(hits + [
                            "[stopped: reached {} match cap]".format(hit_cap)])
    if not hits:
        return "no matches for {!r} (scanned {} files)".format(pattern, scanned)
    return "\n".join(hits)


@tool("write_file",
      "Create a new file or fully overwrite an existing one.",
      {
          "type": "object",
          "properties": {
              "path": _PATH_SCHEMA,
              "content": {"type": "string"},
              "repo": _REPO_SCHEMA,
          },
          "required": ["path", "content"],
      })
def write_file(ctx, path, content, repo=None):
    if not isinstance(content, str):
        raise ToolFailure("content must be a string")
    abs_path = ctx.sandbox.writable_path(path, repo=repo)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    existed = os.path.exists(abs_path)
    codec, bom = "utf-8", b""
    if existed:
        # Keep the encoding and line endings the file already uses.
        try:
            with open(abs_path, "rb") as fh:
                old_text, codec, bom = _decode_text(fh.read(), ctx)
            if old_text:
                content = _with_newline(content, _dominant_newline(old_text))
        except (OSError, UndecodableText):
            pass
    data = _encode_text(content, codec, bom, "content")
    with open(abs_path, "wb") as fh:
        fh.write(data)
    _note_written(ctx, abs_path)
    action = "overwrote" if existed else "created"
    return "{} {} ({} bytes)".format(action, _rel(ctx, abs_path), len(data))


@tool("edit_file",
      "Exact-string replacement edit. old_string must match the file exactly "
      "(copy it from read_file output). Use replace_all only when intended.",
      {
          "type": "object",
          "properties": {
              "path": _PATH_SCHEMA,
              "old_string": {"type": "string",
                             "description": "Exact existing text to find."},
              "new_string": {"type": "string",
                             "description": "Replacement text ('' deletes)."},
              "replace_all": {"type": "boolean"},
              "repo": _REPO_SCHEMA,
          },
          "required": ["path", "old_string", "new_string"],
      })
def edit_file(ctx, path, old_string, new_string, replace_all=False, repo=None):
    if not isinstance(old_string, str) or not isinstance(new_string, str):
        raise ToolFailure("old_string/new_string must be strings")
    if old_string == "":
        raise ToolFailure("old_string must be non-empty; use write_file to create files.")
    abs_path = ctx.sandbox.writable_path(path, repo=repo)
    if not os.path.isfile(abs_path):
        raise ToolFailure("file not found: {}; use read_file first.".format(path))
    with open(abs_path, "rb") as fh:
        raw = fh.read()
    try:
        text, codec, bom = _decode_text(raw, ctx)
    except UndecodableText as exc:
        raise ToolFailure("cannot edit {}: {}; refusing to rewrite it.".format(
            _rel(ctx, abs_path), exc))
    # read_file shows lines joined by "\n", so match in the file's own line
    # endings (its dominant style first) and leave every other byte alone.
    dominant = _dominant_newline(text)
    count = 0
    for newline in (dominant, "\n" if dominant == "\r\n" else "\r\n"):
        old = _with_newline(old_string, newline)
        new = _with_newline(new_string, newline)
        count = text.count(old)
        if count:
            break
    if count == 0:
        raise ToolFailure(
            "old_string not found in {}; re-read the file and copy exact text "
            "including whitespace/indentation.".format(_rel(ctx, abs_path)))
    if count > 1 and not replace_all:
        raise ToolFailure(
            "old_string occurs {} times in {}; add more surrounding context "
            "or set replace_all=true.".format(count, _rel(ctx, abs_path)))
    new_text = text.replace(old, new) if replace_all \
        else text.replace(old, new, 1)
    data = _encode_text(new_text, codec, bom, "new_string")
    with open(abs_path, "wb") as fh:
        fh.write(data)
    _note_written(ctx, abs_path)
    n = count if replace_all else 1
    return "edited {} ({} replacement(s)); {} -> {} chars".format(
        _rel(ctx, abs_path), n, len(text), len(new_text))


def run_command_internal(ctx, command, timeout_sec=None):
    pol = getattr(ctx, "policy", None)
    if pol is not None:
        decision = pol.check(command)
        if not decision.allowed:
            return ("ERROR: command denied by policy [{}]. Choose a safer "
                    "approach.".format(decision.reason))
        if decision.needs_approval:
            if not pol.approve(command):
                return ("ERROR: command requires operator approval [{}] and "
                        "was not granted. Continue without it.".format(decision.reason))
    budget = (getattr(ctx, "default_command_timeout", DEFAULT_COMMAND_TIMEOUT)
              if timeout_sec is None else int(timeout_sec))
    budget = max(1, min(budget, MAX_COMMAND_TIMEOUT))
    deadline = getattr(ctx, "deadline", None)
    if deadline is not None:
        budget = max(1, min(budget, int(deadline - time.time())))
    env = dict(os.environ)
    prof = getattr(ctx, "profile", None)
    if prof is not None and getattr(prof, "env", None):
        env.update({str(k): str(v) for k, v in prof.env.items()})
    try:
        code, out, err = _run_shell(command, ctx.sandbox.root, env, budget)
    except OSError as exc:
        return "ERROR: failed to spawn shell: {}".format(exc)
    stdout = _decode_output(out)
    stderr = _decode_output(err)
    if code is None:
        parts = ["exit_code: TIMEOUT (killed after {}s)".format(budget)]
    else:
        parts = ["exit_code: {}".format(code)]
    if stdout.strip():
        parts.append("--- stdout ---\n" + stdout.rstrip())
    if stderr.strip():
        parts.append("--- stderr ---\n" + stderr.rstrip())
    return "\n".join(parts)


def _kill_tree(proc):
    """Stop a shell and everything it started, not just the shell itself."""
    try:
        if IS_WINDOWS:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           capture_output=True, timeout=15)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        proc.kill()
    except OSError:
        pass


def _run_shell(command, cwd, env, timeout):
    """Run through the shell; returns (exit code or None on timeout, out, err)."""
    extra = {} if IS_WINDOWS else {"start_new_session": True}
    proc = subprocess.Popen(
        command, shell=True, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, **extra)
    try:
        out, err = proc.communicate(timeout=timeout)
        return proc.returncode, out, err
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        try:
            out, err = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            out, err = b"", b""
        return None, out, err
    except BaseException:
        _kill_tree(proc)
        raise


@tool("run_command",
      "Execute a shell command ({}) with cwd pinned to the working directory. "
      "Use for tests/builds/git and other verification. No stdin is attached, "
      "so interactive prompts fail. Destructive commands are denied or "
      "require operator approval.".format(SHELL_NAME),
      {
          "type": "object",
          "properties": {
              "command": {"type": "string",
                          "description": "The command line to run."},
              "timeout_sec": {"type": "integer",
                              "description": "Kill the command after N seconds (max {}).".format(MAX_COMMAND_TIMEOUT)},
          },
          "required": ["command"],
      })
def run_command(ctx, command, timeout_sec=None):
    if not isinstance(command, str) or not command.strip():
        raise ToolFailure("command must be a non-empty string")
    return run_command_internal(ctx, command, timeout_sec)


def _git_cmd(ctx, args, repo=None):
    root = ctx.sandbox.resolve(".", must_exist=True, repo=repo)
    return run_command_internal(
        ctx, 'git -C "{}" --no-pager {}'.format(root, args))


@tool("git_status",
      "Run `git status` in the working directory (read-only).",
      {
          "type": "object",
          "properties": {"repo": _REPO_SCHEMA},
      })
def git_status(ctx, repo=None):
    return _git_cmd(ctx, "status", repo=repo)


@tool("git_diff",
      "Run `git diff` in the working directory (read-only) to inspect changes.",
      {
          "type": "object",
          "properties": {
              "staged": {"type": "boolean",
                         "description": "Show staged changes instead (default false)."},
              "repo": _REPO_SCHEMA,
          },
      })
def git_diff(ctx, staged=False, repo=None):
    return _git_cmd(ctx, "diff --cached" if staged else "diff", repo=repo)


@tool("task_complete",
      "Signal that the task is fully complete and verified. Provide a summary.",
      {
          "type": "object",
          "properties": {
              "summary": {"type": "string",
                          "description": "What was changed and how it was verified."},
          },
          "required": ["summary"],
      })
def task_complete(ctx, summary):
    return "task_complete acknowledged"


def _note_written(ctx, abs_path):
    rel = _rel(ctx, abs_path)
    if rel not in ctx.written_paths:
        ctx.written_paths.append(rel)


def _rel(ctx, abs_path):
    roots = [ctx.sandbox.root] + [e["root"] for e in ctx.sandbox.repos.values()]
    for root in roots:
        try:
            rel = os.path.relpath(abs_path, root)
        except ValueError:
            continue
        if not rel.startswith(".."):
            return rel.replace(os.sep, "/")
    return str(abs_path)
