"""Built-in agent tools: files, search, patching, shell, git."""
import fnmatch
import json
import os
import re
import subprocess

from .policy import CommandPolicy  # noqa: F401  (re-exported for convenience)
from .providers import ToolCall
from .sandbox import Sandbox, SandboxViolation

SKIP_DIRS = {".git", ".hg", ".svn", "node_modules", "__pycache__",
             ".venv", "venv", ".tox", "dist", "build"}

DEFAULT_OUTPUT_CHARS = 16000
MAX_TOOL_OUTPUT_CHARS = 60000
DEFAULT_COMMAND_TIMEOUT = 120
MAX_COMMAND_TIMEOUT = 600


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
        if size > 2 * 1024 * 1024:
            raise ToolFailure("file too large for read_file ({} bytes); "
                              "read it in chunks via offset/limit.".format(size))
        with open(abs_path, "rb") as fh:
            chunk = fh.read(min(size, 8192))
            if b"\x00" in chunk:
                raise ToolFailure("binary file; refusing to display.")
            fh.seek(0)
            data = fh.read()
    except OSError as exc:
        raise ToolFailure("cannot read {}: {}".format(path, exc))

    text = data.decode("utf-8", errors="replace")
    lines = text.splitlines()
    total = len(lines)
    start = max(1, int(offset) if offset else 1)
    limit_val = int(limit) if limit else 800
    limit_val = max(1, min(limit_val, 2000))
    window = lines[start - 1:start - 1 + limit_val]
    if not window:
        raise ToolFailure("line range is empty (file has {} lines)".format(total))
    header = "[{} | {} total lines | showing {}-{}]".format(
        _rel(ctx, abs_path), total, start, start + len(window) - 1)
    body = "\n".join("{:>5}: {}".format(i, ln)
                     for i, ln in enumerate(window, start=start))
    footer = "" if start + len(window) > total else \
        "\n[...more lines; call again with offset={}]".format(start + len(window))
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
                if b"\x00" in raw:
                    continue
                text = raw.decode("utf-8", errors="replace")
            except OSError:
                continue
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
    with open(abs_path, "w", encoding="utf-8", newline="") as fh:
        fh.write(content)
    action = "overwrote" if existed else "created"
    return "{} {} ({} bytes)".format(action, _rel(ctx, abs_path), len(content))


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
    with open(abs_path, "r", encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    count = text.count(old_string)
    if count == 0:
        raise ToolFailure(
            "old_string not found in {}; re-read the file and copy exact text "
            "including whitespace/indentation.".format(_rel(ctx, abs_path)))
    if count > 1 and not replace_all:
        raise ToolFailure(
            "old_string occurs {} times in {}; add more surrounding context "
            "or set replace_all=true.".format(count, _rel(ctx, abs_path)))
    new_text = text.replace(old_string, new_string) if replace_all \
        else text.replace(old_string, new_string, 1)
    with open(abs_path, "w", encoding="utf-8", newline="") as fh:
        fh.write(new_text)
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
    budget = DEFAULT_COMMAND_TIMEOUT if timeout_sec is None else int(timeout_sec)
    budget = max(1, min(budget, MAX_COMMAND_TIMEOUT))
    env = dict(os.environ)
    prof = getattr(ctx, "profile", None)
    if prof is not None and getattr(prof, "env", None):
        env.update({str(k): str(v) for k, v in prof.env.items()})
    cwd = ctx.sandbox.root
    try:
        proc = subprocess.run(
            command, shell=True, cwd=cwd, capture_output=True,
            timeout=budget, env=env)
    except subprocess.TimeoutExpired:
        return "exit_code: TIMEOUT (killed after {}s)\n--- stdout ---\n(partial output lost)\n--- stderr ---\n(killed while waiting)".format(budget)
    except OSError as exc:
        return "ERROR: failed to spawn shell: {}".format(exc)
    stdout = proc.stdout.decode("utf-8", errors="replace") if proc.stdout else ""
    stderr = proc.stderr.decode("utf-8", errors="replace") if proc.stderr else ""
    parts = ["exit_code: {}".format(proc.returncode)]
    if stdout.strip():
        parts.append("--- stdout ---\n" + stdout.rstrip())
    if stderr.strip():
        parts.append("--- stderr ---\n" + stderr.rstrip())
    return "\n".join(parts)


@tool("run_command",
      "Execute a shell command (cmd.exe on Windows) with cwd pinned to the "
      "working directory. Use for tests/builds/git and other verification. "
      "Destructive commands are denied or require operator approval.",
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
