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
        self.read_files = []     # full paths read_file has shown
        self.task_text = None    # the task of the running loop
        # Optional tools that exist for this run. The agent loop sets it from
        # its tool scope; set it yourself when dispatching tools directly.
        self.extra_tools = set()
        # name -> {"description": ..., "parameters": ...}: what a tool says
        # about itself in this run, where that differs from the registry.
        self.tool_overrides = {}
        # Files in which edit_lines added or removed lines and that have not
        # been read since: the numbers the model holds for them are stale.
        self.renumbered = set()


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
    def __init__(self, name, description, parameters, func, optional=False):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.func = func
        # An optional tool is no part of "all tools": it exists only for an
        # agent whose tool scope names it.
        self.optional = optional


TOOL_REGISTRY = {}


def tool(name, description, parameters, optional=False):
    def decorator(func):
        TOOL_REGISTRY[name] = ToolSpec(name, description, parameters, func,
                                       optional)
        return func
    return decorator


def optional_tools(names):
    """The optional tools among these names."""
    return {name for name in names or ()
            if name in TOOL_REGISTRY and TOOL_REGISTRY[name].optional}


def _exists_for(ctx, spec):
    return not spec.optional or spec.name in (
        getattr(ctx, "extra_tools", None) or ())


def get_tool_specs(ctx=None):
    """Tool definitions as a model is offered them. Without a context these
    are the standard tools; a context adds the optional tools switched on
    for its run and applies its tool_overrides."""
    overrides = getattr(ctx, "tool_overrides", None) or {}
    specs = []
    for spec in TOOL_REGISTRY.values():
        if not _exists_for(ctx, spec):
            continue
        entry = {"name": spec.name, "description": spec.description,
                 "parameters": spec.parameters}
        entry.update(overrides.get(spec.name) or {})
        specs.append(entry)
    return specs


def execute_tool(ctx, call):
    spec = TOOL_REGISTRY.get(call.name)
    if spec is None or not _exists_for(ctx, spec):
        return "ERROR: unknown tool {!r}. Available tools: {}".format(
            call.name, ", ".join(sorted(
                name for name, known in TOOL_REGISTRY.items()
                if _exists_for(ctx, known))))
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
    if abs_path not in ctx.read_files:
        ctx.read_files.append(abs_path)
    ctx.renumbered.discard(_rel(ctx, abs_path))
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
    from .fileset import name_filter
    out = []
    cap = 2000
    wanted = name_filter(glob)
    kinds = {}          # extension -> files passed over by glob
    if recursive or (glob and "**" in glob):
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for fname in sorted(filenames):
                full = os.path.join(dirpath, fname)
                rel = os.path.relpath(full, base).replace(os.sep, "/")
                if not wanted(rel):
                    kind = os.path.splitext(fname)[1] or fname
                    kinds[kind] = kinds.get(kind, 0) + 1
                    continue
                out.append(rel)
                if len(out) >= cap:
                    break
            if len(out) >= cap:
                out.append("[truncated at {} entries]".format(cap))
                break
    else:
        for entry in sorted(os.listdir(base)):
            full = os.path.join(base, entry)
            label = entry + ("/" if os.path.isdir(full) and entry not in SKIP_DIRS else "")
            if not wanted(entry):
                kinds[label] = 0
                continue
            out.append(label)
    if not out and kinds:
        # Not the same as an empty folder; say what is there instead.
        there = sorted(kinds.items(), key=lambda item: (-item[1], item[0]))[:8]
        return "(no matches for {!r}; there are: {}{})".format(
            glob, ", ".join("{} {}".format(n, k) if n else k
                            for k, n in there),
            ", ..." if len(kinds) > 8 else "")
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
def search_files(ctx, pattern, path=".", glob=None, ignore_case=False, repo=None,
                 context=None, files_only=False, fixed=False):
    # The last three are optional extras; they are part of the tool's
    # definition only where the exploration features are on (search.FULL_SPEC).
    from . import search
    return search.run(ctx, pattern, path, glob, ignore_case, repo,
                      context, files_only, fixed)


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
    if count == 1 and path.lower().endswith(DOCUMENT_SUFFIXES):
        repeated = _repeated_part(text, old, new)
        if repeated:
            raise ToolFailure(
                "nothing was changed: new_string also contains {!r}, which "
                "already stands in the file {} old_string, so that part "
                "would be there twice. Put all the text you are replacing "
                "into old_string, or leave the part that stays out of "
                "new_string.".format(*repeated))
    new_text = text.replace(old, new) if replace_all \
        else text.replace(old, new, 1)
    data = _encode_text(new_text, codec, bom, "new_string")
    with open(abs_path, "wb") as fh:
        fh.write(data)
    _note_written(ctx, abs_path)
    n = count if replace_all else 1
    return "edited {} ({} replacement(s)); {} -> {} chars".format(
        _rel(ctx, abs_path), n, len(text), len(new_text))


DOCUMENT_SUFFIXES = (".md", ".markdown", ".txt")


def _repeated_part(text, old, new):
    """(line, "above" or "below") when an edit of a document would leave a
    part of it standing twice, else None. Models rewrite a whole section
    but name only a piece of it as the text to replace: new then starts
    with a heading old stands under, or with two lines from further up in
    old's section, or it ends in the same way with what follows old, up to
    and with the next heading. What stands in another section may be said
    again: an entry of a change log, a standing item of a report."""
    def lines(part):
        return [line.strip() for line in part.splitlines() if line.strip()]

    def headings(part, fenced):
        """Where in lines(part) the headings are - a `#` line inside a code
        block is a comment - and whether a code block is open at the end."""
        found = []
        for at, line in enumerate(lines(part)):
            if line.startswith(("```", "~~~")):
                fenced = not fenced
            elif line[0] == "#" and not fenced:
                found.append(at)
        return found, fenced

    def level(heading):
        return len(heading) - len(heading.lstrip("#"))

    def stands(pair, there):
        # Tables share their head rows; that is no sign of a repeat.
        return len(pair) == 2 and not pair[0].startswith("|") \
            and tuple(pair) in zip(there, there[1:])

    before, _, after = text.partition(old)
    above, below = lines(before), lines(after)
    given, replaced = lines(new), set(lines(old))
    if not given:
        return None
    first, last = given[0], given[-1]
    heads, fenced = headings(before, False)
    under = []          # the headings old stands under, the nearest first
    for at in reversed(heads):
        if not under or level(above[at]) < level(under[-1]):
            under.append(above[at])
    later, _ = headings(after, headings(old, fenced)[1])
    end = later[0] if later else len(below)
    if first not in replaced and (
            first in under
            or stands(given[:2], above[heads[-1] if heads else 0:])):
        return first[:80], "above"
    if last not in replaced and (last in below[end:end + 1]
                                 or stands(given[-2:], below[:end])):
        return last[:80], "below"
    return None


_LINE_NUMBER_RE = re.compile(r"^\s*(\d+)\s*:?\s*$")
_NUMBER_PREFIX_RE = re.compile(r"^\s*(\d+):(?: |$)")


def _edit_list(edits):
    """`edits` as a list. Models also send the list as a JSON string, or a
    single edit without the list around it."""
    if isinstance(edits, str):
        try:
            edits = json.loads(edits)
        except ValueError:
            raise ToolFailure("edits is a string that is not valid JSON; send "
                              "a list of {line, problem, text} objects")
    if isinstance(edits, dict):
        edits = [edits]
    if not isinstance(edits, list):
        raise ToolFailure("edits must be a list of {line, problem, text} "
                          "objects")
    return edits


def _line_number(value):
    """A line number as models write it: 12, "12", or "   12: " copied from
    a numbered listing. None when it is not one."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value == int(value):
        return int(value)
    if isinstance(value, str):
        match = _LINE_NUMBER_RE.match(value)
        if match:
            return int(match.group(1))
    return None


def check_line_edits(edits, total):
    """Sort line edits for a file of `total` lines into those that can be
    applied and those that cannot: ({line: text}, [(position, fault), ...]),
    positions counted from 1. Of several edits to one line the first counts.
    edit_lines applies nothing when there is a fault; a caller that would
    rather apply the sound ones can."""
    wanted, faults = {}, []
    for index, edit in enumerate(_edit_list(edits), 1):
        if not isinstance(edit, dict):
            faults.append((index, "not an object"))
            continue
        number = _line_number(edit.get("line"))
        new = edit.get("text")
        if number is None:
            faults.append((index, "line must be a line number, got "
                                  "{!r}".format(edit.get("line"))))
        elif not 1 <= number <= total:
            faults.append((index, "line {} does not exist (the file has {} "
                                  "lines)".format(number, total)))
        elif not isinstance(new, str):
            faults.append((index, "text must be a string (an empty one "
                                  "removes the line)"))
        elif number in wanted:
            faults.append((index, "line {} is listed twice".format(number)))
        else:
            # Told that '' removes a line, models also write the two quotes.
            wanted[number] = "" if new.strip() in ("''", '""') else new
    return wanted, faults


def _replacement_lines(text, number, old):
    """The lines one correction stands for. A line break closing the text is
    the line's own ending, not an extra empty line; and when the correction
    was copied together with its "  12: " listing prefixes, those go."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if text.endswith("\n"):
        text = text[:-1]
    parts = text.split("\n")
    first = _NUMBER_PREFIX_RE.match(parts[0])
    if not first or int(first.group(1)) != number \
            or _NUMBER_PREFIX_RE.match(old):
        return parts
    for offset, part in enumerate(parts):
        match = _NUMBER_PREFIX_RE.match(part)
        if match and int(match.group(1)) == number + offset:
            parts[offset] = part[match.end():]
    return parts


def apply_line_edits(text, wanted):
    """`text` with the lines in `wanted` ({line: replacement}, as
    check_line_edits returns it) replaced the way edit_lines does it: a
    replacement may hold several lines, '' removes the line, and every line
    keeps its own line ending. Returns (new text, number of lines changed,
    whether lines were added or removed)."""
    lines = text.splitlines(keepends=True)
    newline = _dominant_newline(text)
    changed, renumbered = 0, False
    for number, new in wanted.items():
        old = lines[number - 1]
        content = old.splitlines()[0]
        ending = old[len(content):]
        parts = [] if new == "" else _replacement_lines(new, number, content)
        replacement = newline.join(parts) + ending if parts else ""
        if replacement != old:
            lines[number - 1] = replacement
            changed += 1
            renumbered = renumbered or len(parts) != 1
    return "".join(lines), changed, renumbered


@tool("edit_lines",
      "Correct single lines of a text file and leave every other line "
      "untouched. Line numbers are the ones read_file shows. Send all "
      "corrections for the file in one call; after a call that adds or "
      "removes lines, read the file again before another.",
      {
          "type": "object",
          "properties": {
              "path": _PATH_SCHEMA,
              "edits": {
                  "type": "array",
                  # The shape is spelled out as well: not every server
                  # passes the item schema on to the model.
                  "description": "One object per line to change: "
                                 "{\"line\": number, \"problem\": \"what is "
                                 "wrong, in a few words\", \"text\": \"the "
                                 "corrected line\"}.",
                  "items": {
                      "type": "object",
                      "properties": {
                          "line": {"type": "integer",
                                   "description": "Number of the line to "
                                                  "replace."},
                          "problem": {"type": "string",
                                      "description": "What is wrong with "
                                                     "the line, in a few "
                                                     "words."},
                          "text": {"type": "string",
                                   "description": "The corrected line, "
                                                  "complete. May hold several "
                                                  "lines: to insert, repeat "
                                                  "the old line and add the "
                                                  "new ones. An empty string "
                                                  "removes the line."},
                      },
                      "required": ["line", "problem", "text"],
                  },
              },
              "repo": _REPO_SCHEMA,
          },
          "required": ["path", "edits"],
      }, optional=True)
def edit_lines(ctx, path, edits, repo=None):
    edits = _edit_list(edits)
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
    total = len(text.splitlines())
    rel = _rel(ctx, abs_path)
    if not edits:
        return "changed 0 of {} lines in {} (no edits given)".format(total, rel)
    if rel in ctx.renumbered:
        # Applying numbers from before the shift would change the wrong
        # lines without any sign of it, so this is refused, not warned about.
        raise ToolFailure(
            "the last edit_lines call added or removed lines in {}, so the "
            "line numbers you have are out of date. Read it with read_file, "
            "then send the edits with the numbers shown there.".format(rel))
    # Every edit is checked before any is applied: the numbers refer to one
    # listing of the file, so a call that is partly wrong changes nothing.
    wanted, faults = check_line_edits(edits, total)
    if faults:
        more = len(faults) - 8
        raise ToolFailure(
            "nothing was changed. Correct this and send all edits again: "
            + "; ".join("edit {}: {}".format(*fault) for fault in faults[:8])
            + ("; and {} more".format(more) if more > 0 else ""))
    new_text, changed, renumbered = apply_line_edits(text, wanted)
    same = len(wanted) - changed
    result = "changed {} of {} lines in {}".format(changed, total, rel)
    if same:
        result += " ({} edit(s) repeated the line as it was)".format(same)
    if not changed:
        return result
    data = _encode_text(new_text, codec, bom, "text")
    with open(abs_path, "wb") as fh:
        fh.write(data)
    _note_written(ctx, abs_path)
    if renumbered:
        # The file is not listed again here: most reviews end with this
        # call, and a second copy of the document would be read for nothing.
        ctx.renumbered.add(rel)
        result += (" The file now has {} lines and their numbers have "
                   "changed; read it again before editing more "
                   "lines.".format(len(new_text.splitlines())))
    return result


SECRET_NAME_RE = re.compile(
    r"(?:^|_)(?:(?:API)?KEY|SECRET|TOKEN|PAT)$|_(?:PASS|PWD)$|PASSW(?:OR)?D$|"
    r"PRIVATE_KEY", re.IGNORECASE)
# An address with a password in it: postgres://name:password@host/db
SECRET_VALUE_RE = re.compile(r"://[^/\s:@]*:[^/\s@]+@")


def withheld_variables(environ=None):
    """Names of environment variables commands do not get to see: whatever a
    command prints goes to the model. HARNESS_PASS_ENV names exceptions."""
    environ = os.environ if environ is None else environ
    passed = {name.strip().upper() for name in
              environ.get("HARNESS_PASS_ENV", "").split(",")}
    return sorted(name for name, value in environ.items()
                  if (SECRET_NAME_RE.search(name)
                      or SECRET_VALUE_RE.search(value))
                  and name.upper() not in passed)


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
    for name in withheld_variables(env):
        del env[name]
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


# What task_complete says about itself in a run that wants one-line summaries
# (put into ToolContext.tool_overrides). A long summary costs output time and
# is of no use where only the files a run leaves behind are read.
TASK_COMPLETE_SHORT = {
    "description": "Signal that the task is fully complete and verified. "
                   "One short line is enough.",
    "parameters": {
        "type": "object",
        "properties": {
            "summary": {"type": "string",
                        "description": "One short line, for example the path "
                                       "of the file written or changed."},
        },
        "required": ["summary"],
    },
}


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


# The exploration tools live in a module of their own; importing it here
# puts them in the registry with the rest.
from . import codetools  # noqa: E402,F401
