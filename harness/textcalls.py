"""Recover tool calls a model wrote into its reply text.

Some models answer with the call as text instead of using the tool-call
channel. A block is accepted only when it names a tool that was offered and
its arguments satisfy that tool's schema; everything else stays plain text.
What a model writes while thinking is never a call.
"""
import ast
import json
import re

_FENCE_RE = re.compile(r"```[ \t]*([A-Za-z_]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
_TAG_RE = re.compile(
    r"<(tool_call|tool_calls|function_call)>(.*?)(?:</\1>|\Z)", re.DOTALL)
_FUNCTION_TAG_RE = re.compile(
    r"<function=([A-Za-z_][\w.-]*)>(.*?)</function>", re.DOTALL)
_GEMMA_RE = re.compile(
    r"<start_function_call>\s*call:([A-Za-z_][\w.-]*)\s*(\{.*?\})\s*"
    r"(?:<end_function_call>|\Z)", re.DOTALL)
_GEMMA_PAIR_RE = re.compile(
    r"([A-Za-z_]\w*)\s*:\s*(<escape>.*?<escape>|[^,{}]+)", re.DOTALL)
_PREFIX_RE = re.compile(r"^\s*\[TOOL_CALLS\]\s*")
_THINK_RE = re.compile(r"<(think|thinking)>.*?(?:</\1>|\Z)",
                       re.DOTALL | re.IGNORECASE)
# <invoke name="read_file"><parameter name="path">a.py</parameter></invoke>
_INVOKE_RE = re.compile(
    r"<invoke\s+name=[\"']([A-Za-z_][\w.-]*)[\"']\s*>(.*?)</invoke>", re.DOTALL)
# One parameter each of that form and of <parameter=path>a.py</parameter>. A
# value ends where the next parameter or the call ends, so it may itself hold
# the closing tag.
_PARAMETER_RE = re.compile(
    r"\s*<parameter(?:=|\s+name=)[\"']?([\w.-]+)[\"']?\s*>(.*?)</parameter>"
    r"\s*(?=<parameter[=\s]|\Z)", re.DOTALL)
# [TOOL_CALLS]read_file[ARGS]{"path": "a.py"} and <|python_tag|>{"name": ...}
_ARGS_RE = re.compile(
    r"(?:\[TOOL_CALLS\])?\s*([A-Za-z_][\w.-]*)\s*\[ARGS\]\s*(?=\{)")
_PYTHON_TAG_RE = re.compile(r"<\|python_tag\|>\s*(?=\{)")

_NAME_KEYS = ("name", "tool", "tool_name")
_ARG_KEYS = ("arguments", "parameters", "args", "input", "tool_input")
_TYPES = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
}


def matches_schema(arguments, schema):
    """True when arguments carry every required key, no unknown key, and
    values of the declared types."""
    if not isinstance(arguments, dict):
        return False
    properties = (schema or {}).get("properties") or {}
    if any(key not in arguments for key in (schema or {}).get("required") or []):
        return False
    for key, value in arguments.items():
        if key not in properties:
            return False
        check = _TYPES.get(properties[key].get("type"))
        if check is not None and not check(value):
            return False
    return True


def _fit_types(arguments, schema):
    """Text formats carry every value as text: read "50" as the number and
    "true" as the boolean the schema asks for. What does not read as the
    declared type stays as it is and fails the schema check."""
    properties = (schema or {}).get("properties") or {}
    if not isinstance(arguments, dict):
        return arguments
    fitted = {}
    for key, value in arguments.items():
        kind = (properties.get(key) or {}).get("type")
        if isinstance(value, str) and kind in _TYPES and kind != "string":
            try:
                parsed = json.loads(value.strip().lower() if kind == "boolean"
                                    else value)
            except ValueError:
                parsed = value
            if _TYPES[kind](parsed):
                value = parsed
        fitted[key] = value
    return fitted


def _calls_from_json(obj):
    if isinstance(obj, list):
        out = []
        for item in obj:
            out.extend(_calls_from_json(item))
        return out
    if not isinstance(obj, dict):
        return []
    if isinstance(obj.get("tool_calls"), list):
        return _calls_from_json(obj["tool_calls"])
    function = obj.get("function")
    if isinstance(function, dict):
        obj = function
    name = function if isinstance(function, str) else None
    for key in _NAME_KEYS:
        if isinstance(obj.get(key), str):
            name = obj[key]
            break
    if not name:
        return []
    arguments = {}
    for key in _ARG_KEYS:
        if key in obj:
            arguments = obj[key]
            break
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except ValueError:
            return []
    return [(name, arguments)]


def _calls_from_json_text(text):
    try:
        return _calls_from_json(json.loads(text))
    except ValueError:
        return []


def _calls_from_python(text):
    """`name(key="value", n=3)` lines, as in a ```tool_code block."""
    try:
        tree = ast.parse(text.strip())
    except (SyntaxError, ValueError):
        return []
    out = []
    for node in tree.body:
        value = node.value if isinstance(node, ast.Expr) else None
        if not isinstance(value, ast.Call) or not isinstance(value.func, ast.Name) \
                or value.args:
            return []
        arguments = {}
        for keyword in value.keywords:
            if keyword.arg is None:
                return []
            try:
                arguments[keyword.arg] = ast.literal_eval(keyword.value)
            except (ValueError, SyntaxError):
                return []
        out.append((value.func.id, arguments))
    return out


def _gemma_arguments(body):
    try:
        parsed = json.loads(body)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        pass
    arguments = {}
    for key, raw in _GEMMA_PAIR_RE.findall(body.strip()[1:-1]):
        raw = raw.strip()
        if raw.startswith("<escape>"):
            arguments[key] = raw[len("<escape>"):-len("<escape>")]
            continue
        try:
            arguments[key] = json.loads(raw)
        except ValueError:
            arguments[key] = raw
    return arguments


def _tag_arguments(body):
    """The arguments inside a function or invoke tag: one JSON object, or
    one tag per parameter. None when it is neither."""
    try:
        return json.loads(body.strip() or "{}")
    except ValueError:
        pass
    arguments, end = {}, 0
    match = _PARAMETER_RE.match(body)
    while match:
        value = match.group(2)
        # The line breaks next to the tags belong to the format.
        value = value[1:] if value.startswith("\n") else value
        value = value[:-1] if value.endswith("\n") else value
        arguments[match.group(1)] = value
        end = match.end()
        match = _PARAMETER_RE.match(body, end)
    return arguments if arguments and not body[end:].strip() else None


def _calls_from_tags(text):
    calls = []
    for pattern in (_FUNCTION_TAG_RE, _INVOKE_RE):
        for match in pattern.finditer(text):
            arguments = _tag_arguments(match.group(2))
            if arguments is None:
                return []
            calls.append((match.group(1), arguments))
    return calls


def _json_at(text, start):
    """(value, end) of the JSON value that starts there, or (None, start)."""
    try:
        return json.JSONDecoder().raw_decode(text, start)
    except ValueError:
        return None, start


def _candidates(content):
    """Yield (format, span, [(name, arguments), ...]) for each call-like block."""
    for match in _TAG_RE.finditer(content):
        body = match.group(2).strip()
        yield "tag", match.span(), (_calls_from_json_text(body)
                                    or _calls_from_tags(body))
    for pattern in (_FUNCTION_TAG_RE, _INVOKE_RE):
        for match in pattern.finditer(content):
            yield "tag", match.span(), _calls_from_tags(match.group(0))
    for match in _ARGS_RE.finditer(content):
        arguments, end = _json_at(content, match.end())
        yield "args", (match.start(), end), (
            [(match.group(1), arguments)] if arguments is not None else [])
    for match in _PYTHON_TAG_RE.finditer(content):
        value, end = _json_at(content, match.end())
        yield "python_tag", (match.start(), end), _calls_from_json(value)
    for match in _GEMMA_RE.finditer(content):
        arguments = _gemma_arguments(match.group(2))
        yield "gemma", match.span(), (
            [(match.group(1), arguments)] if arguments is not None else [])
    for match in _FENCE_RE.finditer(content):
        language, body = match.group(1).lower(), match.group(2).strip()
        if language in ("", "json", "tool_call", "tool_calls", "tool"):
            yield "fenced_json", match.span(), _calls_from_json_text(body)
        elif language == "tool_code":
            yield "tool_code", match.span(), _calls_from_python(body)
    bare = _PREFIX_RE.sub("", content).strip()
    if bare[:1] in ("{", "["):
        yield "json", (0, len(content)), _calls_from_json_text(bare)


def recover_tool_calls(content, specs):
    """Find tool calls written as text.

    Returns (calls, remaining_text, formats): calls is a list of
    (name, arguments) pairs for offered tools with schema-valid arguments,
    remaining_text is the reply with the accepted blocks removed."""
    if not content or not specs:
        return [], content, []
    schemas = {spec["name"]: spec.get("parameters") or {} for spec in specs}
    blocks, formats = [], []
    thinking = [match.span() for match in _THINK_RE.finditer(content)]
    for fmt, span, calls in _candidates(content):
        if not calls or any(start < span[1] and span[0] < end
                            for (start, end), _ in blocks) \
                or any(start <= span[0] < end for start, end in thinking):
            continue
        calls = [(name, _fit_types(args, schemas.get(name)))
                 for name, args in calls]
        if not all(name in schemas and matches_schema(args, schemas[name])
                   for name, args in calls):
            continue
        blocks.append((span, calls))
        if fmt not in formats:
            formats.append(fmt)
    if not blocks:
        return [], content, []
    blocks.sort(key=lambda block: block[0])
    accepted, remaining, cursor = [], [], 0
    for (start, end), calls in blocks:
        accepted.extend(calls)
        remaining.append(content[cursor:start])
        cursor = end
    remaining.append(content[cursor:])
    return accepted, "".join(remaining).strip(), formats
