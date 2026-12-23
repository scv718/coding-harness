"""Outlines of source files: the classes, functions, methods and the like a
file defines, each with its kind, enclosing scope and line.

Nothing here type-checks or resolves anything. Python is read with `ast`.
The brace languages (Java, TypeScript/JavaScript) are read by blanking out
comments and string contents first and then walking the braces, looking at
the words in front of each `{` or `;` - not by running patterns over the raw
text, where a keyword inside a comment or a string would count.

Adding a language is one function. It receives a Source whose `code` is the
file with comments and strings blanked (same offsets as the text) and calls
`add` for what it finds:

    @language("go", ".go", syntax="c")
    def _go(src):
        for m in re.finditer(r"^func\\s+(?:\\([^)]*\\)\\s*)?(\\w+)", src.code, re.M):
            src.add("function", m.group(1), m.start(1))
"""
import ast
import bisect
import re
import warnings

SIG_CHARS = 160

LANGUAGES = {}      # file extension -> Language


class Language:
    def __init__(self, name, syntax, func):
        self.name = name
        self.syntax = syntax
        self.func = func


def language(name, *extensions, syntax="c"):
    def decorator(func):
        for extension in extensions:
            LANGUAGES[extension] = Language(name, syntax, func)
        return func
    return decorator


def language_of(path):
    dot = path.rfind(".")
    return LANGUAGES.get(path[dot:].lower()) if dot >= 0 else None


# The line breaks of str.splitlines, which numbers the lines read_file and
# search_files show; `ast` counts only the first three of them.
_LINE_END = re.compile("\r\n|[\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]")
_PY_LINE_END = re.compile("\r\n|[\n\r]")
_ODD_LINE_END = re.compile("[\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]")


def line_starts(text):
    """Where each line of `text` starts, numbered as read_file shows it."""
    return [0] + [m.end() for m in _LINE_END.finditer(text)]


class Source:
    """One file being outlined."""

    def __init__(self, text, path="", syntax="c"):
        self.text = text
        self.path = path
        self.values = []        # where blanked JavaScript literals end
        self.code = mask(text, syntax, self.values)
        self.symbols = []       # [kind, name, scope, line, end, sig, extra]
        self.package = ""       # Java package, Python/JS module path
        self.note = ""          # set when the outline is a best effort
        self._starts = None

    def line(self, offset):
        if self._starts is None:
            self._starts = line_starts(self.text)
        return bisect.bisect_right(self._starts, offset)

    def add(self, kind, name, offset=None, scope="", line=None, end=None,
            extra=""):
        """Record a definition; returns its index (to set the end later)."""
        if line is None:
            line = self.line(offset)
        self.symbols.append([kind, name, scope, line, end, "", extra])
        return len(self.symbols) - 1


# ------------------------------------------------------------------ masking

_NOT_NEWLINE = re.compile(r"[^\n]")


def _blank(text):
    return _NOT_NEWLINE.sub(" ", text)


def _blank_match(match):
    return _NOT_NEWLINE.sub(" ", match.group(0))


_C_SKIP = re.compile(
    r'//[^\n]*|/\*.*?\*/|"""(?:\\.|[^\\])*?"""'
    r'|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', re.S)
_PY_SKIP = re.compile(
    r'#[^\n]*'
    r'|(?i:[rbuf]{0,2})("""|\'\'\')(?:\\.|[^\\])*?\1'
    r'|(?i:[rbuf]{0,2})"(?:\\.|[^"\\\n])*"'
    r'|(?i:[rbuf]{0,2})\'(?:\\.|[^\'\\\n])*\'', re.S)
_SQL_SKIP = re.compile(
    r"--[^\n]*|/\*.*?\*/|'(?:''|[^'])*'|\$(\w*)\$.*?\$\1\$", re.S)
_XML_SKIP = re.compile(r"<!--.*?-->", re.S)

_JS_NEXT = re.compile(
    r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"'
    r"|(?<![\w$])'(?:\\.|[^'\\\n])*'|`|/|[{}]", re.S)
_JS_TEMPLATE = re.compile(r"\\.|`|\$\{", re.S)
# Words after which a "/" starts a regular expression, not a division.
_REGEX_AFTER = {"return", "typeof", "case", "do", "else", "in", "of", "new",
                "delete", "void", "throw", "yield", "await", "instanceof"}


def _regex_span(text, at):
    """(end of body, end of literal) when the "/" at `at` starts a regular
    expression literal, else None."""
    if text[at + 1:at + 2] in ("", " ", "=", ">", "\n", "\r"):
        return None
    j = at - 1
    while j >= 0 and text[j] in " \t\r\n":
        j -= 1
    if j >= 0:
        before = text[j]
        if before.isalnum() or before in "_$":
            k = j
            while k >= 0 and (text[k].isalnum() or text[k] in "_$"):
                k -= 1
            if text[k + 1:j + 1] not in _REGEX_AFTER:
                return None
        elif before not in "(,=:[!&|?{;+-*%~^>":
            return None
    i, n, in_class = at + 1, len(text), False
    while i < n:
        ch = text[i]
        if ch == "\n":
            return None
        if ch == "\\":
            i += 2
            continue
        if ch == "[":
            in_class = True
        elif ch == "]":
            in_class = False
        elif ch == "/" and not in_class:
            end = i + 1
            while end < n and text[end].isalpha():
                end += 1
            return i, end
        i += 1
    return None


def _mask_js(text, values=None):
    """JavaScript/TypeScript with comments, strings, template text and
    regular expression literals blanked. Code inside `${...}` of a template
    stays, without the braces around it. `values` collects where each
    blanked string, template and regular expression ends: nothing of them
    is left in the result, but a statement can end with one."""
    out = []
    ends = [] if values is None else values
    state = {"last": 0}
    templates = []      # brace depth inside each open ${ ... }
    n = len(text)

    def blank(a, b):
        out.append(text[state["last"]:a])
        out.append(_blank(text[a:b]))
        state["last"] = b

    def template(start, at):
        """Blank template text from `start`; `at` is where to look on from.
        Returns where ordinary code resumes."""
        while True:
            m = _JS_TEMPLATE.search(text, at)
            if m is None:
                blank(start, n)
                return n
            if m.group(0) == "`":
                blank(start, m.end())
                ends.append(m.end())
                return m.end()
            if m.group(0) == "${":
                blank(start, m.end())
                templates.append(0)
                return m.end()
            at = m.end()

    pos = 0
    while pos < n:
        m = _JS_NEXT.search(text, pos)
        if m is None:
            break
        found = m.group(0)
        first = found[0]
        start, pos = m.start(), m.end()
        if first == "{":
            if templates:
                templates[-1] += 1
        elif first == "}":
            if templates:
                if templates[-1] == 0:
                    templates.pop()
                    pos = template(start, pos)
                else:
                    templates[-1] -= 1
        elif first == "`":
            pos = template(start, pos)
        elif found == "/":
            span = _regex_span(text, start)
            if span is not None:
                blank(start, span[1])
                pos = span[1]
                ends.append(pos)
        else:
            blank(start, pos)       # a comment or a string
            if first != "/":
                ends.append(pos)
    out.append(text[state["last"]:])
    return "".join(out)


_SCRIPT_RE = re.compile(r"<script\b[^>]*>(.*?)</script\s*>", re.S | re.I)
_STYLE_RE = re.compile(r"<style\b[^>]*>.*?</style\s*>", re.S | re.I)
_MARKUP_EXPR = re.compile(
    r"\{\{(.*?)\}\}|\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}"
    r"|(?:[\s\"'](?:v-[\w-]+|[:@#][\w.-]+|on:[\w|]+|bind:[\w]+|use:[\w]+)"
    r"(?::[\w.-]+)?\s*=\s*)\"([^\"]*)\"", re.S)


def _script_only(text, values=None):
    """A component file (Vue, Svelte) with everything outside its script
    blocks blanked and the script blocks masked as JavaScript."""
    out = [_blank(text)]
    code = list(out[0])
    for m in _SCRIPT_RE.finditer(text):
        ends = []
        code[m.start(1):m.end(1)] = _mask_js(m.group(1), ends)
        if values is not None:
            values.extend(m.start(1) + end for end in ends)
    return "".join(code)


def _mask_markup(text):
    """What counts as code in a component file when looking for references:
    the script blocks, and in the markup only the expressions (`{...}`,
    `{{...}}` and the values of directive attributes)."""
    code = list(_script_only(text))
    covered = [(m.start(), m.end()) for m in _SCRIPT_RE.finditer(text)]
    covered += [(m.start(), m.end()) for m in _STYLE_RE.finditer(text)]
    covered += [(m.start(), m.end()) for m in _XML_SKIP.finditer(text)]
    for m in _MARKUP_EXPR.finditer(text):
        if any(a <= m.start() < b for a, b in covered):
            continue
        for group in (1, 2, 3):
            if m.group(group) is not None:
                a, b = m.span(group)
                code[a:b] = _C_SKIP.sub(_blank_match, text[a:b])
    return "".join(code)


def mask(text, syntax, values=None):
    """The text with comments and string contents replaced by spaces, line
    breaks kept, so offsets and line numbers still fit."""
    if syntax == "js":
        return _mask_js(text, values)
    if syntax == "py":
        return _PY_SKIP.sub(_blank_match, text)
    if syntax == "sql":
        return _SQL_SKIP.sub(_blank_match, text)
    if syntax == "xml":
        return _XML_SKIP.sub(_blank_match, text)
    if syntax == "markup":
        return _mask_markup(text)
    if syntax == "c":
        return _C_SKIP.sub(_blank_match, text)
    return text


# ------------------------------------------------------- walking the braces

_STRUCT = re.compile(r"[{}()\[\];,]")
_WORD = re.compile(r"[A-Za-z_$][\w$]*\Z")


class _Frame:
    __slots__ = ("kind", "name", "sym", "start", "depth", "flag", "level",
                 "keep", "seen")

    def __init__(self, kind, name="", sym=None, flag=False, keep=False):
        self.kind = kind
        self.name = name
        self.sym = sym          # index of the symbol this block belongs to
        self.start = 0          # where the statement being read began
        self.depth = 0          # open ( and [ in that statement
        self.flag = flag        # per-language marker
        self.level = 0
        self.keep = keep        # closing it does not end the statement
        self.seen = -1          # start of a statement already recorded


def _tokens(code, start, end, pattern):
    return [(m.group(0), m.start()) for m in pattern.finditer(code, start, end)]


def _walk_braces(src, code, rules):
    """Follow the block structure of `code`. `rules` decides what each `{`
    opens from the text in front of it (rules.open), is told about every
    statement ended by `;` - or by `,` where rules.comma says commas
    separate - (rules.statement) and about what is left when a block closes
    (rules.close)."""
    frames = [_Frame("file")]
    for m in _STRUCT.finditer(code):
        ch = m.group(0)
        pos = m.start()
        frame = frames[-1]
        if ch == "{":
            if frame.kind == "opaque":
                new = _Frame("opaque")
            else:
                new = rules.open(src, code, frames, pos, frame.depth > 0)
            new.start = m.end()
            new.level = frame.level + 1
            frames.append(new)
        elif ch == "}":
            if len(frames) == 1:
                continue
            if frame.kind != "opaque":
                rules.close(src, code, frames, pos)
            frames.pop()
            if frame.sym is not None:
                src.symbols[frame.sym][4] = src.line(pos)
            parent = frames[-1]
            if parent.depth == 0 and not frame.keep:
                parent.start = m.end()
        elif ch == "(" or ch == "[":
            frame.depth += 1
        elif ch == ")" or ch == "]":
            if frame.depth:
                frame.depth -= 1
        elif frame.depth == 0 and frame.kind != "opaque":
            if ch == ";" or rules.comma(frame):
                rules.statement(src, code, frames, frame.start, pos, ch)
                frame.start = m.end()
    while frames:
        if frames[-1].kind != "opaque":
            rules.close(src, code, frames, len(code))
        frames.pop()


def _scope(frames, extra=""):
    names = [f.name for f in frames if f.name and f.kind != "block"]
    if extra:
        names.append(extra)
    return ".".join(names)


# --------------------------------------------------------------------- Java

_JAVA_TOKEN = re.compile(r"@?[A-Za-z_$][\w$]*|\d[\w.]*|[^\s\w]")
_JAVA_MODS = {"public", "private", "protected", "static", "final",
              "abstract", "native", "synchronized", "transient", "volatile",
              "strictfp", "default", "sealed", "non"}
_JAVA_TYPES = {"class": "class", "interface": "interface", "enum": "enum",
               "record": "record", "@interface": "annotation"}
_JAVA_CONTROL = {"if", "for", "while", "switch", "try", "catch", "finally",
                 "else", "do", "synchronized", "return", "new", "throw",
                 "case", "assert"}


def _java_plain(tokens):
    """The tokens without annotations (and without their arguments)."""
    out = []
    i, n = 0, len(tokens)
    while i < n:
        word = tokens[i][0]
        if word.startswith("@") and word != "@interface":
            i += 1
            while i + 1 < n and tokens[i][0] == ".":
                i += 2
            if i < n and tokens[i][0] == "(":
                depth = 0
                while i < n:
                    if tokens[i][0] == "(":
                        depth += 1
                    elif tokens[i][0] == ")":
                        depth -= 1
                        if depth == 0:
                            i += 1
                            break
                    i += 1
            continue
        out.append(tokens[i])
        i += 1
    return out


def _java_marks(tokens):
    """Indexes of the first type keyword, `=` and `(` that stand outside
    parentheses and generic brackets."""
    type_at = eq_at = paren_at = None
    parens = angles = 0
    for i, (word, _) in enumerate(tokens):
        if word == "(":
            if parens == 0 and angles == 0 and paren_at is None:
                paren_at = i
            parens += 1
        elif word == ")":
            parens -= 1
        elif parens == 0 and eq_at is None:
            if word == "<":
                angles += 1
            elif word == ">":
                angles = max(0, angles - 1)
            elif angles == 0:
                if word == "=":
                    eq_at = i
                elif word in _JAVA_TYPES and type_at is None \
                        and paren_at is None \
                        and (i == 0 or tokens[i - 1][0] != ".") \
                        and i + 1 < len(tokens) \
                        and _WORD.match(tokens[i + 1][0]):
                    type_at = i
    return type_at, eq_at, paren_at


def _java_supers(tokens):
    """Simple names of the types a declaration extends or implements."""
    names = []
    angles = parens = 0
    listing = False
    last = None
    for word, _ in tokens:
        if word == "(":
            parens += 1
        elif word == ")":
            parens -= 1
        elif parens:
            continue
        elif word == "<":
            angles += 1
        elif word == ">":
            angles = max(0, angles - 1)
        elif angles:
            continue
        elif word in ("extends", "implements", "permits"):
            if last:
                names.append(last)
            listing, last = word != "permits", None
        elif word == ",":
            if last:
                names.append(last)
            last = None
        elif listing and _WORD.match(word):
            last = word         # the last part of a dotted name wins
    if last:
        names.append(last)
    return names


def _java_arity(tokens, paren_at):
    depth = angles = 0
    count = 0
    seen = False
    for word, _ in tokens[paren_at:]:
        if word == "(":
            depth += 1
        elif word == ")":
            depth -= 1
            if depth == 0:
                break
        elif depth == 1:
            if word == "<":
                angles += 1
            elif word == ">":
                angles = max(0, angles - 1)
            elif word == "," and not angles:
                count += 1
            else:
                seen = True
    return count + 1 if seen else 0


def _java_components(tokens):
    """(name, offset) of the components in a record header."""
    out = []
    parens = angles = 0
    last = None
    for word, offset in tokens:
        if word == "(":
            parens += 1
        elif word == ")":
            parens -= 1
            if parens == 0:
                break
        elif word == "<":
            angles += 1
        elif word == ">":
            angles = max(0, angles - 1)
        elif parens == 1 and angles == 0:
            if word == ",":
                out.append(last)
                last = None
            elif _WORD.match(word):
                last = (word, offset)       # the word before "," or ")"
    out.append(last)
    return [item for item in out if item]


class _JavaRules:
    @staticmethod
    def comma(frame):
        return frame.kind == "enum" and frame.flag == "constants"

    def _member(self, src, frames, tokens, marks, body):
        """A method, constructor or field at type level; returns the symbol
        index, or None when the tokens declare nothing."""
        frame = frames[-1]
        _, eq_at, paren_at = marks
        if paren_at is not None and paren_at >= 1 \
                and (eq_at is None or paren_at < eq_at):
            name, offset = tokens[paren_at - 1]
            if not _WORD.match(name) or name in _JAVA_CONTROL:
                return None
            typed = [w for w, _ in tokens[:paren_at - 1]
                     if w not in _JAVA_MODS and w != "-"]
            if typed:
                kind = "method"
            elif name == frame.name:
                kind = "constructor"
            else:
                return None
            return src.add(kind, name, offset, _scope(frames),
                           extra=str(_java_arity(tokens, paren_at)))
        declared = tokens if eq_at is None else tokens[:eq_at]
        mods = {w for w, _ in declared if w in _JAVA_MODS}
        angles = 0
        flat = []
        for word, offset in declared:
            if word == "<":
                angles += 1
            elif word == ">":
                angles = max(0, angles - 1)
            elif not angles and word not in _JAVA_MODS \
                    and word not in ("[", "]", "-", "."):
                flat.append((word, offset))
        groups = [[]]
        for item in flat:
            if item[0] == ",":
                groups.append([])
            else:
                groups[-1].append(item)
        first = groups[0]
        if len(first) < 2 or not all(_WORD.match(w) for w, _ in first[-2:]):
            return None
        kind = "constant" if {"static", "final"} <= mods \
            or frame.flag == "interface" else "field"
        sym = src.add(kind, first[-1][0], first[-1][1], _scope(frames))
        for more in groups[1:]:         # int a, b;
            if more and _WORD.match(more[0][0]):
                src.add(kind, more[0][0], more[0][1], _scope(frames))
        later = tokens[eq_at:] if eq_at is not None else []
        depth = 0
        for i, (word, _) in enumerate(later[:-1]):      # int a = 1, b;
            if word in ("(", "[", "{", "<"):
                depth += 1
            elif word in (")", "]", "}", ">"):
                depth = max(0, depth - 1)
            elif word == "," and not depth and _WORD.match(later[i + 1][0]) \
                    and [w for w, _ in later[i + 2:i + 3]] in (
                        [], ["="], [","], ["["]):
                src.add(kind, later[i + 1][0], later[i + 1][1],
                        _scope(frames))
        return sym

    def _constant(self, src, code, frames, start, end):
        tokens = _java_plain(_tokens(code, start, end, _JAVA_TOKEN))
        if tokens and _WORD.match(tokens[0][0]):
            src.add("constant", tokens[0][0], tokens[0][1], _scope(frames))

    def open(self, src, code, frames, pos, inner):
        frame = frames[-1]
        if inner or frame.kind not in ("file", "type", "enum"):
            return _Frame("opaque")
        if frame.kind == "enum" and frame.flag == "constants":
            self._constant(src, code, frames, frame.start, pos)
            return _Frame("opaque")
        tokens = _java_plain(_tokens(code, frame.start, pos, _JAVA_TOKEN))
        marks = _java_marks(tokens)
        type_at = marks[0]
        if type_at is not None:
            kind = _JAVA_TYPES[tokens[type_at][0]]
            name, offset = tokens[type_at + 1]
            sym = src.add(kind, name, offset, _scope(frames),
                          extra=",".join(_java_supers(tokens[type_at + 2:])))
            if kind == "enum":
                return _Frame("enum", name, sym, flag="constants")
            if kind == "record":
                inside = _scope(frames, name)
                for part, at in _java_components(tokens[type_at + 2:]):
                    src.add("field", part, at, inside)
            return _Frame("type", name, sym, flag=kind)
        if frame.kind == "file":
            return _Frame("opaque")
        plain = [t for t in tokens if t[0] not in _JAVA_MODS]
        if frame.flag == "record" and len(plain) == 1 \
                and plain[0][0] == frame.name:
            # A compact constructor: the record's name and a body.
            return _Frame("opaque", sym=src.add(
                "constructor", frame.name, plain[0][1], _scope(frames)))
        return _Frame("opaque", sym=self._member(src, frames, tokens, marks,
                                                 True))

    def statement(self, src, code, frames, start, end, ch):
        frame = frames[-1]
        if frame.kind == "enum" and frame.flag == "constants":
            self._constant(src, code, frames, start, end)
            if ch == ";":
                frame.flag = ""
            return
        tokens = _java_plain(_tokens(code, start, end, _JAVA_TOKEN))
        if not tokens:
            return
        if frame.kind == "file":
            if tokens[0][0] == "package":
                src.package = "".join(w for w, _ in tokens[1:])
            return
        if frame.kind in ("type", "enum"):
            sym = self._member(src, frames, tokens, _java_marks(tokens),
                               False)
            if sym is not None:
                src.symbols[sym][4] = src.line(end)

    def close(self, src, code, frames, pos):
        frame = frames[-1]
        if frame.kind == "enum" and frame.flag == "constants":
            self._constant(src, code, frames, frame.start, pos)


@language("java", ".java", syntax="c")
def _java(src):
    _walk_braces(src, src.code.replace("non-sealed", "sealed    "),
                 _JavaRules())


# ------------------------------------------------- JavaScript / TypeScript

_JS_TOKEN = re.compile(r"[A-Za-z_$#@][\w$]*|\d[\w.]*|=>|\.\.\.|[^\s\w]")
_JS_MODS = {"export", "default", "declare", "abstract", "async", "static",
            "public", "private", "protected", "readonly", "override",
            "accessor"}
_JS_NOT_MOD_BEFORE = ("(", "=", ":", "?", "<", ",", ")", "!", ";")
_JS_MEMBER = re.compile(r"[A-Za-z_$#][\w$]*\Z")
# A line break does not end the statement after / before these.
_JS_CONT_AFTER = {
    "=", "=>", ",", ".", "+", "-", "*", "/", "%", "&", "|", "^", "?", ":",
    "(", "[", "<", "~", "extends", "implements", "typeof", "new", "in", "of",
    "instanceof", "async", "export", "default", "declare", "abstract",
    "static", "public", "private", "protected", "readonly", "override",
    "function", "class", "const", "let", "var", "type", "interface", "enum",
    "namespace", "await", "yield", "throw", "case", "delete", "as", "is",
    "keyof", "get", "set"}
_JS_CONT_BEFORE = {".", ",", "=", "=>", "?", ":", ")", "]", ">", "|", "&",
                   "extends", "implements", "instanceof", "in", "of", "as",
                   "satisfies"}
_JS_SKIP_OWNERS = {"prototype", "module", "exports", "this", "window",
                   "self", "global", "globalThis"}
_JS_NESTED = re.compile(
    r"=>|\b(?:function|class|interface|enum|namespace)\b")


def _js_statements(code, tokens, values=()):
    """Split tokens into statements where a line break ends one (there may
    be no semicolons at all). `values` is where the blanked literals end
    (see _mask_js): one before the line break is what the line ends with,
    whatever token came before it."""
    out, current = [], []
    depth = 0
    prev_end = 0
    for word, offset in tokens:
        if current and depth == 0 and word not in _JS_CONT_BEFORE \
                and "\n" in code[prev_end:offset]:
            at = bisect.bisect_right(values, offset) - 1
            if current[-1][0] not in _JS_CONT_AFTER or (
                    at >= 0 and values[at] > prev_end
                    and "\n" in code[values[at]:offset]):
                out.append(current)
                current = []
        current.append((word, offset))
        if word in ("(", "[", "{"):
            depth += 1
        elif word in (")", "]", "}"):
            depth = max(0, depth - 1)
        prev_end = offset + len(word)
    if current:
        out.append(current)
    return out


def _js_head(tokens):
    """(modifiers, remaining tokens) with decorators dropped."""
    i, n = 0, len(tokens)
    mods = set()
    while i < n:
        word = tokens[i][0]
        if word.startswith("@"):
            i += 1
            while i + 1 < n and tokens[i][0] == ".":
                i += 2
            if i < n and tokens[i][0] == "(":
                depth = 0
                while i < n:
                    if tokens[i][0] == "(":
                        depth += 1
                    elif tokens[i][0] == ")":
                        depth -= 1
                        if depth == 0:
                            i += 1
                            break
                    i += 1
            continue
        # A member can be named like a modifier: `static() {}`, `default: 1`.
        if word in _JS_MODS and not (
                i + 1 < n and tokens[i + 1][0] in _JS_NOT_MOD_BEFORE):
            if i + 1 == n and word not in ("export", "default", "static"):
                break
            mods.add(word)
            i += 1
            continue
        break
    return mods, tokens[i:]


def _js_eq(words):
    """Index of the `=` that starts an initializer (not one inside
    brackets), or None."""
    depth = 0
    for i, word in enumerate(words):
        if word in ("(", "[", "<"):
            depth += 1
        elif word in (")", "]", ">"):
            depth = max(0, depth - 1)
        elif word == "=" and depth == 0:
            return i
    return None


def _js_is_function(words):
    """True when these tokens (an initializer) begin a function."""
    if words[:1] == ["async"]:
        words = words[1:]
    if not words:
        return False
    if words[0] == "function" or words[-1] == "=>":
        return True
    if _WORD.match(words[0]) and words[1:2] == ["=>"]:
        return True
    if words[0] in ("(", "<"):
        depth = 0
        for i, word in enumerate(words):
            if word in ("(", "<"):
                depth += 1
            elif word in (")", ">"):
                depth -= 1
                if depth == 0 and word == ")":
                    return words[i + 1:i + 2] in (["=>"], [":"]) \
                        and "=>" in words[i + 1:]
    return False


def _js_supers(words):
    names, last, listing, depth = [], None, False, 0
    for word in words:
        if word in ("<", "("):
            depth += 1
        elif word in (">", ")"):
            depth = max(0, depth - 1)
        elif depth:
            continue
        elif word in ("extends", "implements"):
            if last:
                names.append(last)
            listing, last = True, None
        elif word == ",":
            if last:
                names.append(last)
            last = None
        elif listing and _WORD.match(word):
            last = word
    if last:
        names.append(last)
    return ",".join(names)


class _JsRules:
    @staticmethod
    def comma(frame):
        return frame.kind == "object"

    def _declare(self, src, frames, tokens, body):
        """Record what one statement declares. With `body` the statement is
        the text in front of a `{`; returns the frame that brace opens."""
        frame = frames[-1]
        kind = frame.kind
        block = _Frame("block")
        mods, rest = _js_head(tokens)
        words = [w for w, _ in rest]
        if not words:
            if body and "default" in mods:
                return _Frame("object", "default", src.add(
                    "variable", "default", tokens[-1][1], _scope(frames)))
            return block
        first, offset = rest[0]
        scope = _scope(frames)
        declares = kind in ("file", "namespace", "func", "block")
        top = kind in ("file", "namespace")

        if body and words[-1] in (":", "|", "&", "<") and (
                kind == "class" or first in ("function", "const", "let",
                                             "var", "type")):
            # A type written out as `{...}` inside a declaration: the
            # declaration goes on after it.
            return _Frame("opaque", keep=True)
        if declares or kind in ("class", "object"):
            anonymous = first == "class" and not (
                len(words) > 1 and _WORD.match(words[1])
                and words[1] not in ("extends", "implements"))
            if first == "class" and body:
                name = "" if anonymous else words[1]
                if anonymous and "default" in mods:
                    name = "default"
                sym = src.add("class", name, offset if anonymous
                              else rest[1][1], scope,
                              extra=_js_supers(words[1:])) if name else None
                return _Frame("class", name, sym)
        if declares:
            if first == "interface" and body and len(words) > 1:
                return _Frame("interface", words[1], src.add(
                    "interface", words[1], rest[1][1], scope,
                    extra=_js_supers(words[2:])))
            if "enum" in words[:2] and body and len(words) > 1 \
                    and words[0] in ("enum", "const"):
                at = words.index("enum") + 1
                if at < len(words):
                    return _Frame("opaque", sym=src.add(
                        "enum", words[at], rest[at][1], scope))
            if first in ("namespace", "module") and body and len(words) > 1 \
                    and _WORD.match(words[1]):
                return _Frame("namespace", words[1], src.add(
                    "namespace", words[1], rest[1][1], scope))
            if body and "declare" in mods and first in ("global", "module"):
                # declare global { ... }, declare module "name" { ... }:
                # what is inside is declared at the top level.
                return _Frame("namespace")
            if first == "function":
                at = 2 if words[1:2] == ["*"] else 1
                name = words[at] if len(words) > at + 1 \
                    and _WORD.match(words[at]) else (
                        "default" if "default" in mods else "")
                sym = src.add("function", name, rest[at][1] if name != "default"
                              else offset, scope) if name else None
                return _Frame("func", name, sym) if body else block
            if first == "type" and len(words) > 2 and _WORD.match(words[1]) \
                    and top:
                sym = src.add("type", words[1], rest[1][1], scope)
                return _Frame("opaque", sym=sym) if body else block
            if first in ("const", "let", "var") and len(words) > 1 \
                    and _WORD.match(words[1]):
                name, at = words[1], rest[1][1]
                eq = _js_eq(words)
                value = words[eq + 1:] if eq is not None else []
                if eq is not None and not value and body:
                    if top:
                        return _Frame("object", name, src.add(
                            "variable", name, at, scope))
                    return block
                if _js_is_function(value):
                    sym = src.add("function", name, at, scope)
                    return _Frame("func", name, sym) if body else block
                if value[:1] == ["class"] and body:
                    return _Frame("class", name, src.add(
                        "class", name, at, scope,
                        extra=_js_supers(value[1:])))
                if top and frame.seen != tokens[0][1]:
                    src.add("variable", name, at, scope)
                return block
            eq = _js_eq(words)
            if eq and eq % 2 == 1 and _WORD.match(words[eq - 1]) \
                    and all(w == "." for w in words[1:eq:2]) \
                    and all(_WORD.match(w) for w in words[0:eq:2]):
                # Foo.prototype.bar = function ..., exports.run = () => ...
                # Inside a function only what is hung on a global object
                # counts; `dialog.onClose = () => ...` there is wiring, not
                # a definition.
                value = words[eq + 1:]
                if _js_is_function(value) and (
                        top or set(words[0:eq - 1:2]) & _JS_SKIP_OWNERS
                        and words[0] != "this"):
                    owners = [w for w in words[0:eq - 1:2]
                              if w not in _JS_SKIP_OWNERS]
                    sym = src.add("function", words[eq - 1], rest[eq - 1][1],
                                  ".".join(filter(None, [scope] + owners)))
                    return _Frame("func", words[eq - 1], sym) if body \
                        else block
                if not value and body and words[:eq] == ["module", ".",
                                                         "exports"]:
                    return _Frame("object", "exports")
            return block

        at = 0
        if words[0] in ("get", "set") and len(words) > 1 \
                and words[1] not in _JS_NOT_MOD_BEFORE:
            at = 1
        if words[at:at + 1] == ["*"]:
            at += 1
        if at >= len(words) or not _JS_MEMBER.match(words[at]):
            return block
        name, offset = rest[at]
        after = words[at + 1:]
        nxt = after[0] if after else ""
        called = nxt == "(" or nxt == "<" or after[:2] == ["?", "("]
        if kind == "class":
            if called:
                sym = src.add("constructor" if name == "constructor"
                              else "method", name, offset, scope)
                return _Frame("func", name, sym) if body else block
            if nxt in ("=", ":", "?", "!"):
                eq = _js_eq(after)
                value = after[eq + 1:] if eq is not None else []
                if _js_is_function(value):
                    sym = src.add("method", name, offset, scope)
                    return _Frame("func", name, sym) if body else block
                src.add("property", name, offset, scope)
            return block
        if kind == "interface":
            if called:
                src.add("method", name, offset, scope)
            elif nxt in (":", "?"):
                src.add("property", name, offset, scope)
            return block
        if kind == "object":
            if called and body:
                return _Frame("func", name, src.add("method", name, offset,
                                                    scope))
            if nxt == ":":
                value = after[1:]
                if not value and body:
                    return _Frame("object", name) if frame.level < 4 \
                        else block
                if _js_is_function(value):
                    sym = src.add("method", name, offset, scope)
                    return _Frame("func", name, sym) if body else block
        return block

    def _run(self, src, code, frames, start, end, body):
        if frames[-1].kind in ("func", "block") \
                and _JS_NESTED.search(code, start, end) is None:
            # Inside a function only nested functions and types count.
            if not body:
                return None
            last = end - 1
            while last > start and code[last] in " \t\r\n":
                last -= 1
            if code[last] not in ":|&<":
                return _Frame("block")
            # A type written as `{...}`: the declaration it belongs to may
            # still turn out to be a function (`): { ok: boolean } => ...`).
        tokens = _tokens(code, start, end, _JS_TOKEN)
        statements = _js_statements(code, tokens, src.values) \
            if tokens else []
        last = statements.pop() if body and statements else None
        for statement in statements:
            self._declare(src, frames, statement, False)
        if not body:
            return None
        if not last:
            return _Frame("block")
        # Earlier statements are done: a brace that leaves this one open (a
        # type written out) must not bring them up again.
        frames[-1].start = last[0][1]
        return self._declare(src, frames, last, True)

    def open(self, src, code, frames, pos, inner):
        frame = frames[-1]
        if not inner:
            return self._run(src, code, frames, frame.start, pos, True)
        # A `{` inside the brackets of a statement: an argument, a callback
        # body. Only the first one of a statement is looked at, and only
        # for what the statement names: `const App = wrap(() => {`,
        # `export default defineComponent({`.
        if frame.seen >= frame.start or frame.kind not in ("file",
                                                           "namespace"):
            return _Frame("block")
        tokens = _tokens(code, frame.start, pos, _JS_TOKEN)
        statements = _js_statements(code, tokens, src.values) \
            if tokens else []
        if not statements:
            frame.seen = frame.start
            return _Frame("block")
        for statement in statements[:-1]:
            self._declare(src, frames, statement, False)
        # Earlier statements are done; the one the brace belongs to starts
        # here, and is marked so it is not recorded again when it ends.
        frame.start = frame.seen = statements[-1][0][1]
        mods, rest = _js_head(statements[-1])
        words = [w for w, _ in rest]
        if words[:1] and words[0] in ("const", "let", "var") \
                and len(words) > 2 and _WORD.match(words[1]) \
                and words[2] in ("=", ":"):
            return _Frame("func", words[1], src.add(
                "variable", words[1], rest[1][1], _scope(frames)))
        if "default" in mods and code[frame.start:pos].rstrip().endswith("("):
            return _Frame("object", "default", src.add(
                "variable", "default", statements[-1][0][1], _scope(frames)))
        return _Frame("block")

    def statement(self, src, code, frames, start, end, ch):
        self._run(src, code, frames, start, end, False)

    def close(self, src, code, frames, pos):
        self._run(src, code, frames, frames[-1].start, pos, False)


def _js_outline(src, code):
    _walk_braces(src, code, _JsRules())


def _module_path(path):
    """`src/app/user.service.ts` -> `src.app.user.service`; an index file
    stands for its folder."""
    stem = path.rsplit(".", 1)[0].replace("\\", "/")
    parts = [p for p in stem.split("/") if p not in ("", ".")]
    if parts and parts[-1] in ("index", "__init__"):
        parts.pop()
    return ".".join(parts)


@language("typescript", ".ts", ".tsx", ".mts", ".cts", syntax="js")
@language("javascript", ".js", ".jsx", ".mjs", ".cjs", syntax="js")
def _javascript(src):
    src.package = _module_path(src.path)
    _js_outline(src, src.code)


@language("vue", ".vue", syntax="markup")
@language("svelte", ".svelte", syntax="markup")
def _component(src):
    src.package = _module_path(src.path)
    _js_outline(src, _script_only(src.text, src.values))


# ------------------------------------------------------------------- Python

_PY_DEF = re.compile(
    r"^([ \t]*)(?:async[ \t]+)?(def|class)[ \t]+([A-Za-z_]\w*)", re.M)


def _py_targets(node):
    if isinstance(node, ast.Name):
        return [node]
    if isinstance(node, (ast.Tuple, ast.List)):
        return [name for element in node.elts for name in _py_targets(element)]
    return []


def _py_walk(src, body, scope, owner):
    for node in body:
        if isinstance(node, ast.ClassDef):
            bases = []
            for base in node.bases:
                while isinstance(base, ast.Subscript):
                    base = base.value
                if isinstance(base, ast.Attribute):
                    bases.append(base.attr)
                elif isinstance(base, ast.Name):
                    bases.append(base.id)
            src.add("class", node.name, scope=scope, line=node.lineno,
                    end=node.end_lineno, extra=",".join(bases))
            _py_walk(src, node.body, (scope + "." if scope else "") + node.name,
                     "class")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            src.add("method" if owner == "class" else "function", node.name,
                    scope=scope, line=node.lineno, end=node.end_lineno)
            _py_walk(src, node.body, (scope + "." if scope else "") + node.name,
                     "function")
        elif owner != "function" and isinstance(
                node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            for target in targets:
                for name in _py_targets(target):
                    src.add("attribute" if owner == "class" else "variable",
                            name.id, scope=scope, line=name.lineno,
                            end=node.end_lineno)
        elif isinstance(node, (ast.If, ast.Try, ast.With, ast.For, ast.While)) \
                or type(node).__name__ in ("TryStar", "AsyncWith", "AsyncFor"):
            # Definitions under `if TYPE_CHECKING:`, `try:` and the like.
            for field in ("body", "orelse", "finalbody"):
                _py_walk(src, getattr(node, field, None) or [], scope, owner)
            for handler in getattr(node, "handlers", None) or []:
                _py_walk(src, handler.body, scope, owner)


def _py_by_pattern(src):
    """For a file `ast` cannot parse: `def`/`class` lines, the scope taken
    from the indentation."""
    stack = []          # (indent width, name, kind)
    for m in _PY_DEF.finditer(src.code):
        width = len(m.group(1).expandtabs(8))
        while stack and stack[-1][0] >= width:
            stack.pop()
        kind = "class" if m.group(2) == "class" else (
            "method" if stack and stack[-1][2] == "class" else "function")
        src.add(kind, m.group(3), m.start(3),
                ".".join(name for _, name, _ in stack))
        stack.append((width, m.group(3), kind))


@language("python", ".py", ".pyi", syntax="py")
def _python(src):
    src.package = _module_path(src.path)
    try:
        with warnings.catch_warnings():
            # What the file's own code would be warned about (an invalid
            # escape, say) is not this run's business.
            warnings.simplefilter("ignore")
            tree = ast.parse(src.text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        src.note = "not parsed as Python; outline from def/class lines"
        _py_by_pattern(src)
        return
    _py_walk(src, tree.body, "", "module")
    if _ODD_LINE_END.search(src.text):
        # A form feed or the like: `ast` does not count it as a line break,
        # the tools that show the file do.
        starts = [0] + [m.end() for m in _PY_LINE_END.finditer(src.text)]
        for symbol in src.symbols:
            for part in (3, 4):
                if symbol[part] and symbol[part] <= len(starts):
                    at = starts[symbol[part] - 1]
                    while src.text[at:at + 1] in (" ", "\t", "\x0c"):
                        at += 1
                    symbol[part] = src.line(at)


# ---------------------------------------------------------- SQL and MyBatis

_SQL_CREATE = re.compile(
    r"\bcreate\s+(?:or\s+replace\s+)?"
    r"(?:(?:global\s+|local\s+)?(?:temp|temporary)\s+|unlogged\s+|unique\s+"
    r"|materialized\s+|editionable\s+|force\s+)*"
    r"(table|view|index|function|procedure|trigger|sequence|type|schema"
    r"|package\s+body|package|domain|extension)\s+"
    r"(?:concurrently\s+)?(?:if\s+not\s+exists\s+)?"
    r"([\w$.\"`\[\]]+)", re.I)


@language("sql", ".sql", syntax="sql")
def _sql(src):
    for m in _SQL_CREATE.finditer(src.code):
        kind = " ".join(m.group(1).lower().split())
        parts = [p.strip("\"`[]") for p in m.group(2).split(".")]
        name = parts[-1]
        if name and name.lower() not in ("on", "as", "if"):
            src.add(kind, name, m.start(2), ".".join(parts[:-1]))


_MAPPER = re.compile(r"<mapper\b[^>]*?\bnamespace\s*=\s*[\"']([^\"']+)[\"']")
_MAPPER_ITEM = re.compile(
    r"<(select|insert|update|delete|sql|resultMap)\b[^>]*?"
    r"\bid\s*=\s*[\"']([^\"']+)[\"']")


@language("xml", ".xml", syntax="xml")
def _mybatis(src):
    """MyBatis mapper files only; other XML has no outline."""
    mapper = _MAPPER.search(src.code)
    if mapper is None:
        return
    namespace = mapper.group(1)
    package, _, simple = namespace.rpartition(".")
    src.add("mapper", simple, mapper.start(1), package)
    for m in _MAPPER_ITEM.finditer(src.code, mapper.end()):
        closing = src.code.find("</{}>".format(m.group(1)), m.end())
        src.add(m.group(1), m.group(2), m.start(2), namespace,
                end=src.line(closing) if closing >= 0 else None)


# ------------------------------------------------------------------ results

_IDENT = re.compile(r"[A-Za-z_$][\w$]*")


def identifiers(code):
    """The distinct identifiers in masked code."""
    return set(_IDENT.findall(code))


def outline(path, text):
    """Outline one file. Returns the finished Source, or None when the file
    type has no outline. Symbols come back sorted by line, each as
    [kind, name, scope, line, end line, signature line, extra]."""
    lang = language_of(path)
    if lang is None:
        return None
    src = Source(text, path.replace("\\", "/"), lang.syntax)
    try:
        lang.func(src)
    except (RecursionError, MemoryError, IndexError, ValueError) as exc:
        # A best effort beats no outline; what was found so far is kept.
        src.note = "outline incomplete ({})".format(type(exc).__name__)
    lines = text.splitlines()
    for symbol in src.symbols:
        line = symbol[3]
        if symbol[4] is None or symbol[4] < line:
            symbol[4] = line
        if 0 < line <= len(lines):
            symbol[5] = " ".join(lines[line - 1].split())[:SIG_CHARS]
    src.symbols.sort(key=lambda s: (s[3], s[4] * -1))
    return src
