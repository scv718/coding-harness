"""The exploration tools: an outline of the code under a path, and where a
name is defined and where it is used.

All three answer from the index (codeindex), which is built on first use and
brought up to date before each answer. They match names; they do not resolve
types, and their output says so where it matters.
"""
import bisect
import os
import re
import sys
import time

from . import codeindex, codemap, scan, search
from .tools import SKIP_DIRS, ToolFailure, _fallback_encodings, tool

REF_SECONDS = 15.0          # one find_references call reads files this long
LINE_CHARS = 160
MAX_LINKS = 6               # related definitions listed per candidate
LINKED_CANDIDATES = 12      # candidates that get their related definitions
NAMES_PER_FILE = 8          # names on a file's line of a depth-2 map

TYPE_KINDS = {"class", "interface", "enum", "record", "annotation",
              "namespace", "type", "mapper", "table", "view", "schema",
              "package", "package body", "domain"}
CALLABLE_KINDS = {"function", "method", "constructor", "procedure",
                  "trigger", "select", "insert", "update", "delete", "sql",
                  "resultMap"}
STATEMENT_KINDS = {"select", "insert", "update", "delete"}
_TEST_PART = re.compile(
    r"(^|/)(tests?|__tests__|spec|specs|e2e|testing|fixtures)(/|$)"
    r"|(^|/)(test_[^/]*|[^/]*_test\.[^/]*|[^/]*\.(test|spec)\.[^/]*"
    r"|[^/]*(Test|Tests|IT)\.java)$")


class Settings:
    """What the exploration tools share within one run (and with the
    explorer an agent delegates to, so a tree is indexed once)."""

    def __init__(self, index_dir=None, result_tokens=None,
                 build_seconds=None):
        self.index_dir = index_dir
        self.result_tokens = result_tokens      # share of the window, if known
        self.build_seconds = build_seconds or codeindex.BUILD_SECONDS
        self.indexes = {}


def settings(ctx):
    found = getattr(ctx, "explore", None)
    if found is None:
        found = ctx.explore = Settings()
    return found


def _fitter(ctx, reserve=0):
    return search.Fitter(ctx, reserve)


def _is_test(path):
    return _TEST_PART.search(path) is not None


# ------------------------------------------------------------------- trees

class _Tree:
    def __init__(self, label, root, prefix, index):
        self.label = label      # name of the attached repository, or ""
        self.root = root
        self.prefix = prefix    # folder or file inside the root, "" = all
        self.index = index


def _written(ctx, root):
    """The files this run has written with what each looks like now: a
    second edit of a file has to bring the index up to date as the first
    did."""
    stamps = []
    for path in getattr(ctx, "written_paths", ()):
        try:
            found = os.stat(os.path.join(root, path))
            stamps.append((path, found.st_mtime_ns, found.st_size))
        except (OSError, ValueError):
            stamps.append((path, None, None))
    return stamps


def _index_for(ctx, root, prefix=""):
    """The index of one tree, refreshed unless that was done a moment ago."""
    shared = settings(ctx)
    key = os.path.normcase(os.path.realpath(root))
    index = shared.indexes.get(key)
    sandbox = ctx.sandbox
    if index is None:
        roots = [sandbox.root] + [e["root"] for e in sandbox.repos.values()]
        index = codeindex.Index(root, shared.index_dir, keep_out=roots,
                                skip_dirs=SKIP_DIRS,
                                encodings=_fallback_encodings(ctx))
        shared.indexes[key] = index
    writes = _written(ctx, root)
    last = index.last
    # Listing a large tree takes a while; do not repeat it for every call.
    wait = 0.0 if last is None or last.pending or last.seconds < 0.5 \
        else min(30.0, 10 * last.seconds)
    unread = last is not None and any(
        (prefix + "/").startswith(inside) for inside in last.waiting)
    if getattr(index, "writes", None) != writes or unread \
            or time.monotonic() - index.checked >= wait:
        deadline = None
        if getattr(ctx, "deadline", None) is not None:
            deadline = time.monotonic() + max(1.0, ctx.deadline - time.time() - 2)
        index.refresh(deadline, shared.build_seconds, prefix)
        index.writes = writes
    return index


def _trees(ctx, path, repo):
    """The trees a call is about: the one `path`/`repo` point into, or the
    working directory and every attached repository when neither is given."""
    sandbox = ctx.sandbox
    labels = {os.path.normcase(e["root"]): name
              for name, e in sandbox.repos.items()}
    if repo or (path and path not in (".", "./")):
        base = sandbox.resolve(path or ".", must_exist=True, repo=repo)
        root = search.tree_root(ctx, base)
        prefix = os.path.relpath(base, root).replace(os.sep, "/")
        prefix = "" if prefix == "." else prefix
        return [_Tree(labels.get(os.path.normcase(root), ""), root, prefix,
                      _index_for(ctx, root, prefix))]
    trees = [_Tree("", sandbox.root, "", _index_for(ctx, sandbox.root))]
    for name in sorted(sandbox.repos):
        root = sandbox.repos[name]["root"]
        trees.append(_Tree(name, root, "", _index_for(ctx, root)))
    return trees


def _index_notes(trees):
    """Lines about what the index does not cover right now."""
    notes = []
    for tree in trees:
        index, where = tree.index, ""
        if tree.label:
            where = " (repo {})".format(tree.label)
        report = index.last
        if report is not None and (report.pending or report.stopped):
            notes.append(
                "[index incomplete{}: {} changed file(s) not read yet (time "
                "budget{}); they are missing from this answer. Call again to "
                "continue.]".format(
                    where, report.pending or "some",
                    "; they are in the separate repositories {}, give one as "
                    "path to have it read now".format(
                        ", ".join(report.waiting))
                    if report.waiting and not report.stopped else ""))
        if report is not None and report.busy:
            notes.append("[{}{}]".format(report.note, where))
        if report is not None and report.unnamed:
            notes.append("[not in the index{}: {} source file(s) whose names "
                         "are not valid Unicode]".format(where, report.unnamed))
        if index.note:
            notes.append("[{}{}]".format(index.note, where))
    return notes


def _skipped_note(tree):
    skipped = tree.index.skipped(tree.prefix)
    if not skipped:
        return None
    words = {"large": "over 1 MB", "binary": "binary",
             "generated": "generated or minified", "unreadable": "unreadable"}
    parts = []
    for reason in ("large", "generated", "binary", "unreadable"):
        paths = skipped.get(reason)
        if paths:
            parts.append("{} {} ({}{})".format(
                len(paths), words[reason], paths[0],
                ", ..." if len(paths) > 1 else ""))
    return "[not outlined: {}]".format("; ".join(parts))


def _repo_line(tree):
    return 'repo "{}" (pass repo="{}" to read these paths):'.format(
        tree.label, tree.label)


# -------------------------------------------------------------------- names

_NAME_SPLIT = re.compile(r"::|[.#]")
_NAME_OK = re.compile(r"[A-Za-z_$][\w$]*\Z")


def _parse_name(name):
    """`pkg.Class.method()` -> ("method", "pkg.Class")."""
    if not isinstance(name, str) or not name.strip():
        raise ToolFailure("name must be a non-empty string")
    text = name.strip().strip("`'\"")
    text = re.sub(r"\(.*\)?\s*$", "", text).strip()
    parts = [p for p in _NAME_SPLIT.split(text) if p]
    if not parts or not _NAME_OK.match(parts[-1]):
        raise ToolFailure(
            "name must be an identifier such as run or Service.run, got "
            "{!r}; use search_files for free text".format(name))
    return parts[-1], ".".join(parts[:-1])


def _qualifies(symbol, qualifier):
    if not qualifier:
        return True
    for owner in (symbol.full, symbol.scope):
        if owner == qualifier or owner.endswith("." + qualifier):
            return True
    return False


def _rank(symbol):
    kind = 0 if symbol.kind in TYPE_KINDS else (
        1 if symbol.kind in CALLABLE_KINDS else 2)
    return (_is_test(symbol.path), kind, symbol.path, symbol.line)


def _label(symbol):
    """Owner.name as shown in results; a MyBatis statement goes by its
    mapper's simple name instead of the whole namespace."""
    if symbol.lang == "xml":
        owner = symbol.scope.rpartition(".")[2]
        return (owner + "." if owner and symbol.kind != "mapper" else "") \
            + symbol.name
    return symbol.qualified


def _describe(symbol):
    span = ""
    if symbol.last and symbol.last > symbol.line:
        span = " (to line {})".format(symbol.last)
    return "{}:{}: {} {}{}".format(symbol.path, symbol.line, symbol.kind,
                                   _label(symbol), span)


# A name defined in one of these groups of languages is not looked for in
# the files of another: a Python file does not call a Java method.
_FAMILY = {"java": "java", "xml": "java", "javascript": "web",
           "typescript": "web", "vue": "web", "svelte": "web",
           "python": "python", "sql": "sql"}


# ---------------------------------------------- related definitions (Java)

def _owner(index, symbol):
    """The type a member belongs to, or None."""
    if not symbol.scope:
        return None
    parent, _, name = symbol.scope.rpartition(".")
    for found in index.members(symbol.path, parent, name):
        if found.kind in TYPE_KINDS:
            return found
    return None


def _same_method(a, b):
    """Same name already; the parameter count must agree where both have
    one (Java)."""
    return not (a.extra.isdigit() and b.extra.isdigit()) or a.extra == b.extra


def _links(index, symbol):
    """Related definitions of a type, a Java method or a MyBatis statement,
    each as (label, Symbol). Found by name (and namespace), not by type."""
    out = []
    if symbol.kind in ("interface", "class"):
        family = _FAMILY.get(symbol.lang)
        return [("implemented by" if symbol.kind == "interface"
                 and child.kind != "interface" else "extended by", child)
                for child in index.subtypes(symbol.name)
                if _FAMILY.get(child.lang) == family]
    if symbol.lang == "xml" and symbol.kind in STATEMENT_KINDS:
        package, _, simple = symbol.scope.rpartition(".")
        for owner in index.named(simple):
            if owner.lang == "java" and owner.kind in TYPE_KINDS \
                    and owner.package == package and not owner.scope:
                for method in index.members(owner.path, owner.name,
                                            symbol.name):
                    out.append(("mapper method", method))
        return out
    if symbol.lang != "java" or symbol.kind != "method":
        return out
    owner = _owner(index, symbol)
    if owner is None:
        return out
    if owner.kind == "interface":
        namespace = ".".join(p for p in (owner.package, owner.qualified) if p)
        for statement in index.in_scope(namespace, symbol.name):
            if statement.lang == "xml":
                out.append(("MyBatis statement", statement))
        seen, queue = {owner.name}, [owner.name]
        for _level in range(3):
            following = []
            for parent in queue:
                for child in index.subtypes(parent):
                    if child.lang != "java" or child.name in seen:
                        continue
                    seen.add(child.name)
                    following.append(child.name)
                    for method in index.members(child.path, child.qualified,
                                                symbol.name):
                        if method.kind == "method" \
                                and _same_method(method, symbol):
                            out.append(("implemented by", method))
            queue = following
        return out
    seen, queue = {owner.name}, [n for n in owner.extra.split(",") if n]
    for _level in range(3):
        following = []
        for parent in queue:
            if parent in seen:
                continue
            seen.add(parent)
            for found in index.named(parent):
                if found.lang != "java" or found.kind not in TYPE_KINDS:
                    continue
                following.extend(n for n in found.extra.split(",") if n)
                for method in index.members(found.path, found.qualified,
                                            symbol.name):
                    if method.kind == "method" \
                            and _same_method(method, symbol):
                        out.append((
                            "declared in interface" if found.kind == "interface"
                            else "also in parent class", method))
        queue = following
    return out


# ---------------------------------------------------------- find_definition

@tool(
    "find_definition",
    "Find where a name is defined: class, function, method, field, SQL "
    "object or MyBatis statement, as path:line with its first line. Takes a "
    "plain or qualified name (Service.run). Matches by name, not by type.",
    {
        "type": "object",
        "properties": {
            "name": {"type": "string",
                     "description": "Identifier, optionally qualified: "
                                    "run, Service.run"},
            "path": {"type": "string",
                     "description": "Optional folder or file to look in"},
            "repo": {"type": "string",
                     "description": "Optional attached repository name"},
        },
        "required": ["name"],
    },
    optional=True,
)
def find_definition(ctx, name, path=None, repo=None):
    simple, qualifier = _parse_name(name)
    trees = _trees(ctx, path, repo)
    found = []          # (tree, symbol)
    loose = []
    for tree in trees:
        for symbol in tree.index.named(simple, tree.prefix):
            (found if _qualifies(symbol, qualifier) else loose).append(
                (tree, symbol))
    notes = _index_notes(trees)
    header = ""
    if not found and loose:
        found = loose
        header = ("[nothing named `{}` is defined under `{}`; these are all "
                  "definitions named `{}`]".format(simple, qualifier, simple))
    if not found:
        for tree in trees:
            for symbol in tree.index.named(simple, tree.prefix, exact=False):
                found.append((tree, symbol))
        if found:
            header = ("[no definition named exactly `{}`; these differ only "
                      "in letter case]".format(simple))
    if not found:
        hints = []
        for tree in trees:
            hints.extend(tree.index.similar(simple))
        lines = ["no definition named `{}` in the outlined source files "
                 "(Java, JavaScript/TypeScript, Vue/Svelte, Python, SQL, "
                 "MyBatis XML).".format(simple)]
        if hints:
            lines.append("similar names: {}".format(
                ", ".join(sorted(set(hints), key=len)[:8])))
        lines.append("It may be defined in another kind of file, come from a "
                     "library, or be built at run time; try search_files.")
        # It may also stand in a file that has no outline.
        return "\n".join(lines + [n for n in map(_skipped_note, trees) if n]
                         + notes)

    found.sort(key=lambda item: (item[0].label,) + _rank(item[1]))
    fit = _fitter(ctx, reserve=260 + sum(len(n) for n in notes))
    fit.add(header or "[{} definition(s) named `{}`{}. Found by name from "
            "outlines, not by a compiler: read the line before relying on "
            "it.]".format(len(found), simple,
                          " under `{}`".format(qualifier) if qualifier else ""))
    shown, label = 0, ""
    for position, (tree, symbol) in enumerate(found):
        if tree.label != label:
            label = tree.label
            fit.add(_repo_line(tree))
        if not fit.add(_describe(symbol)):
            break
        fit.add("    " + symbol.sig)
        shown += 1
        if position < LINKED_CANDIDATES:
            links = _links(tree.index, symbol)
            for word, other in links[:MAX_LINKS]:
                fit.add("    {}: {}:{} {} (matched by name)".format(
                    word, other.path, other.line, _label(other)))
            if len(links) > MAX_LINKS:
                fit.add("    ... and {} more".format(len(links) - MAX_LINKS))
    lines = [fit.text()]
    if shown < len(found):
        lines.append("[{} more not shown: narrow with path, or qualify the "
                     "name (Class.{})]".format(len(found) - shown, simple))
    return "\n".join(lines + notes)


# ---------------------------------------------------------- find_references

def _enclosing(outline, line):
    """The innermost definition around a line, or None."""
    best = None
    for symbol in outline:
        if symbol.line > line:
            break
        if symbol.last >= line and (symbol.last > symbol.line
                                    or symbol.line == line):
            if symbol.kind in TYPE_KINDS or symbol.kind in CALLABLE_KINDS \
                    or symbol.last > symbol.line:
                best = symbol
    return best


def _file_references(tree, path, lang, rx, own_lines, encodings):
    """[(line, text, enclosing symbol or None)] for one file, or None when
    it cannot be read."""
    full = os.path.join(tree.root, path.replace("/", os.sep))
    try:
        with open(full, "rb") as handle:
            raw = handle.read(codeindex.MAX_FILE_BYTES + 1)
    except OSError:
        return None
    text, _exact = scan.decode(raw, encodings)
    if text is None:
        return None
    language = codemap.language_of(path)
    code = codemap.mask(text, language.syntax if language else "c")
    lines = None
    outline = None
    hits = []
    last_line = 0
    starts = None
    for match in rx.finditer(code):
        if starts is None:
            starts = codemap.line_starts(text)
            lines = text.splitlines()
            outline = tree.index.outline_of(path)
        line = bisect.bisect_right(starts, match.start())
        if line == last_line or line in own_lines:
            continue
        last_line = line
        shown = " ".join(lines[line - 1].split())[:LINE_CHARS]
        hits.append((line, shown, _enclosing(outline, line)))
    return hits


@tool(
    "find_references",
    "Find where a name is used: identifier matches outside comments and "
    "strings, grouped by the function they are in. These are name matches, "
    "not type-resolved, so unrelated things with the same name are included.",
    {
        "type": "object",
        "properties": {
            "name": {"type": "string",
                     "description": "Identifier, optionally qualified: "
                                    "run, Service.run"},
            "path": {"type": "string",
                     "description": "Optional folder or file to look in"},
            "repo": {"type": "string",
                     "description": "Optional attached repository name"},
        },
        "required": ["name"],
    },
    optional=True,
)
def find_references(ctx, name, path=None, repo=None):
    simple, qualifier = _parse_name(name)
    if len(simple) < 2:
        raise ToolFailure("one-letter names are not indexed; use "
                          "search_files")
    owner_word = qualifier.rpartition(".")[2]
    trees = _trees(ctx, path, repo)
    rx = re.compile(r"(?<![\w$])" + re.escape(simple) + r"(?![\w$])")
    encodings = _fallback_encodings(ctx)
    budget = REF_SECONDS
    if getattr(ctx, "deadline", None) is not None:
        budget = max(1.0, min(budget, ctx.deadline - time.time() - 1))
    stop_at = time.monotonic() + budget

    groups = []         # (tree, path, names owner, hits)
    definitions = []    # (tree, symbol)
    candidates = checked = 0
    named = [(tree, tree.index.named(simple)) for tree in trees]
    for tree, symbols in named:
        definitions.extend((tree, s) for s in symbols
                           if _qualifies(s, qualifier))
    families = {_FAMILY.get(s.lang) for _t, s in definitions}
    other_languages = {}
    for tree, symbols in named:
        own = {}
        for symbol in symbols:
            own.setdefault(symbol.path, set()).add(symbol.line)
        paths = []
        for row in tree.index.mentioning(simple, tree.prefix):
            if families and _FAMILY.get(row[1]) not in families:
                other_languages[row[1]] = other_languages.get(row[1], 0) + 1
            else:
                paths.append(row)
        named_owner = set()
        if owner_word:
            named_owner = {p for p, _ in tree.index.mentioning(owner_word,
                                                               tree.prefix)}
        candidates += len(paths)
        # Files that also name the owner first: the likelier ones.
        paths.sort(key=lambda row: (row[0] not in named_owner,
                                    _is_test(row[0]), row[0]))
        for file_path, lang in paths:
            if time.monotonic() > stop_at:
                break
            checked += 1
            hits = _file_references(tree, file_path, lang, rx,
                                    own.get(file_path, ()), encodings)
            if hits:
                groups.append((tree, file_path, file_path in named_owner,
                               hits))
    notes = _index_notes(trees)
    if other_languages:
        notes.append("[left out: {} file(s) in other languages than the "
                     "definition's also contain this name ({})]".format(
                         sum(other_languages.values()),
                         ", ".join(sorted(other_languages))))
    if checked < candidates:
        notes.append("[stopped: time budget of {:.0f}s reached after {} of "
                     "{} candidate files; narrow with path]".format(
                         budget, checked, candidates))
    total = sum(len(g[3]) for g in groups)
    defined = ""
    if definitions:
        definitions.sort(key=lambda item: (item[0].label,) + _rank(item[1]))
        defined = "; ".join("{}:{}".format(s.path, s.line)
                            for _t, s in definitions[:4])
        if len(definitions) > 4:
            defined += " and {} more".format(len(definitions) - 4)
    if not total:
        lines = ["no use of `{}` found in the code of the outlined source "
                 "files (comments and strings do not count).".format(simple)]
        if defined:
            lines.append("defined at: " + defined)
        lines.append("Uses in strings, templates, configuration or other "
                     "file types are not covered; try search_files.")
        return "\n".join(lines + notes)

    fit = _fitter(ctx, reserve=500 + sum(len(n) for n in notes))
    fit.add("[`{}`: {} line(s) in {} file(s) use this name outside comments "
            "and strings. Name matches, not type-resolved: uses of other "
            "things named `{}` are included.]".format(
                simple, total, len(groups), simple))
    if defined:
        fit.add("defined at: " + defined)
    # Every file gets a share first; the room left goes to the files in order.
    room = max(len(groups), (fit.chars - fit.used_chars) // 70)
    if fit.tokens:
        room = min(room, max(len(groups), (fit.tokens - fit.used_tokens) // 22))
    share = max(1, room // max(1, len(groups)))
    left_out = []       # (path, lines not shown)
    label, section = None, None
    for tree, file_path, names_owner, hits in groups:
        if tree.label != label and (tree.label or label is not None):
            fit.add(_repo_line(tree) if tree.label else "working directory:")
        label = tree.label
        if owner_word and names_owner != section:
            section = names_owner
            fit.add("-- files that {} `{}` --".format(
                "also name" if names_owner else "do not name", owner_word))
        shown = 0
        if fit.add(file_path):
            current = False
            for line, text, symbol in hits[:share]:
                key = symbol.qualified if symbol is not None else None
                if key != current:
                    current = key
                    if not fit.add("  in {} ({}, line {})".format(
                            _label(symbol), symbol.kind, symbol.line)
                            if symbol is not None else "  at file level"):
                        break
                if not fit.add("    {}: {}".format(line, text)):
                    break
                shown += 1
        if shown < len(hits):
            left_out.append((file_path, len(hits) - shown))
    lines = [fit.text()]
    if left_out:
        left_out.sort(key=lambda item: -item[1])
        listed = ", ".join("{} {}".format(p, n) for p, n in left_out[:15])
        if len(left_out) > 15:
            listed += ", and {} more files".format(len(left_out) - 15)
        lines.append("[{} line(s) not shown, per file: {}. Narrow with "
                     "path.]".format(sum(n for _p, n in left_out), listed))
    return "\n".join(lines + notes)


# ----------------------------------------------------------------- code_map

def _place(symbols):
    """Give each definition of one file its depth (how many of the file's
    own definitions enclose it) and its level of detail: 1 = types and
    top-level functions, 2 = their members that can be called, 3 = the rest
    (fields, variables, nested functions)."""
    owners = {symbol.qualified for symbol in symbols}
    for symbol in symbols:
        depth = 0
        if symbol.scope:
            parts = symbol.scope.split(".")
            depth = sum(1 for i in range(1, len(parts) + 1)
                        if ".".join(parts[:i]) in owners)
        symbol.depth = depth
        if symbol.kind in TYPE_KINDS:
            symbol.detail = 1 if depth <= 1 else 3
        elif symbol.kind in CALLABLE_KINDS:
            symbol.detail = min(depth + 1, 3)
        else:
            symbol.detail = 3
    return symbols


def _outline_line(symbol, base=0):
    span = "{}-{}".format(symbol.line, symbol.last) \
        if symbol.last > symbol.line else str(symbol.line)
    extra = ""
    if symbol.extra and symbol.kind in TYPE_KINDS:
        extra = " ({})".format(symbol.extra.replace(",", ", "))
    return "{}{} {} {}{}".format("  " * (symbol.depth + base), span,
                                 symbol.kind, symbol.name, extra)


def _file_map(ctx, tree, depth, notes):
    index, path = tree.index, tree.prefix
    outline = _place(index.outline_of(path))
    rows = index.files(path)
    if not rows:
        if codemap.language_of(path) is None:
            raise ToolFailure(
                "no outline for this kind of file: {} (outlined: Java, "
                "JavaScript/TypeScript, Vue/Svelte, Python, SQL, MyBatis "
                "XML); use read_file".format(path))
        return "\n".join(["{} is not in the index (ignored by .gitignore or "
                          "in a skipped folder); use read_file".format(path)]
                         + notes)
    _path, lang, count, note = rows[0]
    if note in ("large", "binary", "generated", "unreadable"):
        return "\n".join(["{} has no outline: the file is {}; use search_files "
                          "or read_file with a line range".format(path, {
                              "large": "over 1 MB", "binary": "binary",
                              "generated": "generated or minified",
                              "unreadable": "unreadable"}[note])] + notes)
    if not outline:
        return "\n".join(["{}: no definitions found ({})".format(path, lang)]
                         + notes)
    levels = [depth] if depth else [3, 2, 1]
    for level in levels:
        chosen = [s for s in outline if s.detail <= level]
        fit = _fitter(ctx, reserve=300 + sum(len(n) for n in notes))
        fit.add("[outline of {} ({}): {} of {} definitions, as "
                "`lines kind name`{}]".format(
                    path, lang, len(chosen), len(outline),
                    "; " + note if note else ""))
        done = 0
        for symbol in chosen:
            if not fit.add(_outline_line(symbol)):
                break
            done += 1
        if done == len(chosen) or level == levels[-1]:
            break
    lines = [fit.text()]
    if done < len(chosen):
        lines.append("[cut: {} more definitions after line {} did not fit; "
                     "use find_definition for a name, or read_file with a "
                     "line range]".format(len(chosen) - done,
                                          chosen[done - 1].line if done else 0))
    elif len(chosen) < len(outline):
        hidden = {}
        for symbol in outline:
            if symbol.detail > level:
                hidden[symbol.kind] = hidden.get(symbol.kind, 0) + 1
        lines.append("[left out{}: {}{}]".format(
            "" if depth else " to fit",
            ", ".join("{} {}".format(n, k) for k, n in sorted(hidden.items())),
            "; depth=3 shows them" if depth and depth < 3 else ""))
    return "\n".join(lines + notes)


def _folder_of(path):
    return path.rpartition("/")[0]


def _query_words(query):
    return [w for w in re.split(r"[^\w$]+", (query or "").lower()) if w]


def _split(folder, members):
    """(files directly in the folder, {subfolder: its files})."""
    direct, below = [], {}
    cut = len(folder) + 1 if folder else 0
    for item in members:
        head, slash, _rest = item[0][cut:].partition("/")
        if slash:
            below.setdefault(folder + "/" + head if folder else head,
                             []).append(item)
        else:
            direct.append(item)
    return direct, below


def _folder_lines(files, room):
    """One line per folder. Starts from the whole tree and keeps opening
    the folded folder with the most files while the lines fit, so a large
    tree shows its big parts in detail and folds the small ones. Returns
    the lines and whether any folder is still folded."""
    folded = {"": (files,) + _split("", files)}
    opened = {}         # folder -> the files directly in it
    while True:
        best = None
        for folder, (members, _direct, below) in folded.items():
            if below and (best is None
                          or len(members) > len(folded[best][0])):
                best = folder
        if best is None:
            break
        _members, direct, below = folded[best]
        grows = len(below) + (1 if direct else 0) - 1
        if grows > 0 and len(folded) + len(opened) + grows > room:
            break
        del folded[best]
        if direct:
            opened[best] = direct
        for folder, members in below.items():
            folded[folder] = (members,) + _split(folder, members)
    rows = [(folder, members, bool(below))
            for folder, (members, _d, below) in folded.items()]
    rows += [(folder, members, False) for folder, members in opened.items()]
    lines = []
    for folder, members, more in sorted(rows, key=lambda row: row[0]):
        lines.append("{}/{}  {} files, {} definitions ({})".format(
            folder or ".", "**" if more else "", len(members),
            sum(count for _p, _l, count in members),
            ", ".join(sorted({lang for _p, lang, _c in members}))))
    return lines, any(more for _f, _m, more in rows)


def _folder_map(ctx, tree, depth, query, notes):
    index, prefix = tree.index, tree.prefix
    rows = index.files(prefix)
    files = [(p, lang, n) for p, lang, n, _note in rows if n]
    empty = len(rows) - len(files)
    where = prefix or "."
    if not files:
        return "\n".join(
            ["no outlined source files under {} (outlined: Java, JavaScript/"
             "TypeScript, Vue/Svelte, Python, SQL, MyBatis XML); use "
             "list_files".format(where)]
            + [n for n in [_skipped_note(tree)] if n] + notes)
    total = sum(n for _p, _l, n in files)
    words = _query_words(query)
    by_file = {}
    if words or depth != 1:
        for symbol in index.symbols(prefix):
            by_file.setdefault(symbol.path, []).append(symbol)
        for symbols in by_file.values():
            _place(symbols)
    tail = [n for n in [_skipped_note(tree)] if n] + notes
    reserve = 400 + sum(len(n) for n in tail)

    if words:
        scored = []
        for path, lang, count in files:
            low = path.lower()
            hits = [s for s in by_file.get(path, ())
                    if any(w in s.name.lower() for w in words)]
            score = 3 * len(hits) + 2 * sum(1 for w in words if w in low)
            if score:
                scored.append((_is_test(path), -score, path, hits))
        if not scored:
            return "\n".join(
                ["nothing under {} has {} in a definition name or path "
                 "({} files, {} definitions looked at); try search_files"
                 .format(where, " or ".join(repr(w) for w in words),
                         len(files), total)] + tail)
        scored.sort()
        fit = _fitter(ctx, reserve)
        fit.add("[code map of {} for {}: {} of {} files match in a "
                "definition name or path, best first; `name:line`]".format(
                    where, " ".join(words), len(scored), len(files)))
        done = 0
        for _test, _score, path, hits in scored:
            if not fit.add(path):
                break
            done += 1
            hits.sort(key=lambda s: (s.detail, s.line))
            for symbol in hits[:12]:
                if not fit.add("  {} {}:{}".format(symbol.kind,
                                                   symbol.qualified,
                                                   symbol.line)):
                    break
            if len(hits) > 12:
                fit.add("  ... {} more matching definitions".format(
                    len(hits) - 12))
        lines = [fit.text()]
        if done < len(scored):
            lines.append("[left out: {} more matching files; narrow path or "
                         "query]".format(len(scored) - done))
        return "\n".join(lines + tail)

    ranked = sorted(files, key=lambda f: (_is_test(f[0]), f[0].count("/"),
                                          -f[2], f[0]))
    levels = [depth] if depth else [3, 2, 1]
    for level in levels:
        fit = _fitter(ctx, reserve)
        head = "[code map of {}: {} source files, {} definitions; ".format(
            where, len(files), total)
        if level == 1:
            room = max(8, (fit.chars - 300) // 60)
            if fit.tokens:
                room = min(room, max(8, (fit.tokens - 100) // 20))
            folder_lines, folded = _folder_lines(files, room)
            fit.add(head + "depth 1 (folders{}). Give a folder as path for "
                    "its files.]".format("; `**` counts the subfolders too"
                                         if folded else ""))
            for line in folder_lines:
                fit.add(line)
            complete, kept = not fit.full, set(p for p, _l, _n in files)
            break
        fit.add(head + ("depth 2: a file's types and top-level functions as "
                        "`name:line`]" if level == 2 else
                        "depth 3: `lines kind name`, methods included]"))
        # Take files by rank while they fit, then print them in folder order.
        blocks = {}
        probe = _fitter(ctx, reserve + fit.used_chars + 200)
        probe.used_tokens = fit.used_tokens     # the heading is in already
        for path, lang, count in ranked:
            symbols = by_file.get(path, ())
            if level == 2:
                top = [s for s in symbols if s.detail == 1]
                names = ", ".join("{}:{}".format(s.name, s.line)
                                  for s in top[:NAMES_PER_FILE])
                if len(top) > NAMES_PER_FILE:
                    names += " (+{})".format(len(top) - NAMES_PER_FILE)
                block = ["  {}: {}".format(
                    path.rpartition("/")[2],
                    names or "{} definitions, none top-level".format(count))]
            else:
                block = ["  " + path.rpartition("/")[2]] + [
                    _outline_line(s, 2) for s in symbols if s.detail <= 2]
            folder = _folder_of(path)
            cost = block if folder in blocks else [folder + "/"] + block
            if not all(probe.add(line) for line in cost):
                break
            blocks.setdefault(folder, []).append((path, block))
        kept = {p for items in blocks.values() for p, _b in items}
        complete = len(kept) == len(files)
        if complete or level == levels[-1]:
            for folder in sorted(blocks):
                fit.add((folder or ".") + "/")
                for _path, block in sorted(blocks[folder]):
                    for line in block:
                        fit.add(line)
            break
    lines = [fit.text()]
    if not complete:
        missing = [f for f in files if f[0] not in kept]
        if level == 1:
            lines.append("[cut: not every folder fits; give a subfolder as "
                         "path]")
        else:
            folders = {}
            for path, _lang, _count in missing:
                folder = _folder_of(path) or "."
                folders[folder] = folders.get(folder, 0) + 1
            listed = ", ".join("{}/ {}".format(k, v) for k, v in sorted(
                folders.items(), key=lambda item: -item[1])[:12])
            if len(folders) > 12:
                listed += ", and {} more folders".format(len(folders) - 12)
            lines.append(
                "[left out: {} of {} files did not fit (tests and deeper "
                "folders go first), per folder: {}. Give a subfolder as "
                "path, a query, or depth=1.]".format(len(missing), len(files),
                                                     listed))
    if empty and level != 1:
        lines.append("[{} source file(s) without definitions not "
                     "listed]".format(empty))
    return "\n".join(lines + tail)


_IMPORTS = {
    "java": re.compile(r"^\s*import\s+(?:static\s+)?([\w.]+)", re.M),
    "python": re.compile(r"^\s*(?:from|import)\s+([A-Za-z_]\w*)", re.M),
    "js": re.compile(r"""(?:\bfrom|\brequire\(|^\s*import)\s*["']([^"'\n]+)""",
                     re.M),
}
LIBRARY_FILES = 300         # files looked at for the libraries in use
LIBRARIES = 12              # named in the overview


def _library(name, lang):
    """What an import is counted under, or None for one that says nothing
    about the code base."""
    if lang == "python":
        return None if name in sys.stdlib_module_names else name
    if lang == "js":
        if name[:1] in ".~#/$" or name.startswith(("@/", "node:")):
            return None
        return "/".join(name.split("/")[:2 if name[0] == "@" else 1])
    parts = [part for part in name.split(".") if part[:1].islower()]
    if not parts or parts[0] == "java":
        return None
    if parts[0] in ("jakarta", "javax") \
            or parts[:2] in (["org", "apache"], ["org", "eclipse"]):
        return ".".join(parts[:3])          # families of libraries
    return ".".join(parts[:2 if len(parts[0]) <= 3 else 1])


def _libraries(tree, files):
    """The libraries most files import. A small model otherwise takes the
    framework it knows best for granted and searches for names of that."""
    files = [(path, "js" if lang in ("javascript", "typescript", "vue",
                                     "svelte") else lang)
             for path, lang, _count in files]
    files = [item for item in files if item[1] in _IMPORTS]
    step = max(1, -(-len(files) // LIBRARY_FILES))
    local = {part for path, lang in files if lang == "python"
             for part in os.path.splitext(path)[0].split("/")}
    used = {}
    for path, lang in files[::step]:
        try:
            with open(os.path.join(tree.root, path.replace("/", os.sep)),
                      "rb") as handle:
                text, _exact = scan.decode(handle.read(16000),
                                           tree.index.encodings)
        except OSError:
            continue
        text = text or ""
        own = re.search(r"^\s*package\s+(\w+\.\w+)", text, re.M) \
            if lang == "java" else None
        for name in {_library(name, lang)
                     for name in _IMPORTS[lang].findall(text)}:
            if name and not (own and (name + ".").startswith(
                    own.group(1) + ".")) \
                    and not (lang == "python" and name in local):
                used[name] = used.get(name, 0) + 1
    ranked = sorted(used, key=lambda name: (-used[name], name))
    return [name for name in ranked if used[name] > 1][:LIBRARIES]


def overview(ctx, room=28):
    """What an explorer is told before it starts: the languages, the
    libraries imported most and the main folders of each tree, a repository
    inside a tree on one line."""
    blocks = []
    for tree in _trees(ctx, None, None):
        files = [(p, lang, n) for p, lang, n, _note in tree.index.files() if n]
        if not files:
            continue
        nested = tree.index.last.nested if tree.index.last else {}
        own = [item for item in files if not item[0].startswith(tuple(nested))]
        kinds = {}
        for _path, lang, _count in own or files:
            kinds[lang] = kinds.get(lang, 0) + 1
        lines = ["{}{} source files: {}".format(
            'repo "{}": '.format(tree.label) if tree.label else "",
            len(own or files), ", ".join("{} {}".format(n, k) for k, n in sorted(
                kinds.items(), key=lambda item: -item[1])))]
        libraries = _libraries(tree, own or files)
        if libraries:
            lines.append("libraries imported most: " + ", ".join(libraries))
        if own:
            lines += _folder_lines(own, room)[0]
        lines += ["{}  separate repository, {} source files".format(
            home, count) for home, count in sorted(nested.items()) if count]
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


@tool(
    "code_map",
    "Outline the source code under a folder or file: classes, functions and "
    "methods with line numbers, sized to fit. Start here in a large "
    "codebase, then repeat with a subfolder or file for more detail.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string",
                     "description": "Folder or file (default \".\")"},
            "depth": {"type": "integer",
                      "description": "1 folders, 2 files with their types "
                                     "and functions, 3 with methods. "
                                     "Default: the deepest that fits"},
            "query": {"type": "string",
                      "description": "Optional words; only files and "
                                     "definitions whose name or path "
                                     "contains one"},
            "repo": {"type": "string",
                     "description": "Optional attached repository name"},
        },
    },
    optional=True,
)
def code_map(ctx, path=".", depth=None, query=None, repo=None):
    try:
        depth = int(depth) if depth not in (None, "", 0, "0") else None
    except (TypeError, ValueError):
        raise ToolFailure("depth must be 1, 2 or 3")
    if depth is not None:
        depth = max(1, min(depth, 3))
    sandbox = ctx.sandbox
    base = sandbox.resolve(path or ".", must_exist=True, repo=repo)
    root = search.tree_root(ctx, base)
    prefix = os.path.relpath(base, root).replace(os.sep, "/")
    prefix = "" if prefix == "." else prefix
    label = ""
    for name, entry in sandbox.repos.items():
        if os.path.normcase(entry["root"]) == os.path.normcase(root):
            label = name
    tree = _Tree(label, root, prefix, _index_for(ctx, root, prefix))
    notes = _index_notes([tree])
    if not label and not tree.prefix and sandbox.repos:
        notes.append("[attached repositories are mapped separately: pass "
                     "repo= one of {}]".format(", ".join(sorted(sandbox.repos))))
    if os.path.isfile(base):
        return _file_map(ctx, tree, depth, notes)
    return _folder_map(ctx, tree, depth, query, notes)


# ------------------------------------------------------------- ask_explorer

@tool(
    "ask_explorer",
    "Hand a question about the code base to a read-only explorer. It "
    "searches and reads in a conversation of its own and returns only its "
    "answer with path:line evidence. Use it for questions that would take "
    "many searches or file reads.",
    {
        "type": "object",
        "properties": {
            "question": {"type": "string",
                         "description": "A self-contained question; name "
                                        "the folder, file or identifier it "
                                        "is about if you know it"},
        },
        "required": ["question"],
    },
    optional=True,
)
def ask_explorer(ctx, question):
    # Imported here: the explorer runs an agent loop, which itself imports
    # the tools.
    from . import explorer
    return explorer.delegate(ctx, question)
