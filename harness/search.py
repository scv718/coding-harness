"""Text search over the files of a tree: what the search_files tool runs.

A small search answers as it always did, with `path:line: text` lines. What
this module adds is an honest account of a large one: every file is looked
at before anything is cut, so the matches shown are spread over the files
and folders that have them, and whatever was not searched is named.
"""
import json
import os
import re
import subprocess
import sys
import time

from . import codemap, fileset, scan
from .scan import HIT_CAP, LINE_MATCHED, MAX_FILE_BYTES
from .tools import (IS_WINDOWS, SKIP_DIRS, ToolFailure, _fallback_encodings,
                    _rel)

MAX_FILES = 50000
MAX_CONTEXT = 5
SEARCH_SECONDS = 20.0
# Spent at most on repositories inside the tree when the search is not
# limited to one of them: they can hold a hundred times what the tree does.
NESTED_SECONDS = 5.0
COUNT_LINES = 60            # per-file or per-folder count lines shown
# Default-skipped folders that hold nothing a search is ever after; the
# others (node_modules, build, ...) are named when they were passed over.
QUIET_SKIPS = {".git", ".hg", ".svn", "__pycache__"}
# Searched right after the kinds of file codemap knows, before everything
# else: when time runs out in a tree full of documents and data, what is left
# unsearched should be those and not the source.
SOURCE_LIKE = set(
    ".bat .c .cc .cfg .cmake .conf .cpp .cs .css .dart .env .ex .gradle .go "
    ".graphql .groovy .h .hpp .html .ini .kt .kts .less .lua .m .mm .php .pl "
    ".properties .proto .ps1 .r .rb .rs .sass .scala .scss .sh .swift .tf "
    ".toml .yaml .yml".split())

# What search_files says about itself where the exploration features are
# switched on (ToolContext.tool_overrides); the default definition stays as
# it was, so agents without them are offered the same tool as before.
FULL_SPEC = {
    "description": "Regex-search text files under a path. Returns "
                   "'path:line: match'. Many matches are spread over the "
                   "files that have them, with counts per file.",
    "parameters": {
        "type": "object",
        "properties": {
            "pattern": {"type": "string",
                        "description": "Python regular expression."},
            "path": {"type": "string",
                     "description": "File or folder to search (default '.')."},
            "glob": {"type": "string",
                     "description": "Only files matching this wildcard, e.g. '*.py'."},
            "ignore_case": {"type": "boolean"},
            "fixed": {"type": "boolean",
                      "description": "Treat pattern as plain text, not a regex."},
            "files_only": {"type": "boolean",
                           "description": "Only list files with their match counts."},
            "context": {"type": "integer",
                        "description": "Lines to show around each match (0-5)."},
            "repo": {"type": "string",
                     "description": "Optional registered repository name."},
        },
        "required": ["pattern"],
    },
}


# ------------------------------------------------------------ the pattern

def analyse(pattern, flags):
    """(literal, folded, risky) for a regular expression.

    literal is text every matching line must contain (None when there is
    none worth testing for); a file without it is skipped unread by the
    pattern. folded says the literal is compared case-insensitively. risky
    marks patterns whose matching time is not bounded by the line length in
    practice - two or more open-ended repeats, a repeat around a choice of
    ways to match (alternatives, or a repeat of varying length), or a
    back-reference - which are therefore run where they can be stopped."""
    try:
        try:
            from re import _parser as parser
        except ImportError:                         # Python 3.10
            import sre_parse as parser
        tree = parser.parse(pattern, flags)
        state = getattr(tree, "state", None) or getattr(tree, "pattern", None)
        flags |= getattr(state, "flags", 0)
        repeats = [0]
        risky = [False]

        def weigh(items, again=False):
            # `again`: inside something that is matched more than once.
            for op, arg in items:
                name = str(op)
                if name in ("MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"):
                    if arg[1] > 100:
                        repeats[0] += 1
                    if again and arg[0] != arg[1]:
                        risky[0] = True         # (x?){30}, (.*a){12}
                    weigh(arg[2], again or arg[1] > 1)
                elif name == "SUBPATTERN":
                    weigh(arg[-1], again)
                elif name == "BRANCH":
                    if again:
                        risky[0] = True         # (a|aa)+
                    for branch in arg[1]:
                        weigh(branch, again)
                elif name in ("GROUPREF", "GROUPREF_EXISTS"):
                    risky[0] = True
                elif name in ("ASSERT", "ASSERT_NOT"):
                    weigh(arg[1], again)
                elif name == "ATOMIC_GROUP":
                    weigh(arg, again)

        def required(items):
            """Literal characters in order, None where the run breaks."""
            out = []
            for op, arg in items:
                name = str(op)
                if name == "LITERAL":
                    out.append(chr(arg))
                elif name == "SUBPATTERN" and not arg[1] and not arg[2]:
                    out.extend(required(arg[3]))
                elif name in ("MAX_REPEAT", "MIN_REPEAT") and arg[0] >= 1:
                    out.append(None)
                    out.extend(required(arg[2]))
                    out.append(None)
                else:
                    out.append(None)
            return out

        weigh(tree)
        runs, current = [], []
        for item in required(tree) + [None]:
            if item is None:
                runs.append("".join(current))
                current = []
            else:
                current.append(item)
        literal = max(runs, key=len) if runs else ""
        folded = bool(flags & re.IGNORECASE)
        if len(literal) < 2 or (folded and not literal.isascii()):
            literal = None
        return (literal.lower() if literal and folded else literal, folded,
                risky[0] or repeats[0] >= 2)
    except Exception:
        return None, False, True


# --------------------------------------------------------------- scanning

def _is_source(rel):
    return codemap.language_of(rel) is not None \
        or os.path.splitext(rel)[1].lower() in SOURCE_LIKE \
        or "." not in rel.rpartition("/")[2]


def _scan_apart(job, seconds):
    """Run the scan in a separate process that is stopped when its time is
    up; the only way to bound a pattern that backtracks without end.
    Returns (records, finished), or None when no process could do it."""
    extra = {"creationflags": 0x08000000} if IS_WINDOWS else {}
    try:
        proc = subprocess.Popen(
            [sys.executable, "-I", scan.__file__], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, **extra)
    except (OSError, ValueError, TypeError):
        return None
    payload = json.dumps(job).encode("utf-8")
    finished = True
    try:
        out, _ = proc.communicate(payload, timeout=seconds + 1.5)
    except subprocess.TimeoutExpired:
        finished = False
        proc.kill()
        try:
            out, _ = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            out = b""
    except BaseException:
        proc.kill()
        raise
    records = []
    for line in out.decode("ascii", errors="replace").splitlines():
        try:
            records.append(json.loads(line))
        except ValueError:
            break       # the line a stopped process was still writing
    if finished and not any("done" in record for record in records):
        return None     # it failed on its own; the caller scans here
    return records, finished


# -------------------------------------------------------------- reporting

class Fitter:
    """Collects output lines up to the size one tool result may have: the
    run's character limit and, when the model's context length is known,
    the share of it one result gets."""

    def __init__(self, ctx, reserve=0, around=()):
        """`around`: lines the caller puts around the collected ones (counts,
        closing notes). They are part of the same result, so their room
        comes out of this one's."""
        settings = getattr(ctx, "explore", None)
        tokens = getattr(settings, "result_tokens", None)
        reserve += sum(len(line) + 1 for line in around)
        self.chars = max(400, int(ctx.max_output_chars) - 200 - reserve)
        # Rough on purpose: the loop's own estimate counts about three
        # ASCII characters to a token and one token to any other character.
        self.tokens = int(tokens * 0.85) if tokens else None
        if self.tokens:
            self.tokens = max(1, self.tokens - sum(
                self._cost(line) for line in around))
        self.lines = []
        self.used_chars = 0
        self.used_tokens = 0
        self.full = False

    @staticmethod
    def _cost(line):
        wide = len(line) - len(line.encode("ascii", "ignore"))
        return (len(line) - wide + 3) // 3 + wide

    def add(self, line):
        if self.full:
            return False
        cost = self._cost(line)
        if self.used_chars + len(line) + 1 > self.chars or (
                self.tokens and self.used_tokens + cost > self.tokens):
            self.full = True
            return False
        self.lines.append(line)
        self.used_chars += len(line) + 1
        self.used_tokens += cost
        return True

    def text(self):
        return "\n".join(self.lines)


def _spread(files, room):
    """Pick which kept matches to show when there are more than fit: one
    from each file in turn, the files taken folder by folder in turn, so
    every folder and as many files as possible are represented.
    Returns {file index in `files`: number of matches to show}."""
    by_folder = {}
    for position, (rel, _count, hits) in enumerate(files):
        by_folder.setdefault(rel.rpartition("/")[0], []).append(position)
    order = []
    queues = [list(members) for _, members in sorted(by_folder.items())]
    while queues:
        for queue in queues:
            order.append(queue.pop(0))
        queues = [queue for queue in queues if queue]
    shown = {}
    taken = 0
    depth = 0
    while taken < room:
        progressed = False
        for position in order:
            if taken >= room:
                break
            if len(files[position][2]) > depth:
                shown[position] = depth + 1
                taken += 1
                progressed = True
        if not progressed:
            break
        depth += 1
    return shown


def _count_lines(files, limit=COUNT_LINES):
    """`path: N` lines, largest first; folders instead of files when there
    are too many files to list."""
    if len(files) <= limit:
        ranked = sorted(files, key=lambda item: (-item[1], item[0]))
        return ["{}: {}".format(rel, count) for rel, count, _ in ranked]
    depth = 1
    while True:
        groups = {}
        for rel, count, _ in files:
            parts = rel.split("/")
            key = "/".join(parts[:depth]) + "/" if len(parts) > depth else rel
            total, members = groups.get(key, (0, 0))
            groups[key] = (total + count, members + 1)
        deeper = depth < 6 and len(groups) < limit // 2
        if not deeper:
            break
        depth += 1
    ranked = sorted(groups.items(), key=lambda item: (-item[1][0], item[0]))
    lines = ["{}: {} in {} files".format(key, total, members)
             if key.endswith("/") else "{}: {}".format(key, total)
             for key, (total, members) in ranked[:limit]]
    if len(ranked) > limit:
        lines.append("... and {} more folders or files".format(
            len(ranked) - limit))
    return lines


def _ranks(files, nested):
    """The files in the order they are worth showing when not everything
    fits: the tree's own source, its other files, and what belongs to
    repositories inside it, which are often larger than the tree itself."""
    ranks = ([], [], [])
    for item in files:
        ranks[2 if item[0].startswith(nested) else
              0 if _is_source(item[0]) else 1].append(item)
    return ranks


def _nested_counts(files, nested):
    """One count line per repository inside the tree."""
    totals = {}
    for rel, count, _ in files:
        inside = max((base for base in nested if rel.startswith(base)),
                     key=len)
        total, members = totals.get(inside, (0, 0))
        totals[inside] = (total + count, members + 1)
    return ["{}: {} in {} files (separate repository; give it as path to "
            "search it)".format(base, total, members)
            for base, (total, members) in sorted(
                totals.items(), key=lambda item: (-item[1][0], item[0]))]


def _hit_lines(rel, hit, context):
    number, text, before, after = hit
    if not context:
        return ["{}:{}: {}".format(rel, number, text)]
    return (["{}-{}- {}".format(rel, n, t) for n, t in before]
            + ["{}:{}: {}".format(rel, number, text)]
            + ["{}-{}- {}".format(rel, n, t) for n, t in after])


def _coverage(listing, skipped, summary, scanned, total_files, seconds):
    """The lines that say what the search did not cover."""
    notes = []
    large = skipped.get("large") or []
    if large:
        notes.append("{} over {} MB ({}{})".format(
            len(large), MAX_FILE_BYTES // 1_000_000, ", ".join(large[:3]),
            ", ..." if len(large) > 3 else ""))
    for reason, label in (("binary", "binary"), ("unreadable", "unreadable")):
        if skipped.get(reason):
            notes.append("{} {}".format(len(skipped[reason]), label))
    if listing.ignored:
        notes.append("{} ignored by .gitignore".format(listing.ignored))
    passed_over = sorted(listing.skipped_dirs - QUIET_SKIPS)
    if passed_over:
        notes.append("folders skipped by default: {}".format(
            ", ".join(passed_over)))
    if listing.links:
        notes.append("{} links not followed".format(listing.links))
    if listing.unreadable:
        notes.append("{} unreadable folders".format(listing.unreadable))
    lines = []
    if notes:
        lines.append("[not searched: {}]".format("; ".join(notes)))
    if summary.get("replaced"):
        lines.append("[{} file(s) in no known text encoding were searched "
                     "with replacement characters]".format(
                         summary["replaced"]))
    if summary.get("cut"):
        lines.append("[{} line(s) over {} characters were searched only up "
                     "to that length]".format(summary["cut"], LINE_MATCHED))
    if listing.stopped:
        # A glob chooses among the files listed; it does not shorten the
        # listing.
        lines.append("[stopped listing files: {}; give a narrower path (a "
                     "glob does not help here)]".format(listing.stopped))
    if summary.get("stopped"):
        lines.append("[stopped: time budget of {:.0f}s reached after {} of "
                     "{} files{}, source files first; the rest was not "
                     "searched. Narrow path or glob, or use a simpler "
                     "pattern.]".format(
                         seconds, scanned, total_files,
                         " (the pattern did not finish on {})".format(
                             summary["stuck"]) if summary.get("stuck")
                         else ""))
    return lines


def run(ctx, pattern, path=".", glob=None, ignore_case=False, repo=None,
        context=None, files_only=False, fixed=False):
    if not isinstance(pattern, str) or not pattern:
        raise ToolFailure("pattern must be a non-empty string")
    flags = re.IGNORECASE if ignore_case else 0
    source = re.escape(pattern) if fixed else pattern
    try:
        rx = re.compile(source, flags)
    except re.error as exc:
        raise ToolFailure("invalid regex: {} (set fixed=true to search for "
                          "the text as it is)".format(exc))
    try:
        context = max(0, min(int(context or 0), MAX_CONTEXT))
    except (TypeError, ValueError):
        context = 0
    base = ctx.sandbox.resolve(path or ".", must_exist=True, repo=repo)
    root = tree_root(ctx, base)
    seconds = SEARCH_SECONDS
    if getattr(ctx, "deadline", None) is not None:
        seconds = max(1.0, min(seconds, ctx.deadline - time.time()))
    deadline = time.monotonic() + seconds
    listing = fileset.collect(root, base, SKIP_DIRS, max_files=MAX_FILES,
                              deadline=deadline)
    single = os.path.isfile(base)
    wanted = fileset.name_filter(glob)
    below = os.path.relpath(base, root).replace(os.sep, "/") + "/"
    rels = [rel for rel, _size, _mtime in listing.files
            if single or wanted(rel)
            or (rel.startswith(below) and wanted(rel[len(below):]))]
    # Source first (see SOURCE_LIKE), the tree before the repositories
    # inside it; results are put back in file order.
    place = {rel: at for at, rel in enumerate(rels)}
    nested = tuple(inside for inside in listing.nested
                   if not below.startswith(inside))
    rels.sort(key=lambda rel: not _is_source(rel))
    own = [rel for rel in rels if not rel.startswith(nested)]
    inner = [rel for rel in rels if rel.startswith(nested)]

    literal, folded, risky = analyse(source, flags)
    encodings = _fallback_encodings(ctx)
    files = []          # (rel, matching lines, kept hits)
    skipped = {}

    def sweep(rels, until):
        """Search these files; returns what the scan says about itself."""
        paths = [os.path.join(root, rel.replace("/", os.sep)) for rel in rels]
        records = None
        finished = True
        if risky and paths:
            job = {"pattern": source, "flags": flags, "paths": paths,
                   "literal": literal, "folded": folded, "context": context,
                   "encodings": encodings,
                   "seconds": max(0.5, until - time.monotonic())}
            apart = _scan_apart(job, job["seconds"])
            if apart is not None:
                records, finished = apart
        if records is None:
            records = scan.scan(paths, rx, literal, folded, context,
                                encodings, until)
        summary = {}
        at = 0
        found = []
        for record in records:
            if "done" in record:
                summary = record
            elif "at" in record:
                at = record["at"]
            elif "skip" in record:
                skipped.setdefault(record["skip"], []).append(
                    rels[record["i"]])
            else:
                found.append((rels[record["i"]], record["n"],
                              record["hits"]))
        if not finished:
            # The process had to be stopped inside one file: a pattern that
            # does not come back. What it reported before that file stands.
            found = [item for item in found if item[0] != rels[at]]
            summary = {"stopped": True, "done": at, "stuck": rels[at]}
        files.extend(found)
        return summary

    summary = sweep(own, deadline)
    scanned = summary.get("done", len(own))
    partly = None       # files searched of those in repositories inside
    if inner:
        inside = {"stopped": True, "done": 0}
        if not summary.get("stopped"):
            inside = sweep(inner, min(deadline,
                                      time.monotonic() + NESTED_SECONDS)
                           if own else deadline)
        for key in ("replaced", "cut"):
            if inside.get(key):
                summary[key] = summary.get(key, 0) + inside[key]
        if inside.get("stopped"):
            partly = inside.get("done", 0)
            scanned += partly
        else:
            scanned += len(inner)
    files.sort(key=lambda item: place[item[0]])
    notes = _coverage(listing, skipped, summary, min(scanned, len(own)),
                      len(own), seconds)
    if partly is not None:
        notes.append("[searched only in part, {} of {} files: the separate "
                     "repositories {}; give one as path to search it]".format(
                         partly, len(inner), ", ".join(sorted(
                             {base for base in nested
                              if any(rel.startswith(base)
                                     for rel in inner)}))))

    total = sum(count for _, count, _ in files)
    if not total:
        head = "no matches for {!r} (scanned {} files)".format(pattern, scanned)
        if summary.get("stopped") or listing.stopped or partly is not None:
            head = ("search not finished: no matches for {!r} in the {} files "
                    "searched so far".format(pattern, scanned))
        elif glob and not rels and listing.files:
            # A model that takes glob for the text to find repeats this
            # call with one name after another.
            head = ("nothing searched: no file here has a path matching glob "
                    "{!r}. glob only chooses files by name; to find a word "
                    "in the code give it as pattern and leave glob "
                    "out".format(glob))
        return "\n".join([head] + notes)

    out = Fitter(ctx, around=notes)
    if files_only:
        out.add("[{} matching lines in {} files]".format(total, len(files)))
        ranks = _ranks(files, nested)
        near = ranks[0] + ranks[1]
        for line in (_count_lines(near, limit=HIT_CAP)
                     + _nested_counts(ranks[2], nested) if near
                     else _count_lines(files, limit=HIT_CAP)):
            if not out.add(line):
                break
        return "\n".join(out.lines + notes)

    span = 1 + 2 * context
    kept = sum(len(hits) for _, _, hits in files)
    if total <= HIT_CAP and kept == total:
        # The ordinary case: everything fits, in file order.
        for position, (rel, _count, hits) in enumerate(files):
            for index, hit in enumerate(hits):
                if context and (position or index):
                    out.add("--")
                for line in _hit_lines(rel, hit, context):
                    out.add(line)
        if not out.full:
            return "\n".join(out.lines + notes)
        # It does not fit after all (long lines or a small context window).
        out = Fitter(ctx, around=notes)

    ranks = _ranks(files, nested)
    near = ranks[0] + ranks[1]
    per = "file" if len(near) <= COUNT_LINES else "folder"
    if near:
        counts = _count_lines(near) + _nested_counts(ranks[2], nested)
    else:           # the search was for those repositories
        counts = _count_lines(files)
        per = "file" if len(files) <= COUNT_LINES else "folder"
    room = Fitter(ctx, reserve=160, around=notes + counts)
    budget_lines = min(HIT_CAP, max(1, room.chars // 80)) // span
    if room.tokens:
        budget_lines = min(budget_lines, max(1, room.tokens // 30 // span))
    body = []
    displayed = 0
    left = max(1, budget_lines)
    for rank in ranks:
        shown = _spread(rank, left) if left > 0 and not room.full else {}
        for position in sorted(shown):
            rel, _count, hits = rank[position]
            for hit in hits[:shown[position]]:
                block = _hit_lines(rel, hit, context)
                if context and body:
                    block = ["--"] + block
                if not all(room.add(line) for line in block):
                    break
                body.extend(block)
                displayed += 1
                left -= 1
            if room.full:
                break
    head = ("[{} matching lines in {} files; showing {} spread over them, "
            "then the count per {}]".format(
                total, len(files), displayed, per))
    return "\n".join([head] + body + ["[matching lines per {}]".format(per)]
                     + counts + notes)


def tree_root(ctx, abs_path):
    """The working directory or attached repository an absolute path is in;
    the root that paths in results are relative to."""
    sandbox = ctx.sandbox
    norm = os.path.normcase(abs_path)
    # Same order as the paths other tools print (_rel): the working
    # directory first, then the attached repositories.
    for root in [sandbox.root] + [e["root"] for e in sandbox.repos.values()]:
        norm_root = os.path.normcase(root)
        if norm == norm_root or norm.startswith(norm_root + os.sep):
            return root
    raise ToolFailure("path is outside the working directory: {}".format(
        _rel(ctx, abs_path)))
