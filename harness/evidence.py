"""Finds dates in a draft that none of its sources has.

A wrong date looks like any other date, and a model that wrote it tends to
find nothing wrong when it reads its draft again. Whether the sources have
a date at all can be decided without a model, so only those lines are worth
a question.
"""
import os
import re

MAX_SOURCE_CHARS = 200000

_ORDINAL = re.compile(r"^\s*(?:#+\s*)?(?:[-*+]\s+)?(?:\*\*)?\d{1,2}[.)]\s"
                      r"(?!\d)")
# 2026. 12. 21. / 12. 21. / 12월 21일 / 12/21 / 2026-12-21, and the second
# half of a range that repeats only the day.
_DATE = re.compile(
    r"(?<![\d.,/-])"
    r"(?:(?P<year>(?:19|20)\d\d)\s?(?:[.\-/]|\ub144)\s?)?"
    r"(?:(?P<m1>\d{1,2})\s?\uc6d4\s?(?P<d1>\d{1,2})\s?\uc77c"
    r"|(?P<m2>\d{1,2})\.\s?(?P<d2>\d{1,2})\.(?!\d)"
    r"|(?P<m3>\d{1,2})[/-](?P<d3>\d{1,2})(?![\d/-]))"
    r"(?:\s?(?:\([^()\d]{1,3}\))?\s?~\s?(?P<to>\d{1,2})\s?(?:\.|\uc77c)"
    r"(?!\s?\d))?")


def _dates(text):
    """[(year or None, month, day, as written)] in the order they stand."""
    found = []
    for match in _DATE.finditer(text):
        month = match.group("m1") or match.group("m2") or match.group("m3")
        day = match.group("d1") or match.group("d2") or match.group("d3")
        if not (1 <= int(month) <= 12 and 1 <= int(day) <= 31):
            continue
        year = int(match.group("year")) if match.group("year") else None
        written = match.group(0).strip()
        found.append((year, int(month), int(day), written))
        if match.group("to"):
            found.append((year, int(month), int(match.group("to")), written))
    return found


def unsourced_dates(draft, sources):
    """[(line number, line, [dates as written])] for the lines with a date
    no source has. A year counts only when every mention of that day in the
    sources has a year and it is another one."""
    known = {}
    for text in sources:
        for year, month, day, _written in _dates(text):
            known.setdefault((month, day), set()).add(year)
    out = []
    for number, line in enumerate(draft.splitlines(), 1):
        strange = []
        for year, month, day, written in _dates(_ORDINAL.sub(" ", line)):
            if year is None and ("/" in written or "-" in written):
                continue            # as likely a fraction, a score, a code
            years = known.get((month, day))
            if (years is None or year and None not in years
                    and year not in years) and written not in strange:
                strange.append(written)
        if strange:
            out.append((number, line, strange))
    return out


def gather(ctx, written):
    """The texts a document was written from: the task and the files this
    run has read, without its own output and without attached style guides."""
    sources = [getattr(ctx, "task_text", None) or ""]
    root = ctx.sandbox.root
    own = {os.path.normcase(os.path.join(root, path)) for path in written}
    guides = [os.path.normcase(entry["root"]) + os.sep
              for entry in ctx.sandbox.repos.values() if entry.get("guide")]
    room = MAX_SOURCE_CHARS
    for path in getattr(ctx, "read_files", ()):
        norm = os.path.normcase(path)
        if norm in own or any(norm.startswith(guide) for guide in guides):
            continue
        try:
            with open(path, "rb") as fh:
                raw = fh.read(4 * room)
        except OSError:
            continue
        text = _text(raw, ctx)
        if text:
            sources.append(text[:room])
            room -= len(sources[-1])
        if room <= 0:
            break
    return [text for text in sources if text.strip()]


def _text(raw, ctx):
    from .tools import UndecodableText, _decode_text
    try:
        return _decode_text(raw, ctx)[0]
    except UndecodableText:
        return ""
