"""Finds dates in a draft that none of its sources has.

A wrong date looks like any other date, and a model that wrote it tends to
find nothing wrong when it reads its draft again. Whether the sources have
a date at all can be decided without a model, so only those lines are worth
a question.
"""
import datetime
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


_BARE = re.compile(r"\d{1,2}\.\d{1,2}\.\Z")
_WEEKDAY = re.compile(r"\s?\([월화수목금토일]")

# Further ways a source writes a date: 2026.12.21, 26.12.21, 12.21,
# Dec 21, 2026, 21 December 2026. Too loose to hold a draft to (3.11 is as
# likely a version), but a date a source has in one of them is sourced.
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep",
           "oct", "nov", "dec")
_NAMED = r"(?:{})[a-z]*\.?".format("|".join(_MONTHS))
_LOOSE = re.compile(
    r"(?<![\d.,/-])(?:(?P<y1>(?:19|20)?\d\d)\s?\.\s?)?"
    r"(?P<m1>\d{1,2})\s?\.\s?(?P<d1>\d{1,2})(?!\d)"
    r"|\b(?P<m2>" + _NAMED + r")\s+(?P<d2>\d{1,2})(?:st|nd|rd|th)?\b"
    r"(?:,?\s+(?P<y2>(?:19|20)\d\d))?"
    r"|\b(?P<d3>\d{1,2})(?:st|nd|rd|th)?\s+(?P<m3>" + _NAMED + r")"
    r"(?:,?\s+(?P<y3>(?:19|20)\d\d))?", re.I)

# Words that name a day by its distance from another one. Where a source
# has one, the days it can stand for - counted from the dates the sources
# have - are sourced as well: a draft may write such a day out as a date.
_DAY_WORDS = {"그저께": -2, "그제": -2, "어제": -1, "오늘": 0, "금일": 0,
              "내일": 1, "명일": 1, "모레": 2, "글피": 3,
              "yesterday": -1, "today": 0, "tomorrow": 1}
_WEEK_WORDS = {"지난주": -1, "이번주": 0, "금주": 0, "다음주": 1, "차주": 1,
               "lastweek": -1, "thisweek": 0, "nextweek": 1}
# Not inside another word (국내일정), and not 오늘날 or 그제야.
_DAY_WORD = re.compile(
    r"(?<![가-힣A-Za-z])(?:{})(?!날|야|서야|[A-Za-z])".format(
        "|".join(_DAY_WORDS)), re.I)
_WEEK_WORD = re.compile(
    r"(?<![가-힣A-Za-z])(?:지난\s?주|이번\s?주|금주|다음\s?주|차주"
    r"|(?:last|this|next)\s+week\b)", re.I)


def _dates(text, bare=True):
    """[(year or None, month, day, as written)] in the order they stand.
    Without `bare` a `3.11.` that has no year, no space and no weekday
    after it is left out: as likely a version, a score, a section number."""
    found = []
    for match in _DATE.finditer(text):
        month = match.group("m1") or match.group("m2") or match.group("m3")
        day = match.group("d1") or match.group("d2") or match.group("d3")
        if not (1 <= int(month) <= 12 and 1 <= int(day) <= 31):
            continue
        year = int(match.group("year")) if match.group("year") else None
        written = match.group(0).strip()
        if not bare and _BARE.match(written) \
                and not _WEEKDAY.match(text, match.end()):
            continue
        found.append((year, int(month), int(day), written))
        if match.group("to"):
            found.append((year, int(month), int(match.group("to")), written))
    return found


def _loose_dates(text):
    """(year or None, month, day) of what _LOOSE finds."""
    for match in _LOOSE.finditer(text):
        year = match.group("y1") or match.group("y2") or match.group("y3")
        month = match.group("m1") or match.group("m2") or match.group("m3")
        day = match.group("d1") or match.group("d2") or match.group("d3")
        month = int(month) if month.isdigit() \
            else _MONTHS.index(month[:3].lower()) + 1
        if 1 <= month <= 12 and 1 <= int(day) <= 31:
            yield (int(year) if year and len(year) == 4 else None, month,
                   int(day))


def _reached(sources, known):
    """{(month, day): years} of the days a word like 내일 or 다음 주 in the
    sources can stand for, counted from each date in `known`. A week runs
    from Monday to Sunday. A date without a year is tried with the years
    the sources name (this year when they name none) and its days are kept
    without one."""
    days, weeks = set(), set()
    for text in sources:
        days.update(_DAY_WORDS[word.lower()]
                    for word in _DAY_WORD.findall(text))
        weeks.update(_WEEK_WORDS["".join(word.lower().split())]
                     for word in _WEEK_WORD.findall(text))
    out = {}
    if not days and not weeks:
        return out
    named = sorted({year for years in known.values() for year in years
                    if year}) or [datetime.date.today().year]
    for (month, day), years in known.items():
        for year in years:
            for guess in [year] if year else named:
                try:
                    base = datetime.date(guess, month, day)
                    monday = base - datetime.timedelta(base.weekday())
                    reached = [base + datetime.timedelta(n) for n in days]
                    reached += [monday + datetime.timedelta(7 * week + n)
                                for week in weeks for n in range(7)]
                except (ValueError, OverflowError):
                    continue
                for date in reached:
                    out.setdefault((date.month, date.day), set()).add(
                        date.year if year else None)
    return out


def unsourced_dates(draft, sources):
    """[(line number, line, [dates as written])] for the lines with a date
    no source has. A year counts only when every mention of that day in the
    sources has a year and it is another one."""
    known = {}
    for text in sources:
        for year, month, day, _written in _dates(text):
            known.setdefault((month, day), set()).add(year)
        for year, month, day in _loose_dates(text):
            known.setdefault((month, day), set()).add(year)
    for key, years in _reached(sources, known).items():
        known.setdefault(key, set()).update(years)
    out = []
    for number, line in enumerate(draft.splitlines(), 1):
        strange = []
        for year, month, day, written in _dates(_ORDINAL.sub(" ", line),
                                                bare=False):
            if year is None and ("/" in written or "-" in written):
                continue            # as likely a fraction, a score, a code
            years = known.get((month, day))
            if (years is None or year and None not in years
                    and year not in years) and written not in strange:
                strange.append(written)
        if strange:
            out.append((number, line, strange))
    return out


def gather(ctx, written, missed=None):
    """The texts a document was written from: the task and the files this
    run has read, without its own output and without attached style guides.
    `missed` collects the files that are not in them to their end."""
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
        text, whole = "", False
        if room > 0:
            try:
                with open(path, "rb") as fh:
                    raw = fh.read(4 * room)
                    whole = not fh.read(1)
            except OSError:
                raw = None
            text = _text(raw or b"", ctx)
            for cut in (1, 2, 3):
                # Cut off by the limit inside a character: only that
                # character goes, not the file.
                if text or whole or not raw:
                    break
                text = _text(raw[:-cut], ctx)
            whole = whole and (bool(text) or raw == b"") \
                and len(text) <= room
        if text:
            sources.append(text[:room])
            room -= len(sources[-1])
        if not whole and missed is not None:
            missed.append(path)
    return [text for text in sources if text.strip()]


def _text(raw, ctx):
    from .tools import UndecodableText, _decode_text
    try:
        return _decode_text(raw, ctx)[0]
    except UndecodableText:
        return ""
