"""The inner loop of search_files: read files, try a pattern on each line.

It stands on its own (standard library only, no imports from the package)
because it also runs as a script in a process of its own. A regular
expression that backtracks without end cannot be interrupted from inside the
interpreter, so a pattern that could do that is scanned in a child process,
which is simply stopped when its time is up. Starting that process has to be
cheap, hence no dependence on the rest of the harness.
"""
import codecs
import json
import os
import re
import sys
import time

HIT_CAP = 150               # result lines shown
MAX_FILE_BYTES = 1_000_000  # larger files are reported, not searched
LINE_SHOWN = 300            # characters of a matching line that are shown
LINE_MATCHED = 5000         # characters of a line the pattern is tried on
KEEP_PER_FILE = 3           # matches kept per file once the cap is passed
READERS = 8                 # files read at the same time

_BOMS = (
    (codecs.BOM_UTF8, "utf-8"),
    (codecs.BOM_UTF16_LE, "utf-16-le"),
    (codecs.BOM_UTF16_BE, "utf-16-be"),
)


def decode(raw, encodings):
    """File bytes as text, read the way the file tools read them (a BOM
    first, then UTF-8, then the fallback encodings in order). Returns
    (text, exact); text is None for binary data, and exact is False when no
    encoding fitted and replacement characters stand in."""
    for bom, codec in _BOMS:
        if raw.startswith(bom):
            try:
                return raw[len(bom):].decode(codec), True
            except UnicodeDecodeError:
                break
    else:
        if b"\x00" not in raw[:8192]:
            for codec in ["utf-8"] + list(encodings):
                try:
                    return raw.decode(codec), True
                except (UnicodeDecodeError, LookupError):
                    continue
    if b"\x00" in raw:
        return None, False
    return raw.decode("utf-8", errors="replace"), False


def read_ahead(items, load):
    """load(item) for each item, in order, with a few items loaded ahead by
    threads. The first read of a file can take many times longer than later
    ones (a virus scanner looks at it), and that wait overlaps well."""
    if len(items) < 2 * READERS:
        for item in items:
            yield load(item)
        return
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(READERS) as pool:
        waiting = deque()
        try:
            for item in items:
                waiting.append(pool.submit(load, item))
                if len(waiting) >= 4 * READERS:
                    yield waiting.popleft().result()
            while waiting:
                yield waiting.popleft().result()
        finally:
            for future in waiting:
                future.cancel()


def _load(path):
    """(bytes, None), or (None, why the file is not searched)."""
    try:
        if os.path.getsize(path) > MAX_FILE_BYTES:
            return None, "large"
        with open(path, "rb") as fh:
            raw = fh.read(8192)
            if b"\x00" not in raw or raw.startswith(
                    tuple(bom for bom, _codec in _BOMS)):
                raw += fh.read()
            # else: binary, as decode() finds from its beginning alone
        return raw, None
    except OSError:
        return None, "unreadable"


def shown(line):
    line = line.strip()
    return line[:LINE_SHOWN] + "..." if len(line) > LINE_SHOWN else line


def scan(paths, rx, literal, folded, context, encodings, deadline=None,
         on_file=None):
    """Search the files in order. Yields one record per file that has
    something to report, then a summary:

        {"i": index, "n": matching lines, "hits": [[line, text, before,
         after], ...]}            before/after: [[line, text], ...]
        {"i": index, "skip": "large" | "binary" | "unreadable"}
        {"done": files looked at, "cut": over-long lines, "replaced":
         files read with replacement characters, "stopped": True on time}

    literal, when given, is text every matching line contains: a file
    without it is not searched line by line (folded: compare lower-cased).
    Every file's matches are counted. All of them are kept while the total
    still fits the result; after that only the first few of each file, so a
    large result can show something from everywhere."""
    search = rx.search
    total = cut = replaced = looked = 0
    stopped = False
    for index, (raw, problem) in enumerate(read_ahead(paths, _load)):
        if deadline is not None and time.monotonic() > deadline:
            stopped = True
            break
        if on_file is not None:
            on_file(index)
        looked += 1
        if problem:
            yield {"i": index, "skip": problem}
            continue
        text, exact = decode(raw, encodings)
        if text is None:
            yield {"i": index, "skip": "binary"}
            continue
        if not exact:
            replaced += 1
        if literal is not None:
            if folded:
                if text.isascii() and literal not in text.lower():
                    continue
            elif literal not in text:
                continue
        lines = text.splitlines()
        count = 0
        hits = []
        for number, line in enumerate(lines, 1):
            if len(line) > 500 or not number & 63:
                # Long lines are where a pattern can take its time, so the
                # clock is read before each of them (and now and then).
                if deadline is not None and time.monotonic() > deadline:
                    stopped = True
                    break
                if len(line) > LINE_MATCHED:
                    line = line[:LINE_MATCHED]
                    cut += 1
            if not search(line):
                continue
            count += 1
            total += 1
            if total <= HIT_CAP or len(hits) < KEEP_PER_FILE:
                before = after = ()
                if context:
                    before = [[n, shown(lines[n - 1])] for n in
                              range(max(1, number - context), number)]
                    after = [[n, shown(lines[n - 1])] for n in
                             range(number + 1,
                                   min(len(lines), number + context) + 1)]
                hits.append([number, shown(line), before, after])
        if count:
            yield {"i": index, "n": count, "hits": hits}
        if stopped:
            looked -= 1
            break
    yield {"done": looked, "cut": cut, "replaced": replaced,
           "stopped": stopped}


def main():
    """Worker entry: the job arrives on stdin as JSON; records leave on
    stdout one JSON object per line, unbuffered, each file announced with
    {"at": index} before it is read, so the parent knows how far the scan
    got if it has to stop this process."""
    job = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    rx = re.compile(job["pattern"], job["flags"])
    fd = sys.stdout.fileno()

    def emit(record):
        os.write(fd, (json.dumps(record) + "\n").encode("ascii"))

    for record in scan(job["paths"], rx, job["literal"], job["folded"],
                       job["context"], job["encodings"],
                       time.monotonic() + job["seconds"],
                       on_file=lambda index: emit({"at": index})):
        emit(record)


if __name__ == "__main__":
    main()
