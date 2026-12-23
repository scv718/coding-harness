"""The outlines of one source tree, kept in a small SQLite file so the tree
is read once and later runs only look at what changed.

The file lives outside the tree it describes (a repository being explored is
never written to): by default under the user's cache folder, one file per
tree. A file is read again only when its size or modification time changed,
and outlined again only when its content hash did. Several runs may use the
same index: writes go in short transactions, a busy index is used as it
stands, and an unreadable or outdated one is rebuilt.
"""
import hashlib
import os
import sqlite3
import time

from . import codemap, fileset, scan

VERSION = 2                 # change when the stored outlines would differ
MAX_FILE_BYTES = 1_000_000  # larger files are listed as skipped
MAX_FILES = 200000
LONG_LINE = 5000            # a source line this long means generated code
BUILD_SECONDS = 60.0        # one call spends at most this long indexing
NESTED_SECONDS = 5.0        # of that, on repositories inside the tree
BUSY_SECONDS = 10           # wait for another run's write
BATCH_FILES = 200
BATCH_SECONDS = 1.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, lang TEXT NOT NULL,
    size INTEGER, mtime INTEGER, hash TEXT, package TEXT, note TEXT,
    idents TEXT, nsym INTEGER);
CREATE TABLE IF NOT EXISTS symbols (
    file INTEGER NOT NULL, kind TEXT, name TEXT, scope TEXT, line INTEGER,
    last INTEGER, sig TEXT, extra TEXT);
CREATE INDEX IF NOT EXISTS symbols_name ON symbols (name);
CREATE INDEX IF NOT EXISTS symbols_file ON symbols (file);
"""
_TABLES = ("symbols", "files", "meta")

SYMBOL_COLUMNS = ("s.kind, s.name, s.scope, s.line, s.last, s.sig, s.extra, "
                  "f.path, f.package, f.lang")


class Symbol:
    __slots__ = ("kind", "name", "scope", "line", "last", "sig", "extra",
                 "path", "package", "lang", "depth", "detail")

    def __init__(self, row):
        (self.kind, self.name, self.scope, self.line, self.last, self.sig,
         self.extra, self.path, self.package, self.lang) = row
        self.depth = 0      # set by whoever lays an outline out
        self.detail = 1

    @property
    def qualified(self):
        return (self.scope + "." if self.scope else "") + self.name

    @property
    def full(self):
        """Package (or module) and scope, the part a qualified name is
        matched against."""
        return ".".join(p for p in (self.package, self.scope) if p)


class Report:
    """What one refresh did and what it left out."""

    def __init__(self):
        self.listed = 0         # source files in the tree
        self.read = 0           # files read again
        self.outlined = 0       # files outlined again
        self.removed = 0
        self.pending = 0        # changed files not reached in time
        self.seconds = 0.0
        self.stopped = False    # the listing itself was cut short
        self.busy = False       # another run held the index
        self.note = ""
        self.unnamed = 0        # files whose name cannot be stored
        self.nested = {}        # repositories inside the tree: source files
        self.waiting = []       # those of them the rest is in, once all
        #                         of the tree's own files are read


def default_dir():
    """Where indexes go unless told otherwise: the user's cache folder."""
    named = os.environ.get("HARNESS_INDEX_DIR")
    if named:
        return os.path.abspath(os.path.expanduser(named))
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.join(
            os.path.expanduser("~"), "AppData", "Local")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(
            os.path.expanduser("~"), ".cache")
    return os.path.join(base, "coding-harness", "index")


def _norm(path):
    return os.path.normcase(os.path.realpath(path))


def _within(path, roots):
    norm = _norm(path)
    for root in roots:
        norm_root = _norm(root)
        if norm == norm_root or norm.startswith(norm_root.rstrip(os.sep) + os.sep):
            return True
    return False


def _escape(text):
    """Text for use inside a LIKE pattern (ESCAPE '\\')."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _busy(exc):
    text = str(exc)
    return isinstance(exc, sqlite3.OperationalError) and (
        "locked" in text or "busy" in text)


def _generated(text):
    """True for minified or generated code: outlining it gives noise."""
    if len(text) < 20000:
        return False
    longest = max((len(line) for line in text.split("\n", 400)[:400]), default=0)
    return longest > LONG_LINE


class Index:
    def __init__(self, root, index_dir=None, keep_out=(), skip_dirs=(),
                 encodings=()):
        self.root = os.path.realpath(root)
        self.skip_dirs = skip_dirs
        self.encodings = list(encodings)
        self.note = ""          # why the index is not where it would be
        self.db = None
        self.path = None
        self.last = None        # the latest Report
        self.checked = 0.0      # monotonic time of the latest refresh
        self._repairing = False
        folder = index_dir or default_dir()
        # Never inside a tree being explored, the indexed one included.
        if _within(folder, [self.root] + list(keep_out)):
            self.note = ("the index folder is inside an explored tree, so "
                         "the index is kept in memory for this run only")
        else:
            digest = hashlib.sha1(_norm(self.root).encode(
                "utf-8", "surrogatepass")).hexdigest()[:12]
            name = "".join(c if c.isalnum() or c in "-_." else "_"
                           for c in os.path.basename(self.root))[:40] or "root"
            self.path = os.path.join(folder, "{}-{}.db".format(name, digest))
        self._open()

    # ------------------------------------------------------------- storage

    def _connect(self, path):
        db = sqlite3.connect(path or ":memory:", timeout=BUSY_SECONDS,
                             isolation_level=None, check_same_thread=False)
        try:
            db.execute("PRAGMA synchronous = OFF")  # a lost index is rebuilt
        except sqlite3.Error:
            # Not a database at all. Let go of the file before the caller
            # replaces it; an open handle would keep it in place.
            db.close()
            raise
        return db

    def _in_memory(self, why):
        self.path = None
        self.note = why
        self.db = self._connect(None)
        self._create()

    def _create(self):
        db = self.db
        db.execute("BEGIN IMMEDIATE")
        try:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            stale = version not in (0, VERSION)
            if not stale and version == VERSION:
                row = db.execute(
                    "SELECT value FROM meta WHERE key = 'root'").fetchone()
                stale = row is None or row[0] != _norm(self.root)
            if stale:
                for table in _TABLES:
                    db.execute("DROP TABLE IF EXISTS {}".format(table))
            for statement in _SCHEMA.split(";"):
                if statement.strip():
                    db.execute(statement)
            db.execute("INSERT OR REPLACE INTO meta VALUES ('root', ?)",
                       (_norm(self.root),))
            db.execute("PRAGMA user_version = {}".format(VERSION))
            db.execute("COMMIT")
        except BaseException:
            self._rollback()
            raise

    def _rollback(self):
        try:
            self.db.execute("ROLLBACK")
        except sqlite3.Error:
            pass

    def _open(self, retry=True):
        if self.path is None:
            self.db = self._connect(None)
            self._create()
            return
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            self.db = self._connect(self.path)
            self._create()
            check = self.db.execute("PRAGMA quick_check(1)").fetchone()
            if not check or check[0] != "ok":
                raise sqlite3.DatabaseError("index failed its check")
        except (sqlite3.DatabaseError, OSError) as exc:
            if _busy(exc):
                # Another run is writing; what is on disk is still usable.
                return
            self._discard(retry, exc)

    def _discard(self, retry, exc):
        """The index file cannot be used: start it again, or go without."""
        self.close()
        path = self.path
        if retry and path:
            try:
                for extra in ("", "-journal", "-wal", "-shm"):
                    if os.path.exists(path + extra):
                        os.remove(path + extra)
                self._open(retry=False)
                if self.path:           # not one kept in memory after all
                    self.note = ("the index was unreadable and has been "
                                 "rebuilt")
                return
            except OSError:
                pass
        self._in_memory("the index file could not be used ({}), so the "
                        "index is kept in memory for this run only".format(
                            type(exc).__name__))

    def close(self):
        if self.db is not None:
            try:
                self.db.close()
            except sqlite3.Error:
                pass
            self.db = None

    def _guard(self, action):
        """Run a read or write; a damaged index is rebuilt once and the
        action tried again."""
        try:
            return action()
        except sqlite3.DatabaseError as exc:
            if _busy(exc) or self._repairing:
                raise
            # Without its traceback: that would keep the failed statement,
            # and with it the file, open while the file is replaced.
            failure = exc.with_traceback(None)
        self._rollback()
        self._repairing = True
        try:
            self._discard(True, failure)
            try:
                self.refresh()
                return action()
            except sqlite3.DatabaseError as exc:
                if _busy(exc):
                    raise
                # The fresh file fails too (a full or broken disk).
                self.close()
                self._in_memory("the index file could not be used ({}), so "
                                "the index is kept in memory for this run "
                                "only".format(type(exc).__name__))
                self.refresh()
                return action()
        finally:
            self._repairing = False

    # ------------------------------------------------------------- refresh

    def refresh(self, deadline=None, seconds=BUILD_SECONDS, prefix=""):
        """Bring the index in line with the tree. `deadline` (monotonic)
        and `seconds` bound the work; what was not reached stays pending
        and is picked up by the next call. The tree's own files come first;
        repositories inside it get NESTED_SECONDS a call, except the one
        `prefix` points into, which counts as the tree's own."""
        started = time.monotonic()
        limit = started + seconds
        if deadline is not None:
            limit = min(limit, deadline)
        try:
            report = self._guard(lambda: self._refresh(limit, prefix))
        except sqlite3.OperationalError as exc:
            if not _busy(exc):
                raise
            self._rollback()
            report = Report()
            report.busy = True
            report.note = ("another run is updating the index; it is used "
                           "as it stands")
        report.seconds = time.monotonic() - started
        self.last = report
        self.checked = time.monotonic()
        return report

    def _refresh(self, limit, prefix=""):
        report = Report()
        db = self.db
        listing = fileset.collect(self.root, None, self.skip_dirs,
                                  max_files=MAX_FILES, deadline=limit)
        report.stopped = bool(listing.stopped)
        report.nested = dict.fromkeys(listing.nested, 0)

        def home(path):
            return next((r for r in listing.nested if path.startswith(r)), "")

        wanted = home(prefix + "/")
        known = {row[0]: row[1:] for row in db.execute(
            "SELECT path, id, size, mtime, note FROM files")}
        todo, later = [], []
        seen = set()
        for rel, size, mtime in listing.files:
            if codemap.language_of(rel) is None:
                continue
            try:
                rel.encode("utf-8")
            except UnicodeEncodeError:
                # A name that is not valid Unicode: the index cannot hold it.
                report.unnamed += 1
                continue
            report.listed += 1
            seen.add(rel)
            inside = home(rel)
            if inside:
                report.nested[inside] += 1
            old = known.get(rel)
            # A file that could not be opened is tried again: whatever held
            # it (another program writing it) may have let go.
            if old is None or old[1] != size or old[2] != mtime \
                    or old[3] == "unreadable":
                (later if inside and inside != wanted else todo).append(
                    (rel, size, mtime))
        gone = [] if report.stopped else [p for p in known if p not in seen]

        position = 0
        first = len(todo)
        todo += later
        loaded = scan.read_ahead(todo, self._load)
        while position < len(todo) or gone:
            if position >= first and later:
                limit = min(limit, time.monotonic() + NESTED_SECONDS)
                later = []
            if time.monotonic() > limit:
                break
            db.execute("BEGIN IMMEDIATE")
            try:
                for path in gone:
                    self._forget(known[path][0])
                    report.removed += 1
                gone = []
                batch_end = time.monotonic() + BATCH_SECONDS
                count = 0
                stop = first if position < first else len(todo)
                while position < stop and count < BATCH_FILES:
                    now = time.monotonic()
                    if now > limit or now > batch_end:
                        break
                    rel, size, mtime = todo[position]
                    self._index_file(rel, size, mtime, report, *next(loaded))
                    position += 1
                    count += 1
                db.execute("COMMIT")
            except BaseException:
                self._rollback()
                raise
        loaded.close()
        report.pending = len(todo) - position
        if position >= first:
            report.waiting = sorted({home(rel)
                                     for rel, _, _ in todo[position:]})
        return report

    def _forget(self, file_id):
        self.db.execute("DELETE FROM symbols WHERE file = ?", (file_id,))
        self.db.execute("DELETE FROM files WHERE id = ?", (file_id,))

    def _load(self, item):
        """(bytes, note) of one listed file."""
        rel, size, _mtime = item
        if size > MAX_FILE_BYTES:
            return b"", "large"
        try:
            with open(os.path.join(self.root, rel.replace("/", os.sep)),
                      "rb") as handle:
                raw = handle.read(MAX_FILE_BYTES + 1)
        except OSError:
            return b"", "unreadable"
        return raw, "large" if len(raw) > MAX_FILE_BYTES else ""

    def _index_file(self, rel, size, mtime, report, raw, note):
        db = self.db
        report.read += 1
        # Looked up here, inside the write transaction: another run may
        # have stored this file since the tree was compared with the index.
        old = db.execute("SELECT id, size, mtime, hash FROM files "
                         "WHERE path = ?", (rel,)).fetchone()
        text, digest = None, ""
        if not note:
            digest = hashlib.sha1(raw).hexdigest()
            if old is not None and old[3] == digest:
                # Touched but not changed: only the stamp moves on.
                db.execute("UPDATE files SET size = ?, mtime = ? "
                           "WHERE id = ?", (size, mtime, old[0]))
                return
            text, _exact = scan.decode(raw, self.encodings)
            if text is None:
                note = "binary"
            elif _generated(text):
                note, text = "generated", None
        if old is not None:
            self._forget(old[0])
        lang = codemap.language_of(rel)
        src = codemap.outline(rel, text) if text is not None else None
        if src is None:
            db.execute(
                "INSERT INTO files (path, lang, size, mtime, hash, package, "
                "note, idents, nsym) VALUES (?, ?, ?, ?, ?, '', ?, '', 0)",
                (rel, lang.name, size, mtime, digest, note))
            return
        report.outlined += 1
        idents = ""
        if src.symbols or lang.syntax != "xml":
            # Only the outlined kinds of XML are worth searching for names.
            idents = " " + " ".join(sorted(
                w for w in codemap.identifiers(src.code) if len(w) > 1)) + " "
        cursor = db.execute(
            "INSERT INTO files (path, lang, size, mtime, hash, package, "
            "note, idents, nsym) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (rel, lang.name, size, mtime, digest, src.package, src.note,
             idents, len(src.symbols)))
        file_id = cursor.lastrowid
        db.executemany(
            "INSERT INTO symbols VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(file_id, s[0], s[1], s[2], s[3], s[4], s[5], s[6])
             for s in src.symbols])

    # ------------------------------------------------------------- queries

    def _rows(self, sql, args=()):
        return self._guard(lambda: self.db.execute(sql, args).fetchall())

    def _symbols(self, where, args, order="f.path, s.line"):
        rows = self._rows(
            "SELECT {} FROM symbols s JOIN files f ON f.id = s.file "
            "WHERE {} ORDER BY {}".format(SYMBOL_COLUMNS, where, order), args)
        return [Symbol(row) for row in rows]

    @staticmethod
    def _under(prefix, column="f.path"):
        if not prefix or prefix == ".":
            return "1 = 1", ()
        return ("({0} = ? OR {0} LIKE ? ESCAPE '\\')".format(column),
                (prefix, _escape(prefix) + "/%"))

    def files(self, prefix=""):
        """(path, language, definitions, note) of the indexed files."""
        where, args = self._under(prefix, "path")
        return self._rows("SELECT path, lang, nsym, note FROM files WHERE {} "
                          "ORDER BY path".format(where), args)

    def symbols(self, prefix=""):
        where, args = self._under(prefix)
        return self._symbols(where, args)

    def named(self, name, prefix="", exact=True):
        where, args = self._under(prefix)
        test = "s.name = ?" if exact else "s.name = ? COLLATE NOCASE"
        return self._symbols(test + " AND " + where, (name,) + tuple(args))

    def similar(self, name, limit=8):
        """Names that contain `name`, for a hint when nothing matches."""
        rows = self._rows(
            "SELECT DISTINCT name FROM symbols WHERE name LIKE ? ESCAPE '\\' "
            "ORDER BY length(name) LIMIT ?",
            ("%" + _escape(name) + "%", limit))
        return [row[0] for row in rows]

    def subtypes(self, name):
        """Types whose declaration names `name` as a parent."""
        return self._symbols(
            "s.extra != '' AND (',' || s.extra || ',') LIKE ? ESCAPE '\\'",
            ("%," + _escape(name) + ",%",))

    def members(self, path, scope, name=None):
        where = "f.path = ? AND s.scope = ?"
        args = [path, scope]
        if name is not None:
            where += " AND s.name = ?"
            args.append(name)
        return self._symbols(where, tuple(args))

    def in_scope(self, scope, name=None):
        """Definitions whose scope is exactly `scope`, in any file."""
        where, args = "s.scope = ?", [scope]
        if name is not None:
            where += " AND s.name = ?"
            args.append(name)
        return self._symbols(where, tuple(args))

    def mentioning(self, name, prefix=""):
        """Paths of the files whose code contains the identifier."""
        where, args = self._under(prefix, "path")
        rows = self._rows(
            "SELECT path, lang FROM files WHERE instr(idents, ?) > 0 AND {} "
            "ORDER BY path".format(where), (" " + name + " ",) + tuple(args))
        return rows

    def outline_of(self, path):
        return self._symbols("f.path = ?", (path,), "s.line, s.last DESC")

    def skipped(self, prefix=""):
        """{reason: [paths]} of the files that have no outline."""
        where, args = self._under(prefix, "path")
        out = {}
        for path, note in self._rows(
                "SELECT path, note FROM files WHERE note IN ('large', "
                "'binary', 'generated', 'unreadable') AND {} "
                "ORDER BY path".format(where), args):
            out.setdefault(note, []).append(path)
        return out

    def totals(self):
        files = self._rows("SELECT count(*), coalesce(sum(nsym), 0) FROM files")
        return files[0][0], files[0][1]
