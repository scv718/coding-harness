"""Which files a search or the code index covers.

One listing serves both. It honours .gitignore (through git when the tree is
a git checkout, otherwise through the rules read here), never descends into a
linked directory, and leaves out files whose link points outside the tree, so
a walk can neither loop nor leave the sandbox.
"""
import fnmatch
import os
import re
import shutil
import stat
import subprocess
import time

GIT_TIMEOUT = 20
IS_WINDOWS = os.name == "nt"
_MOUNT_POINT = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)


class Listing:
    """Files below one start point, relative to the tree root with "/"."""

    def __init__(self):
        self.files = []            # (rel, size, mtime_ns)
        self.ignored = 0           # entries left out by .gitignore
        self.skipped_dirs = set()  # default-skipped folder names that were met
        self.links = 0             # links not followed or pointing outside
        self.nested = []           # repositories inside the tree (submodules)
        self.unreadable = 0        # folders that could not be listed
        self.source = "walk"       # "git" when git supplied the file names
        self.stopped = None        # why the listing is incomplete, if it is


def walk_order(rel):
    """Sort key giving the order of a top-down walk: a folder's own files
    first, then its subfolders by name."""
    parts = rel.split("/")
    return [(1, part) for part in parts[:-1]] + [(0, parts[-1])]


def _norm(path):
    return os.path.normcase(os.path.realpath(path))


def _inside(path, norm_root):
    norm = _norm(path)
    return norm == norm_root or norm.startswith(norm_root + os.sep)


def _is_link(path, entry=None):
    """True for a symlink and, on Windows, a junction. Cloud-storage
    placeholders are reparse points too but are ordinary folders here."""
    try:
        if entry is not None:
            if entry.is_symlink():
                return True
            info = entry.stat(follow_symlinks=False) if IS_WINDOWS else None
        else:
            info = os.lstat(path)
            if stat.S_ISLNK(info.st_mode):
                return True
        if IS_WINDOWS and info is not None \
                and getattr(info, "st_file_attributes", 0) \
                & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            return getattr(info, "st_reparse_tag", 0) == _MOUNT_POINT
    except OSError:
        return True
    return False


# --------------------------------------------------------------- .gitignore

def _glob_regex(pattern):
    """One .gitignore pattern as a regular expression over a "/" path."""
    out = []
    i, n = 0, len(pattern)
    while i < n:
        c = pattern[i]
        if c == "*":
            if pattern.startswith("**", i):
                i += 2
                if i < n and pattern[i] == "/":
                    out.append("(?:.*/)?")
                    i += 1
                else:
                    out.append(".*")
                continue
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "[":
            end = pattern.find("]", i + 2)
            if end < 0:
                out.append(re.escape(c))
            else:
                body = pattern[i + 1:end]
                if body[:1] in ("!", "^"):
                    body = "^" + body[1:]
                out.append("[" + body.replace("\\", "\\\\") + "]")
                i = end
        elif c == "\\" and i + 1 < n:
            i += 1
            out.append(re.escape(pattern[i]))
        else:
            out.append(re.escape(c))
        i += 1
    return "".join(out)


def name_filter(glob):
    """A test for paths ("/" separated) against a wildcard as the file tools
    take it: on the file name, or on the path when it contains a "/", where
    `**/` stands for any number of folders, none included."""
    if not glob:
        return lambda rel: True
    if "/" not in glob:
        return lambda rel: fnmatch.fnmatch(rel.rpartition("/")[2], glob)
    pattern = glob[2:] if glob.startswith("./") else glob.lstrip("/")
    try:
        rx = re.compile(_glob_regex(pattern) + r"\Z",
                        re.IGNORECASE if IS_WINDOWS else 0)
    except re.error:
        return lambda rel: fnmatch.fnmatch(rel, glob)
    return lambda rel: rx.match(rel) is not None


class IgnoreRules:
    """The patterns of one .gitignore file. `base` is its folder relative to
    the tree root ("" for the root itself)."""

    def __init__(self, base, text):
        self.base = base
        # (compiled regex, negated, directories only, matched on the name)
        self.rules = []
        bodies = {True: [], False: []}
        flags = re.IGNORECASE if IS_WINDOWS else 0
        for line in text.splitlines():
            if line.endswith("\\ "):
                line = line[:-2] + " "
            else:
                line = line.rstrip(" \t")
            if not line or line.startswith("#"):
                continue
            negated = line.startswith("!")
            if negated:
                line = line[1:]
            if line.startswith("\\") and line[1:2] in ("#", "!"):
                line = line[1:]
            dir_only = line.endswith("/")
            line = line.rstrip("/")
            if not line:
                continue
            # A slash at the start or in the middle ties the pattern to this
            # folder; without one it matches a name at any depth below it.
            on_name = "/" not in line
            body = _glob_regex(line.lstrip("/"))
            try:
                rx = re.compile(body + r"\Z", flags)
            except re.error:
                continue
            self.rules.append((rx, negated, dir_only, on_name))
            bodies[on_name].append(body)
        # Most paths match no pattern at all; one combined test for the
        # name patterns and one for the path patterns says so quickly.
        self.any = {
            on_name: re.compile(
                "(?:" + "|".join("(?:{})".format(b) for b in found)
                + r")\Z", flags) if found else None
            for on_name, found in bodies.items()}

    def decide(self, rel, is_dir):
        """True = ignored, False = re-included, None = no pattern applies."""
        sub = rel[len(self.base) + 1:] if self.base else rel
        name = sub.rpartition("/")[2]
        by_name, by_path = self.any[True], self.any[False]
        if not (by_name is not None and by_name.match(name)) \
                and not (by_path is not None and by_path.match(sub)):
            return None
        for rx, negated, dir_only, on_name in reversed(self.rules):
            if dir_only and not is_dir:
                continue
            if rx.match(name if on_name else sub):
                return not negated
        return None


def _load_rules(folder, base):
    path = os.path.join(folder, ".gitignore")
    try:
        if os.path.getsize(path) > 1_000_000:
            return None
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            rules = IgnoreRules(base, fh.read())
    except OSError:
        return None
    return rules if rules.rules else None


def _ignored(chain, rel, is_dir):
    # The deepest .gitignore with an opinion wins, as in git.
    for rules in reversed(chain):
        verdict = rules.decide(rel, is_dir)
        if verdict is not None:
            return verdict
    return False


# ---------------------------------------------------------------------- git

_git_ok = {}


def _git(folder, args, timeout=GIT_TIMEOUT):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    extra = {"creationflags": 0x08000000} if IS_WINDOWS else {}
    return subprocess.run(["git", "-C", folder] + args, capture_output=True,
                          timeout=timeout, env=env,
                          stdin=subprocess.DEVNULL, **extra)


def git_usable(folder):
    """True when git can say what is ignored below this folder: git exists,
    the folder is inside a work tree, and it is not itself an ignored folder
    of that repository (git would then call everything in it ignored)."""
    if folder in _git_ok:
        return _git_ok[folder]
    ok = False
    if shutil.which("git"):
        try:
            # 1 = not ignored, 0 = ignored, 128 = no repository here.
            ok = _git(folder, ["check-ignore", "-q", "."]).returncode == 1
        except (OSError, subprocess.SubprocessError):
            ok = False
    _git_ok[folder] = ok
    return ok


def git_ignored(folder):
    """Untracked entries git ignores below `folder`, relative to it; a
    folder ignored as a whole is one name ending in "/". None when git
    cannot be asked. Tracked files are never in this set, as in git."""
    if not git_usable(folder):
        return None
    try:
        proc = _git(folder, ["ls-files", "-z", "-oi", "--exclude-standard",
                             "--directory"])
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return {name for name in
            proc.stdout.decode("utf-8", errors="replace").split("\0") if name}


# --------------------------------------------------------------------- walk

class _Collector:
    def __init__(self, root, skip_dirs, max_files, deadline):
        self.root = root
        self.norm_root = _norm(root)
        self.skip_dirs = set(skip_dirs or ())
        self.max_files = max_files
        self.deadline = deadline
        self.listing = Listing()
        self._ticks = 0

    def full(self):
        listing = self.listing
        if listing.stopped:
            return True
        if self.max_files and len(listing.files) >= self.max_files:
            listing.stopped = "file limit of {}".format(self.max_files)
            return True
        self._ticks += 1
        if self.deadline and self._ticks % 256 == 0 \
                and time.monotonic() > self.deadline:
            listing.stopped = "time budget"
            return True
        return False

    def add_file(self, rel, path, entry=None):
        """Record one regular file; a link counts only when its target is a
        file inside the tree."""
        try:
            linked = entry.is_symlink() if entry is not None \
                else os.path.islink(path)
            if linked:
                if not _inside(path, self.norm_root) \
                        or not os.path.isfile(path):
                    self.listing.links += 1
                    return
                info = os.stat(path)
            else:
                info = entry.stat() if entry is not None else os.stat(path)
            if not stat.S_ISREG(info.st_mode):
                return
        except OSError:
            return
        self.listing.files.append((rel, info.st_size, info.st_mtime_ns))

    def walk(self, start, chain=(), ignored=None):
        """Depth-first listing below the folder `start` (relative to the
        root). What is ignored comes from git's own answer for the start
        folder (`ignored`, names relative to it) when there is one, else
        from the .gitignore files met on the way down, on top of `chain`."""
        prefix = len(start) + 1 if start else 0
        stack = [(start, tuple(chain), ignored)]
        while stack:
            current, rules, by_git = stack.pop()
            folder = os.path.join(self.root, current.replace("/", os.sep)) \
                if current else self.root
            try:
                with os.scandir(folder) as it:
                    entries = sorted(it, key=lambda e: e.name)
            except OSError:
                self.listing.unreadable += 1
                continue
            names = {e.name for e in entries}
            if current != start and ".git" in names:
                # A repository inside the tree: the rules above it stop
                # here (git says nothing about its files either), and its
                # own .gitignore files apply from here down.
                by_git, rules = None, ()
                self.listing.nested.append(current + "/")
            if by_git is None and ".gitignore" in names:
                own = _load_rules(folder, current)
                if own is not None:
                    rules = rules + (own,)
            subdirs = []
            for entry in entries:
                rel = current + "/" + entry.name if current else entry.name
                try:
                    is_dir = entry.is_dir(follow_symlinks=False) \
                        or (entry.is_symlink() and entry.is_dir())
                except OSError:
                    continue
                if by_git is not None:
                    out = (rel[prefix:] + "/" if is_dir
                           else rel[prefix:]) in by_git
                else:
                    out = bool(rules) and _ignored(rules, rel, is_dir)
                if is_dir:
                    if entry.name in self.skip_dirs:
                        self.listing.skipped_dirs.add(entry.name)
                    elif _is_link(entry.path, entry):
                        self.listing.links += 1
                    elif out:
                        self.listing.ignored += 1
                    else:
                        subdirs.append(rel)
                    continue
                if out:
                    self.listing.ignored += 1
                    continue
                if self.full():
                    return
                self.add_file(rel, entry.path, entry)
            for rel in reversed(subdirs):
                stack.append((rel, rules, by_git))

    def chain_above(self, rel_dir):
        """.gitignore rules of the root and of every folder above rel_dir."""
        chain = []
        done = None
        for part in [""] + rel_dir.split("/")[:-1]:
            done = part if not done else done + "/" + part
            folder = os.path.join(self.root, done.replace("/", os.sep))
            if done and os.path.exists(os.path.join(folder, ".git")):
                chain = []      # a repository boundary: start over
            own = _load_rules(folder, done)
            if own is not None:
                chain.append(own)
        return chain


def collect(root, start=None, skip_dirs=(), max_files=None, deadline=None,
            use_git=True):
    """List the files at or below `start` (a file or folder inside `root`,
    both real paths). A file or folder named outright is listed even where a
    .gitignore or the default skips would leave it out: it was asked for."""
    root = os.path.realpath(root)
    start = os.path.realpath(start) if start else root
    collector = _Collector(root, skip_dirs, max_files, deadline)
    listing = collector.listing
    rel_start = os.path.relpath(start, root).replace(os.sep, "/")
    if rel_start == ".":
        rel_start = ""
    if os.path.isfile(start):
        collector.add_file(rel_start, start)
        return listing
    named_skip = any(p in collector.skip_dirs for p in rel_start.split("/"))
    if not named_skip:
        ignored = git_ignored(start) if use_git else None
        if ignored is not None:
            listing.source = "git"
            collector.walk(rel_start, (), ignored)
        else:
            chain = collector.chain_above(rel_start) if rel_start else []
            if not (rel_start and chain
                    and _ignored(chain, rel_start, True)):
                collector.walk(rel_start, chain)
    if not listing.files and not listing.stopped:
        # Nothing listed: the folder is empty, or it is an ignored or
        # default-skipped one that was named on purpose.
        fresh = _Collector(root, skip_dirs, max_files, deadline)
        fresh.walk(rel_start)
        if fresh.listing.files:
            listing = fresh.listing
    listing.files.sort(key=lambda item: walk_order(item[0]))
    return listing
