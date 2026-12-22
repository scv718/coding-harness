"""Working-directory confinement with optional multi-repo workspaces."""
import os
import re


class SandboxViolation(Exception):
    pass


def _norm(path):
    return os.path.normcase(os.path.realpath(str(path)))


class Sandbox:
    def __init__(self, root):
        if not root or not str(root).strip():
            raise SandboxViolation("workdir must not be empty")
        self.root = os.path.realpath(str(root))
        if not os.path.isdir(self.root):
            raise SandboxViolation(
                "workdir does not exist or is not a directory: {}".format(self.root))
        self._norm_root = _norm(self.root)
        self.repos = {}
        self.read_repos = set()   # attached repos this run has read from
        self.write_root = None

    def restrict_writes(self, relpath):
        """Allow file writes only below this folder of the working directory."""
        self.write_root = self.resolve(relpath)
        return self.write_root

    def register_repo(self, name, path, access="ro", guide=None):
        access = str(access).lower()
        if access not in ("rw", "ro"):
            raise SandboxViolation(
                "repo {!r} access must be 'rw' or 'ro', got {!r}".format(name, access))
        if not os.path.isdir(path):
            raise SandboxViolation(
                "workspace repo {!r} path not found: {}".format(name, path))
        self.repos[str(name)] = {
            "root": os.path.realpath(str(path)),
            "norm": _norm(path),
            "access": access,
            "guide": str(guide) if guide else None,
        }

    def repo_names(self):
        return sorted(self.repos)

    def note_read(self, abs_path):
        norm = _norm(abs_path)
        for name, entry in self.repos.items():
            if norm.startswith(entry["norm"] + os.sep):
                self.read_repos.add(name)

    def unread_guides(self):
        """(repo, guide file) for every attached guide the model has seen
        only as an outline: too long to sit in the prompt whole, and nothing
        of its repository read so far."""
        pending = []
        for name in sorted(self.repos):
            entry = self.repos[name]
            if not entry["guide"] or name in self.read_repos:
                continue
            try:
                text = _guide_text(entry["root"], entry["guide"])
            except OSError:
                continue
            if len(text) > GUIDE_INLINE_CHARS:
                pending.append((name, entry["guide"]))
        return pending

    def _base_for(self, repo):
        if not repo:
            return self.root, self._norm_root
        entry = self.repos.get(str(repo))
        if entry is None:
            raise SandboxViolation(
                "unknown repository {!r}; registered: {}".format(
                    repo, ", ".join(sorted(self.repos)) or "(none)"))
        return entry["root"], entry["norm"]

    def _locate(self, relpath, repo):
        """Models often address a workspace repo as a folder
        ("style/SKILL.md"). When nothing by that name exists where they
        pointed, read the first segment as the repository."""
        p = "" if relpath is None else str(relpath)
        if os.path.isabs(p):
            return p, repo
        head, _, rest = p.replace("\\", "/").partition("/")
        if head in self.repos and (not repo or str(repo) == head):
            base, _ = self._base_for(repo)
            if not os.path.exists(os.path.join(base, head)):
                return rest or ".", head
        return p, repo

    def resolve(self, relpath, must_exist=False, repo=None):
        relpath, repo = self._locate(relpath, repo)
        return self._resolve(relpath, must_exist, repo)

    def _resolve(self, relpath, must_exist=False, repo=None):
        base, norm_base = self._base_for(repo)
        p = "" if relpath is None else str(relpath)
        joined = os.path.join(base, p) if not os.path.isabs(p) else p
        abs_p = os.path.realpath(joined)
        norm = _norm(abs_p)
        if norm != norm_base and not norm.startswith(norm_base + os.sep):
            raise SandboxViolation(
                "path escapes {} directory: {!r}".format(
                    "repo {!r}".format(repo) if repo else "working",
                    relpath))
        if must_exist and not os.path.exists(abs_p):
            raise SandboxViolation("file not found: {!r}".format(relpath))
        return abs_p

    def writable_path(self, relpath, repo=None):
        relpath, repo = self._locate(relpath, repo)
        base, norm_base = self._base_for(repo)
        if repo and self.repos[str(repo)]["access"] != "rw":
            raise SandboxViolation(
                "repository {!r} is read-only in this workspace".format(repo))
        abs_p = self._resolve(relpath, repo=repo)
        if self.write_root is not None:
            norm_out = _norm(self.write_root)
            if repo or not _norm(abs_p).startswith(norm_out + os.sep):
                raise SandboxViolation(
                    "this agent may only write inside {!r}: {!r}".format(
                        os.path.relpath(self.write_root, self.root).replace(
                            os.sep, "/") + "/", relpath))
        parts = [part.lower() for part in
                 os.path.relpath(abs_p, base).split(os.sep)]
        if ".git" in parts:
            raise SandboxViolation(
                "access into .git is not allowed: {!r}".format(relpath))
        return abs_p

    def prompt_section(self):
        """What the model has to be told about this workspace: where it may
        write, which other repositories exist, and their guides."""
        parts = []
        if self.write_root is not None:
            parts.append(
                "Write access: you can create and change files only inside "
                "`{}/`. Everything else is read-only.".format(
                    os.path.relpath(self.write_root, self.root).replace(
                        os.sep, "/")))
        if self.repos:
            first = sorted(self.repos)[0]
            parts.append(
                "Other repositories - read them with the same file tools by "
                'adding repo="<name>", for example read_file(path="{}", '
                'repo="{}"):'.format(
                    self.repos[first]["guide"] or "README.md", first))
            for name in sorted(self.repos):
                entry = self.repos[name]
                parts.append("- {} ({})".format(
                    name, "read-write" if entry["access"] == "rw"
                    else "read-only"))
                if entry["guide"]:
                    parts.append(guide_digest(entry["root"], entry["guide"], name))
        if not parts:
            return ""
        return "\n\nWORKSPACE:\n" + "\n".join(parts)

    def __str__(self):
        return self.root


GUIDE_INLINE_CHARS = 3000
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)#\s]+)(#[^)]*)?\)")


def _guide_text(repo_root, guide):
    with open(os.path.join(repo_root, guide), "r", encoding="utf-8-sig",
              errors="replace") as fh:
        return fh.read(400000)


def guide_digest(repo_root, guide, repo_name, cap=GUIDE_INLINE_CHARS):
    """A guide file as it goes into the system prompt: whole when short,
    otherwise its description, heading outline (with line numbers) and the
    files it points to, so the model reads the parts it needs itself."""
    path = os.path.join(repo_root, guide)
    try:
        text = _guide_text(repo_root, guide)
    except OSError as exc:
        return "  guide {}: unreadable ({})".format(guide, exc)
    if len(text) <= cap:
        return "  --- guide {} ---\n{}".format(guide, text.strip())
    lines = text.splitlines()
    out = ['  guide {} ({} lines; outline below - read the sections you need '
           'with read_file(path="{}", repo="{}", offset=<line>, limit=<n>)):'
           .format(guide, len(lines), guide, repo_name)]
    body_start = 0
    if lines and lines[0].strip() == "---":
        for index in range(1, len(lines)):
            if lines[index].strip() == "---":
                body_start = index + 1
                break
        description = _front_matter_value(lines[1:body_start], "description")
        if description:
            out.append("  about: " + description[:600])
    fenced = False
    files = {}
    base = os.path.dirname(path)
    for number, line in enumerate(lines[body_start:], body_start + 1):
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        if fenced:
            continue
        match = _HEADING_RE.match(line)
        if match:
            out.append("  L{} {} {}".format(
                number, match.group(1), match.group(2)[:100]))
        for label, target, anchor in _LINK_RE.findall(line):
            if "://" in target or not os.path.isfile(os.path.join(base, target)):
                continue
            # A link to the whole file usually sits in the guide's own list
            # of references, next to a note on when to read it.
            if target not in files or (not anchor and files[target][1]):
                note = label if anchor else _LINK_RE.sub(
                    r"\1", line).strip(" -*")
                files[target] = (note[:140], bool(anchor))
    for target, (note, _) in files.items():
        out.append("  file {} - {}".format(
            os.path.relpath(os.path.join(base, target), repo_root)
            .replace(os.sep, "/"), note))
    return "\n".join(out)[:cap]


def _front_matter_value(lines, key):
    for index, line in enumerate(lines):
        if not line.startswith(key + ":"):
            continue
        value = line[len(key) + 1:].strip()
        if value not in ("", ">", ">-", "|", "|-"):
            return value.strip("'\"")
        folded = []
        for more in lines[index + 1:]:
            if more.strip() and not more.startswith((" ", "\t")):
                break
            if more.strip():
                folded.append(more.strip())
        return " ".join(folded)
    return ""
