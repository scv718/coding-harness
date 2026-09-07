"""Working-directory confinement with optional multi-repo workspaces."""
import os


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

    def register_repo(self, name, path, access="ro"):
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
        }

    def repo_names(self):
        return sorted(self.repos)

    def _base_for(self, repo):
        if not repo:
            return self.root, self._norm_root
        entry = self.repos.get(str(repo))
        if entry is None:
            raise SandboxViolation(
                "unknown repository {!r}; registered: {}".format(
                    repo, ", ".join(sorted(self.repos)) or "(none)"))
        return entry["root"], entry["norm"]

    def resolve(self, relpath, must_exist=False, repo=None):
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
        base, norm_base = self._base_for(repo)
        if repo and self.repos[str(repo)]["access"] != "rw":
            raise SandboxViolation(
                "repository {!r} is read-only in this workspace".format(repo))
        abs_p = self.resolve(relpath, repo=repo)
        parts = [part.lower() for part in
                 os.path.relpath(abs_p, base).split(os.sep)]
        if ".git" in parts:
            raise SandboxViolation(
                "access into .git is not allowed: {!r}".format(relpath))
        return abs_p

    def __str__(self):
        return self.root
