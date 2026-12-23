"""Git worktree isolation plus finish-line commit/merge helpers."""
import argparse
import os
import re
import subprocess

from .gitpath import git_path


JUNK_PATHSPECS = [
    ":/", ":!__pycache__", ":!**/__pycache__", ":!*.pyc", ":!*.pyo",
    ":!.DS_Store", ":!Thumbs.db",
]


# Commits and merges run the project's hooks, which may run its tests.
HOOK_TIMEOUT = 600


def _git(repo_root, *args, timeout=60):
    try:
        proc = subprocess.run([git_path(), "-C", repo_root] + list(args),
                              capture_output=True, text=True, timeout=timeout,
                              encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return 124, "", "git {} did not finish within {}s".format(
            args[0], timeout)
    return proc.returncode, (proc.stdout or ""), (proc.stderr or "")


def default_worktree_base(repo_root):
    parent = os.path.dirname(os.path.abspath(repo_root))
    return os.path.join(parent, os.path.basename(os.path.abspath(repo_root)) + "-worktrees")


def branch_name(name):
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", str(name)).strip("-.")
    return "agent/" + (safe or "task")


def ensure_worktree(repo_root, name, base_dir=None):
    base = base_dir or default_worktree_base(repo_root)
    os.makedirs(base, exist_ok=True)
    wt_path = os.path.join(base, name)
    code, out, err = _git(repo_root, "rev-parse", "--is-inside-work-tree")
    if code != 0:
        raise RuntimeError("not a git repository: {}".format(repo_root))
    if os.path.exists(wt_path):
        code, out, _ = _git(repo_root, "worktree", "list", "--porcelain")
        registered = any(line.startswith("worktree ") and
                         os.path.normcase(line.split(" ", 1)[1]) == os.path.normcase(wt_path)
                         for line in out.splitlines())
        if not registered:
            raise RuntimeError(
                "worktree path exists but is not a registered worktree: {}".format(wt_path))
        return wt_path, branch_name(name), False
    branch = branch_name(name)
    code, _, err = _git(repo_root, "worktree", "add", wt_path, "-b", branch)
    created = True
    if code != 0:
        code2, _, err2 = _git(repo_root, "worktree", "add", wt_path, branch)
        if code2 != 0:
            raise RuntimeError("git worktree add failed:\n{}\n{}".format(err, err2))
        created = False
    return wt_path, branch, created


def current_branch(repo_root):
    code, out, _ = _git(repo_root, "rev-parse", "--abbrev-ref", "HEAD")
    return out.strip() if code == 0 else "(unknown)"


def list_worktrees(repo_root):
    code, out, err = _git(repo_root, "worktree", "list")
    if code != 0:
        raise RuntimeError(err.strip() or "git worktree list failed")
    entries = []
    for line in out.splitlines():
        parts = line.split()
        if parts:
            entries.append(parts[0] + (" ({})".format(" ".join(parts[3:])) if len(parts) > 3 else ""))
    return entries


def remove_worktree(repo_root, name, base_dir=None, force=False):
    base = base_dir or default_worktree_base(repo_root)
    wt_path = os.path.join(base, name)
    args = ["worktree", "remove"] + (["--force"] if force else []) + [wt_path]
    code, _, err = _git(repo_root, *args)
    if code != 0:
        raise RuntimeError(err.strip() or "git worktree remove failed")


def _unfinished(repo_root):
    """The operation someone left half done in this checkout, or None."""
    for ref, what in (("MERGE_HEAD", "merge"), ("CHERRY_PICK_HEAD",
                      "cherry-pick"), ("REVERT_HEAD", "revert")):
        if _git(repo_root, "rev-parse", "-q", "--verify", ref)[0] == 0:
            return what
    for folder in ("rebase-merge", "rebase-apply"):
        code, out, _ = _git(repo_root, "rev-parse", "--git-path", folder)
        if code == 0 and os.path.isdir(os.path.join(repo_root, out.strip())):
            return "rebase"
    return None


def merge_worktree(repo_root, name, message=None, base_dir=None):
    target_branch = branch_name(name)
    here = current_branch(repo_root)
    if here == target_branch:
        raise RuntimeError("refusing to merge {} into itself".format(target_branch))
    pending = _unfinished(repo_root)
    if pending:
        raise RuntimeError(
            "not merged: {} has an unfinished {}; finish it, then merge {} "
            "yourself".format(repo_root, pending, target_branch))
    msg = message or "Merge {} (coding-harness)".format(target_branch)
    code, out, err = _git(repo_root, "merge", "--no-ff", target_branch,
                          "-m", msg, timeout=HOOK_TIMEOUT)
    if code != 0:
        # git also refuses before it starts (local changes in the way), and
        # then there is nothing of ours to undo.
        if _unfinished(repo_root) == "merge":
            _git(repo_root, "merge", "--abort")
        raise RuntimeError("not merged; {} is as it was and {} keeps the "
                           "work:\n{}{}".format(repo_root, target_branch,
                                                out, err))
    return out


def _last_line(*texts):
    lines = "\n".join(texts).strip().splitlines()
    return lines[-1] if lines else "unknown"


def finalize_success(worktree_root, summary="", do_commit=False,
                     main_repo=None, do_merge=False):
    """Commit and merge what a successful run left in its worktree.

    Returns (notes, ok); ok is False when something that was asked for did
    not happen. Nothing is merged after a commit that failed."""
    notes = []
    branch = branch_name(os.path.basename(worktree_root))
    if do_commit:
        code, _, err = _git(worktree_root, "add", "-A", *JUNK_PATHSPECS)
        if code != 0:
            code, _, err = _git(worktree_root, "add", "-A")
        if code != 0:
            return ["commit failed: git add: {}".format(_last_line(err))], False
        if _git(worktree_root, "diff", "--cached", "--quiet")[0] == 0:
            notes.append("nothing to commit")
        else:
            one_line = re.sub(r"\s+", " ", summary or "task complete").strip()[:120]
            msg = "agent: {}\n\nCommitted by coding-harness.".format(one_line)
            code, out, err = _git(worktree_root, "commit", "-qm", msg,
                                  timeout=HOOK_TIMEOUT)
            if code != 0:
                notes.append("commit failed: {} (the changes are still in {})"
                             .format(_last_line(out, err), worktree_root))
                if do_merge:
                    notes.append("not merged: the commit failed")
                return notes, False
            _, head, _ = _git(worktree_root, "rev-parse", "--short", "HEAD")
            notes.append("committed {} on {}".format(head.strip(), branch))
    if do_merge:
        if not main_repo:
            return notes + ["not merged: main repo unknown"], False
        code, out, _ = _git(worktree_root, "status", "--porcelain", "--",
                            *JUNK_PATHSPECS)
        if not do_commit and code == 0 and out.strip():
            return notes + ["not merged: {} has changes that are not "
                            "committed".format(worktree_root)], False
        target = "{} ({})".format(current_branch(main_repo), main_repo)
        before = _git(main_repo, "rev-parse", "HEAD")
        try:
            merge_worktree(main_repo, os.path.basename(worktree_root))
        except RuntimeError as exc:
            return notes + [str(exc)], False
        notes.append("{} has nothing new for {}".format(branch, target)
                     if _git(main_repo, "rev-parse", "HEAD") == before
                     else "merged into {}".format(target))
    return notes, True


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m harness.worktree",
                                     description="Manage coding-harness worktrees.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for cmd_name in ("add", "remove", "merge"):
        p = sub.add_parser(cmd_name)
        p.add_argument("repo")
        p.add_argument("name")
        p.add_argument("--base-dir", default=None)
        if cmd_name == "remove":
            p.add_argument("--force", action="store_true")
        if cmd_name == "merge":
            p.add_argument("-m", "--message", default=None)
    lst = sub.add_parser("list")
    lst.add_argument("repo")

    args = parser.parse_args(argv)
    if args.cmd == "add":
        path, branch, created = ensure_worktree(args.repo, args.name, args.base_dir)
        print("{} worktree {} -> branch {}".format(
            "created" if created else "reusing", path, branch))
    elif args.cmd == "remove":
        remove_worktree(args.repo, args.name, args.base_dir, force=args.force)
        print("removed worktree for '{}'".format(args.name))
    elif args.cmd == "merge":
        print(merge_worktree(args.repo, args.name, args.message, args.base_dir))
    elif args.cmd == "list":
        for entry in list_worktrees(args.repo):
            print(entry)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
