"""Git worktree isolation plus finish-line commit/merge helpers."""
import argparse
import os
import re
import subprocess


JUNK_PATHSPECS = [
    ":/", ":!__pycache__", ":!**/__pycache__", ":!*.pyc", ":!*.pyo",
    ":!.DS_Store", ":!Thumbs.db",
]


def _git(repo_root, *args, timeout=60):
    proc = subprocess.run(["git", "-C", repo_root] + list(args),
                          capture_output=True, text=True, timeout=timeout,
                          encoding="utf-8", errors="replace")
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


def merge_worktree(repo_root, name, message=None, base_dir=None):
    target_branch = branch_name(name)
    here = current_branch(repo_root)
    if here == target_branch:
        raise RuntimeError("refusing to merge {} into itself".format(target_branch))
    msg = message or "Merge {} (coding-harness)".format(target_branch)
    code, out, err = _git(repo_root, "merge", "--no-ff", target_branch, "-m", msg)
    if code != 0:
        _git(repo_root, "merge", "--abort")
        raise RuntimeError("merge produced conflicts (aborted); resolve manually:\n{}{}".format(out, err))
    return out


def finalize_success(worktree_root, summary="", do_commit=False,
                     main_repo=None, do_merge=False):
    notes = []
    if do_commit:
        code, _, err = _git(worktree_root, "add", "-A", *JUNK_PATHSPECS)
        if code != 0:
            code, _, err = _git(worktree_root, "add", "-A")
        if code != 0:
            return notes + ["commit skipped: git add failed: {}".format(err.strip())]
        one_line = re.sub(r"\s+", " ", summary or "task complete").strip()[:120]
        msg = "agent: {}\n\nCommitted by coding-harness.".format(one_line)
        code, out, err = _git(worktree_root, "commit", "-qm", msg)
        if code != 0:
            notes.append("commit skipped: nothing to commit? ({})".format(
                (err or out).strip().splitlines()[-1] if (err or out).strip() else "unknown"))
        else:
            _, head, _ = _git(worktree_root, "rev-parse", "--short", "HEAD")
            notes.append("committed {} on {}".format(head.strip(), branch_name(os.path.basename(worktree_root))))
    if do_merge:
        if not main_repo:
            return notes + ["merge skipped: main repo unknown"]
        try:
            merge_worktree(main_repo, os.path.basename(worktree_root))
            notes.append("merged into {} ({})".format(current_branch(main_repo), main_repo))
        except RuntimeError as exc:
            notes.append(str(exc))
    return notes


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
