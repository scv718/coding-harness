"""Run registry: append-only lifecycle events, folding, and the runs CLI.

Each run appends immutable JSONL records to runs/index.jsonl:
    {"ts": "...", "run_id": "abc", "event": "started",  "type": "coding_agent",
     "agent": "coding", "status": "RUNNING", "model": "...", "project": "..."}
    {"ts": "...", "run_id": "abc", "event": "finished", "status": "DONE",
     "tokens": {...}, "duration": 82.1, "artifacts": [...]}

Current state per run = fold of its records (last value wins). Appends are
serialized with a lock file so parallel lanes can write concurrently.
"""
import argparse
import json
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RUNS_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "runs")

STATUS_MAP = {
    "completed": "DONE",
    "max_turns": "MAX_TURNS",
    "timeout": "TIMEOUT",
    "provider_error": "FAILED",
    "interrupted": "INTERRUPTED",
    "changes_required": "CHANGES_REQUIRED",
}

LOCK_STALE_SECONDS = 30.0


def default_index_path():
    return os.path.join(DEFAULT_RUNS_DIR, "index.jsonl")


def _acquire_lock(lock_path, timeout=10.0):
    deadline = time.time() + timeout
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            return
        except FileExistsError:
            try:
                age = time.time() - os.path.getmtime(lock_path)
                if age > LOCK_STALE_SECONDS:
                    os.unlink(lock_path)
                    continue
            except OSError:
                pass
        except PermissionError:
            # Windows reports this while another holder is still deleting
            # the lock file; it is busy, not broken.
            pass
        if time.time() >= deadline:
            raise TimeoutError("run-index lock busy: {}".format(lock_path))
        time.sleep(0.05)


def _release_lock(lock_path):
    for _ in range(40):
        try:
            os.unlink(lock_path)
            return
        except FileNotFoundError:
            return
        except OSError:
            time.sleep(0.025)


def save_json(path, data):
    """Write a file in one step, so a reader never sees half of it."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    for wait in (0.05, 0.1, 0.2, 0.4, None):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            # Windows refuses while someone else is reading the old file.
            if wait is None:
                raise
            time.sleep(wait)


def append_event(index_path, event, timeout=10.0):
    record = dict(event)
    record.setdefault("ts", time.strftime("%Y-%m-%dT%H:%M:%S"))
    line = json.dumps(record, ensure_ascii=False) + "\n"
    directory = os.path.dirname(index_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    lock_path = index_path + ".lock"
    _acquire_lock(lock_path, timeout=timeout)
    try:
        with open(index_path, "a", encoding="utf-8") as fh:
            fh.write(line)
    finally:
        _release_lock(lock_path)
    return record


def emit_started(index_path, *, run_id, type_, agent, model, provider,
                 project, **extra):
    event = {"run_id": run_id, "event": "started", "type": type_,
             "agent": agent, "status": "RUNNING", "model": model,
             "provider": provider, "project": project}
    event.update(extra)
    return append_event(index_path, event)


def emit_finished(index_path, *, run_id, result_status, tokens=None,
                  duration=None, artifacts=None, error=None, **extra):
    event = {"run_id": run_id, "event": "finished",
             "status": STATUS_MAP.get(result_status,
                                      str(result_status).upper())}
    if tokens:
        event["tokens"] = tokens
    if duration is not None:
        event["duration"] = round(float(duration), 1)
    if artifacts:
        event["artifacts"] = list(artifacts)
    if error:
        event["error"] = str(error)[:300]
    event.update(extra)
    return append_event(index_path, event)


def fold(index_path):
    """Fold lifecycle records into one current-state view per run_id."""
    runs = {}
    if not os.path.exists(index_path):
        return runs
    with open(index_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            run_id = event.get("run_id")
            if not run_id:
                continue
            view = runs.setdefault(run_id, {"run_id": run_id, "events": 0})
            view["events"] += 1
            for key in ("type", "agent", "status", "model", "provider",
                        "project", "title"):
                if key in event:
                    view[key] = event[key]
            kind = event.get("event")
            if kind == "started":
                view.setdefault("started_at", event.get("ts"))
            elif kind == "finished":
                view["ended_at"] = event.get("ts")
                for key in ("tokens", "duration", "artifacts", "error"):
                    if key in event:
                        view[key] = event[key]
    return runs


def _fmt_tokens(tokens):
    if not isinstance(tokens, dict):
        return "-"
    total = tokens.get("total_tokens")
    return str(int(total)) if isinstance(total, (int, float)) else "-"


def cmd_list(args):
    runs = fold(args.index)
    rows = [r for r in runs.values()
            if (not args.status or r.get("status") == args.status.upper())
            and (not args.type or r.get("type") == args.type)
            and (not args.agent or r.get("agent") == args.agent)]
    rows.sort(key=lambda r: r.get("started_at") or "", reverse=True)
    if args.limit:
        rows = rows[:args.limit]
    print("{:<28} {:<12} {:<11} {:<12} {:>7} {:>9} {:>8}  {}".format(
        "RUN_ID", "TYPE", "AGENT", "STATUS", "EVENTS", "TOKENS", "DUR(s)",
        "PROJECT"))
    for r in rows:
        project = str(r.get("project") or "-")
        if len(project) > 34:
            project = ".." + project[-32:]
        print("{:<28} {:<12} {:<11} {:<12} {:>7} {:>9} {:>8}  {}".format(
            str(r["run_id"])[:28],
            str(r.get("type") or "-")[:12],
            str(r.get("agent") or "-")[:11],
            str(r.get("status") or "-")[:12],
            str(r.get("events", "-")),
            _fmt_tokens(r.get("tokens")),
            str(r.get("duration", "-")),
            project))
    print("")
    print("{} run(s)".format(len(rows)))
    return 0


def cmd_show(args):
    runs = fold(args.index)
    view = runs.get(args.run_id)
    if view is None:
        print("no such run: {}".format(args.run_id), file=sys.stderr)
        return 1
    for key in ("run_id", "type", "agent", "status", "model", "provider",
                "project", "started_at", "ended_at", "duration", "tokens",
                "artifacts", "error", "events"):
        if key in view:
            print("{}: {}".format(key, view[key]))
    final_path = os.path.join(os.path.dirname(args.index),
                              str(args.run_id), "final.json")
    if os.path.exists(final_path):
        try:
            with open(final_path, encoding="utf-8") as fh:
                final = json.load(fh)
            text = str(final.get("final_text") or "").strip()
            if text:
                print("\n--- final_text ---\n{}\n------------------".format(text[:2000]))
        except (OSError, ValueError):
            pass
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m harness.runs",
        description="Inspect the local run registry.")
    parser.add_argument("--index", default=default_index_path(),
                        help="path to index.jsonl")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_index_arg(p):
        p.add_argument("--index", default=argparse.SUPPRESS,
                       help=argparse.SUPPRESS)

    p_list = sub.add_parser("list", help="list runs (folded current state)")
    add_index_arg(p_list)
    p_list.add_argument("--status")
    p_list.add_argument("--type")
    p_list.add_argument("--agent")
    p_list.add_argument("--limit", type=int, default=50)
    p_show = sub.add_parser("show", help="show one run in detail")
    add_index_arg(p_show)
    p_show.add_argument("run_id")
    args = parser.parse_args(argv)
    if not hasattr(args, "index"):
        args.index = default_index_path()
    if args.cmd == "list":
        return cmd_list(args)
    return cmd_show(args)


if __name__ == "__main__":
    sys.exit(main())
