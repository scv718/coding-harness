"""Thin local web UI backend for coding-harness (stdlib only).

Security model:
- binds 127.0.0.1 only, random session token required on every /api call,
  Host header must be loopback (DNS-rebinding defense), no CORS headers;
  the page itself needs no token and does not contain it - it takes the
  token from the address the operator opened
- every spawn request is validated: workdir under allowed roots, model ids
  whitelisted-or-regex, policy/mode/on_complete enums, worktree name pattern,
  task files resolve inside roots; UI values never reach argv unvalidated
- no arbitrary shell endpoint: the only process the server starts is
  agent.py itself; its one direct exec is a fixed read-only `git diff`
The UI contains no agent/model/tool logic.
"""
import argparse
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
from html import escape as html_escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from harness.agents import get_spec          # noqa: E402
from harness.gitpath import git_path          # noqa: E402
from harness.runs import (append_event, emit_finished,  # noqa: E402
                          emit_started, fold)

AGENT_PY = os.path.join(SCRIPT_DIR, "agent.py")

MODES = {"single", "pipeline", "chat"}
POLICIES = {"deny", "interactive", "yolo"}
ON_COMPLETE = {"none", "commit"}
VARIANTS = {None, "low", "high", "max"}
# Names that become folders: no leading dot or dash, no trailing dot.
NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,79}(?<!\.)\Z")
WORKTREE_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}(?<!\.)\Z")
MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:\-]{0,119}\Z")
PHASE_CHECKPOINT_RE = re.compile(r"^checkpoint-([a-z]+)-(\d+)\.json$")


class ValidationError(ValueError):
    pass


class Conflict(Exception):
    """The request is fine, but not while another session is at it."""


class Config:
    def __init__(self, token, roots, runs_dir=None, allowed_models=None,
                 provider="openrouter", base_url=None, default_model=None,
                 num_ctx=None, workspace=None, allow_commands=()):
        self.token = token
        # Where the models live is the operator's choice at server start; a
        # browser request can never point an agent at a different endpoint.
        self.provider = provider
        self.base_url = base_url
        self.num_ctx = num_ctx
        self.workspace = workspace
        self.allow_commands = list(allow_commands or ())
        self.default_model = default_model
        self.roots = [os.path.normcase(os.path.realpath(r)) for r in roots]
        self.runs_dir = runs_dir or os.path.join(SCRIPT_DIR, "runs")
        self.index_path = os.path.join(self.runs_dir, "index.jsonl")
        self.allowed_models = ({m.strip() for m in allowed_models if m.strip()}
                               if allowed_models else None)


def _require(payload, key):
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValidationError("missing field: {}".format(key))
    return value.strip()


def _resolve_in_roots(path, cfg):
    real = os.path.realpath(os.path.expanduser(str(path)))
    norm = os.path.normcase(real)
    for root in cfg.roots:
        if norm == root or norm.startswith(root + os.sep):
            return real
    raise ValidationError(
        "path outside allowed roots: {!r} (allowed: {})".format(path, cfg.roots))


def _resolve_project(path, cfg):
    """Where a run worked: under an allowed root, or in a worktree of a
    repository that is (worktrees stand next to it, see worktree.py)."""
    base, name = os.path.split(os.path.realpath(str(path)))
    if name and base.endswith("-worktrees"):
        _resolve_in_roots(base[:-len("-worktrees")], cfg)
        return os.path.join(base, name)
    return _resolve_in_roots(path, cfg)


def host_allowed(host):
    """DNS-rebinding guard: Host header must be loopback."""
    host = (host or "").strip().lower()
    if host.startswith("["):
        host = host[1:].split("]")[0]
    elif host.count(":") == 1:
        host = host.rsplit(":", 1)[0]
    return host in ("127.0.0.1", "localhost", "::1")


def validate_message(text):
    if not isinstance(text, str) or not text.strip():
        raise ValidationError("message text required")
    text = text.strip()
    if len(text) > 8000:
        raise ValidationError("message too long (max 8000 chars)")
    return text


def git_diff_readonly(project, cfg):
    """Fixed read-only `git diff`; the only direct exec the server performs."""
    real = _resolve_project(project, cfg)
    if not os.path.isdir(real):
        raise ValidationError("project directory missing: {}".format(real))

    def run(args):
        try:
            proc = subprocess.run([git_path(), "-C", real, "--no-pager"] + args,
                                  capture_output=True, timeout=30)
            out = proc.stdout.decode("utf-8", errors="replace")
            err = proc.stderr.decode("utf-8", errors="replace")
            return (out or err), proc.returncode
        except (subprocess.TimeoutExpired, OSError) as exc:
            return "error: {}".format(exc), 124

    status, _ = run(["status", "--short"])
    stat, _ = run(["diff", "--stat"])
    diff, code = run(["diff"])
    source = "working tree"
    if not diff.strip():
        head_stat, code1 = run(["show", "--stat", "--format=", "HEAD"])
        head_patch, _ = run(["show", "--patch", "--format=", "HEAD"])
        if head_patch.strip():
            stat, diff = head_stat, head_patch
            source = "last commit (working tree clean)"
    prefix = "--- git status ---\n{}\n--- source: {} ---\n".format(
        (status or "(clean)").rstrip(), source)
    return {"project": real, "exit_code": code,
            "stat": (prefix + stat)[-20000:], "diff": (prefix + diff)[-150000:]}


def _model_id(value, field, cfg):
    if not isinstance(value, str) or not MODEL_RE.match(value.strip()):
        raise ValidationError("invalid {}: {!r}".format(field, value))
    value = value.strip()
    if cfg.allowed_models is not None and value not in cfg.allowed_models:
        raise ValidationError("{} {!r} is not whitelisted".format(field, value))
    return value


def validate_spawn(payload, cfg):
    """Turn a JSON body into a validated agent.py argv. Raises ValidationError."""
    if not isinstance(payload, dict):
        raise ValidationError("body must be a JSON object")
    workdir = _resolve_in_roots(_require(payload, "workdir"), cfg)
    mode = payload.get("mode", "single")
    if mode not in MODES:
        raise ValidationError("mode must be one of {}".format(sorted(MODES)))

    agent = payload.get("agent", "coding")
    if mode != "pipeline":
        try:
            get_spec(agent)
        except KeyError:
            raise ValidationError("unknown agent spec {!r}".format(agent))

    model = _model_id(_require(payload, "model"), "model", cfg)

    fallbacks = payload.get("fallback_models") or []
    if not isinstance(fallbacks, list) or len(fallbacks) > 4:
        raise ValidationError("fallback_models must be a list (max 4)")
    fallbacks = [_model_id(fb, "fallback model", cfg) for fb in fallbacks]

    policy = payload.get("policy", "deny")
    if policy not in POLICIES:
        raise ValidationError("policy must be one of {}".format(sorted(POLICIES)))

    on_complete = payload.get("on_complete", "none")
    if on_complete not in ON_COMPLETE:
        raise ValidationError("on_complete must be one of {}"
                              .format(sorted(ON_COMPLETE)))
    merge_after = bool(payload.get("merge_after_success", False))
    if merge_after:
        if mode == "chat":
            raise ValidationError("merge does not apply to chat")
        if on_complete != "commit":
            raise ValidationError("--merge-after-success requires "
                                  "on_complete=commit")

    variant = payload.get("variant") or None
    if variant not in VARIANTS:
        raise ValidationError("variant must be low/high/max")

    test_gate = bool(payload.get("test_gate", True))
    max_turns = int(payload.get("max_turns") or 40)
    if not 1 <= max_turns <= 200:
        raise ValidationError("max_turns out of range 1..200")
    timeout = int(payload.get("timeout") or 1800)
    if not 0 <= timeout <= 86400:
        raise ValidationError("timeout out of range 0..86400")
    review_rounds = int(payload.get("review_rounds") or 1)
    if not 0 <= review_rounds <= 5:
        raise ValidationError("review_rounds out of range 0..5")

    run_id = payload.get("run_id") or "web-{}-{}".format(
        time.strftime("%Y%m%d-%H%M%S"), secrets.token_hex(3))
    if not isinstance(run_id, str) or not NAME_RE.match(run_id):
        raise ValidationError("run_id allows [A-Za-z0-9._-] up to 80 chars")

    task_text = payload.get("task")
    task_file = payload.get("task_file")
    if task_text and task_file:
        raise ValidationError("provide either task or task_file, not both")

    title = payload.get("title")
    if isinstance(title, str) and title.strip():
        title = title.strip()[:120]
    elif isinstance(task_text, str) and task_text.strip():
        title = task_text.strip().splitlines()[0][:80]
    elif task_file:
        title = os.path.basename(str(task_file))[:80]
    else:
        title = "{} session".format(mode)

    argv = [
        sys.executable, AGENT_PY,
        "--workdir", workdir,
        "--runs-dir", cfg.runs_dir,
        "--run-id", run_id,
        "--model", model,
        "--mode", mode,
        "--provider", cfg.provider,
        "--policy", policy,
        "--max-turns", str(max_turns),
        "--timeout", str(timeout),
    ]
    if cfg.base_url:
        argv += ["--base-url", cfg.base_url]
    if cfg.num_ctx:
        argv += ["--num-ctx", str(cfg.num_ctx)]
    if cfg.workspace:
        argv += ["--workspace", cfg.workspace]
    argv += ["--allow-command=" + command for command in cfg.allow_commands]
    if fallbacks:
        argv += ["--fallback-models", ",".join(fallbacks)]
    if variant:
        argv += ["--variant", variant]
    if not test_gate:
        argv.append("--no-test-gate")

    if task_file:
        resolved = _resolve_in_roots(task_file, cfg)
        if not os.path.isfile(resolved):
            raise ValidationError("task_file not found: {}".format(task_file))
        argv += ["--task-file", resolved]
    elif isinstance(task_text, str) and task_text.strip():
        if len(task_text) > 20000:
            raise ValidationError("task text too long (max 20000 chars)")
        argv += ["--task", task_text]
    elif mode != "chat":
        raise ValidationError("task or task_file is required for this mode")

    if mode == "single":
        argv += ["--agent", agent]
    elif mode == "pipeline":
        for role in ("planner", "implementer", "reviewer"):
            role_model = payload.get(role + "_model")
            if role_model:
                argv += ["--{}-model".format(role),
                         _model_id(role_model, role + "_model", cfg)]
        argv += ["--review-rounds", str(review_rounds)]

    worktree = payload.get("worktree")
    if worktree:
        if mode == "chat":
            raise ValidationError("worktree does not apply to chat")
        if not WORKTREE_RE.match(worktree):
            raise ValidationError("invalid worktree name")
        argv += ["--worktree", worktree]
        if on_complete == "commit":
            argv += ["--on-complete", "commit"]
        if merge_after:
            argv.append("--merge-after-success")

    meta = {"run_id": run_id, "mode": mode, "agent": agent, "model": model,
            "workdir": workdir, "worktree": worktree, "title": title}
    return argv, meta


IS_WINDOWS = os.name == "nt"


def _attached_to_console():
    try:
        import ctypes
        slots = (ctypes.c_uint32 * 1)()
        return ctypes.windll.kernel32.GetConsoleProcessList(slots, 1) > 0
    except Exception:
        return False


def spawn_options():
    """Start each agent in its own process group so it can be stopped as one."""
    if not IS_WINDOWS:
        return {"start_new_session": True}
    flags = subprocess.CREATE_NEW_PROCESS_GROUP
    # Ctrl+Break only reaches processes on the sender's console, so an agent
    # must share ours to be stopped gracefully. Without a console of our own
    # the agent would open a visible one; hide it and accept a forced stop.
    if not _attached_to_console():
        flags |= subprocess.CREATE_NO_WINDOW
    return {"creationflags": flags}


def stop_process(proc, grace=8.0):
    """Ask first (lets agent.py checkpoint), then force-kill the tree."""
    if proc.poll() is not None:
        return True
    try:
        if IS_WINDOWS:
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(proc.pid, signal.SIGTERM)
    except Exception:
        pass
    deadline = time.time() + grace
    while time.time() < deadline and proc.poll() is None:
        time.sleep(0.15)
    if proc.poll() is None:
        try:
            if IS_WINDOWS:
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               capture_output=True)
            else:
                os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
    return proc.poll() is not None


class HarnessServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr, handler, cfg):
        super().__init__(addr, handler)
        self.cfg = cfg
        self.jobs = {}
        self.lock = threading.RLock()       # starting and settling sessions


def _last_console_line(run_dir):
    try:
        with open(os.path.join(run_dir, "console.log"), "rb") as fh:
            fh.seek(max(0, os.path.getsize(fh.name) - 4000))
            lines = fh.read().decode("utf-8", errors="replace").split("\n")
    except OSError:
        return ""
    return next((ln.strip() for ln in reversed(lines) if ln.strip()), "")


def settle_job(cfg, run_id, job, status="failed", error=None):
    """Write the end of a session whose process is gone without having
    written it: it never started, crashed, or was stopped by force."""
    if job.get("settled"):
        return
    view = fold(cfg.index_path).get(run_id, {})
    if "ended_at" not in view:
        run_dir = os.path.join(cfg.runs_dir, run_id)
        if error is None:
            error = "exit code {}: {}".format(
                job["proc"].returncode, _last_console_line(run_dir))
        meta = job["meta"]
        known = {"type_": {"single": "coding_agent"}.get(
                     meta.get("mode"), meta.get("mode") or "-"),
                 "agent": meta.get("agent") or "-",
                 "model": meta.get("model") or "-",
                 "provider": cfg.provider, "project": meta.get("workdir")}
        try:
            if "started_at" not in view:
                emit_started(cfg.index_path, run_id=run_id, **known)
            emit_finished(
                cfg.index_path, run_id=run_id, result_status=status,
                error=error, artifacts=[
                    name for name in ("checkpoint.json", "events.jsonl")
                    if os.path.isfile(os.path.join(run_dir, name))])
        except (OSError, TimeoutError):
            return              # the next look at the sessions tries again
    job["settled"] = True


def make_handler(cfg):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        # -------------------------------------------------------- plumbing
        def _send_json(self, obj, status=200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self):
            auth = self.headers.get("X-Harness-Token", "")
            qs = parse_qs(urlparse(self.path).query)
            supplied = auth or (qs.get("token") or [""])[0]
            return secrets.compare_digest(supplied.encode("utf-8"),
                                          cfg.token.encode("utf-8"))

        def _read_body(self, limit=1024 * 1024):
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            if length > limit:
                raise ValidationError("body too large")
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def _check_host(self):
            if not host_allowed(self.headers.get("Host", "")):
                self._send_json({"error": "invalid host header"}, 403)
                return False
            return True

        def _run_path_parts(self, path):
            parts = [p for p in path.split("/") if p]
            # parts[2] names a run directory; never let it walk elsewhere.
            if len(parts) >= 3 and not NAME_RE.match(parts[2]):
                raise ValidationError("bad run id")
            return parts

        def _read_session_json(self, rid, name):
            path = os.path.join(cfg.runs_dir, rid, name)
            if not os.path.exists(path):
                return None
            try:
                with open(path, encoding="utf-8") as fh:
                    return fh.read(3_000_000)
            except OSError:
                return None

        def _load_session_json(self, rid, name):
            raw = self._read_session_json(rid, name)
            if raw is None:
                return None
            try:
                return json.loads(raw)
            except ValueError:
                return None

        # ------------------------------------------------------------- GET
        def do_GET(self):
            if not self._check_host():
                return
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/ui"):
                return self._serve_ui()
            if not path.startswith("/api/"):
                return self._send_json({"error": "not found"}, 404)
            if not self._authorized():
                return self._send_json({"error": "unauthorized"}, 401)
            try:
                parts = self._run_path_parts(path)
                qs = parse_qs(parsed.query)
                since = int((qs.get("since") or ["0"])[0])

                if path in ("/api/state", "/api/sessions"):
                    return self._api_state()
                if len(parts) == 3 and parts[0] == "api" \
                        and parts[1] == "sessions":
                    return self._api_detail(parts[2])
                if len(parts) == 4 and parts[:2] == ["api", "sessions"]:
                    rid, action = parts[2], parts[3]
                    if action == "events":
                        return self._api_events(rid, since)
                    if action == "final":
                        return self._api_final(rid)
                    if action == "transcript":
                        return self._api_transcript(rid)
                    if action == "diff":
                        return self._api_diff(rid)
                    if action == "tests":
                        return self._api_tests(rid)
                if len(parts) == 4 and parts[:2] == ["api", "runs"]:
                    rid, action = parts[2], parts[3]
                    if action == "events":
                        return self._api_events(rid, since)
                    if action == "final":
                        return self._api_final(rid)
                return self._send_json({"error": "not found"}, 404)
            except ValidationError as exc:
                return self._send_json({"error": str(exc)}, 400)
            except Exception as exc:
                return self._send_json({"error": repr(exc)}, 500)

        # ------------------------------------------------------------ POST
        def do_POST(self):
            if not self._check_host():
                return
            parsed = urlparse(self.path)
            path = parsed.path
            if not path.startswith("/api/"):
                return self._send_json({"error": "not found"}, 404)
            if not self._authorized():
                return self._send_json({"error": "unauthorized"}, 401)
            try:
                body = self._read_body()
                parts = self._run_path_parts(path)
                if path in ("/api/agents", "/api/sessions"):
                    return self._api_spawn(body)
                if len(parts) == 4 and parts[:2] == ["api", "jobs"] \
                        and parts[3] == "stop":
                    return self._api_stop(parts[2])
                if len(parts) == 4 and parts[:2] == ["api", "runs"] \
                        and parts[3] == "retry":
                    return self._api_retry(parts[2])
                if len(parts) == 4 and parts[:2] == ["api", "runs"] \
                        and parts[3] == "resume":
                    return self._api_resume(parts[2])
                if len(parts) == 4 and parts[:2] == ["api", "sessions"]:
                    rid, action = parts[2], parts[3]
                    if action == "stop":
                        return self._api_stop(rid)
                    if action == "resume":
                        return self._api_resume(rid)
                    if action == "message":
                        return self._api_message(rid, body)
                return self._send_json({"error": "not found"}, 404)
            except ValidationError as exc:
                return self._send_json({"error": str(exc)}, 400)
            except Conflict as exc:
                return self._send_json({"error": str(exc)}, 409)
            except Exception as exc:
                return self._send_json({"error": repr(exc)}, 500)

        # --------------------------------------------------------- actions
        def _api_state(self):
            for rid, job in list(self.server.jobs.items()):
                if job["proc"].poll() is not None:
                    with self.server.lock:
                        settle_job(cfg, rid, job)
            runs = fold(cfg.index_path)
            rows = sorted(runs.values(),
                          key=lambda r: r.get("started_at") or "",
                          reverse=True)[:200]
            jobs = {}
            for rid, job in list(self.server.jobs.items()):
                alive = job["proc"].poll() is None
                jobs[rid] = {"alive": alive, "pid": job["proc"].pid,
                             "started": job["started"]}
                if alive:
                    for row in rows:
                        if row["run_id"] == rid:
                            row["status"] = "RUNNING"
            self._send_json({"runs": rows, "jobs": jobs})

        def _api_detail(self, rid):
            view = fold(cfg.index_path).get(rid)
            if view is None:
                return self._send_json({"error": "unknown session"}, 404)
            final = self._load_session_json(rid, "final.json") or {}
            detail = dict(view)
            detail["final_text"] = final.get("final_text")
            detail["verdict"] = final.get("verdict")
            job = self.server.jobs.get(rid)
            detail["alive"] = bool(job and job["proc"].poll() is None)
            self._send_json(detail)

        def _api_events(self, run_id, since):
            if not NAME_RE.match(run_id):
                raise ValidationError("bad run id")
            path = os.path.join(cfg.runs_dir, run_id, "events.jsonl")
            lines = []
            total = 0
            if os.path.exists(path):
                with open(path, encoding="utf-8") as fh:
                    all_lines = fh.readlines()
                total = len(all_lines)
                for line in all_lines[since:since + 300]:
                    line = line.strip()
                    if line:
                        try:
                            lines.append(json.loads(line))
                        except ValueError:
                            continue
            final = self._load_session_json(run_id, "final.json")
            console_size = 0
            console_path = os.path.join(cfg.runs_dir, run_id, "console.log")
            if os.path.exists(console_path):
                console_size = os.path.getsize(console_path)
            self._send_json({"run_id": run_id, "total": total,
                             "lines": lines, "final": final,
                             "has_console_log": bool(console_size)})

        def _api_final(self, run_id):
            final = self._load_session_json(run_id, "final.json")
            if final is None:
                return self._send_json({"error": "no final.json yet"}, 404)
            self._send_json(final)

        def _api_transcript(self, run_id):
            data = self._load_session_json(run_id, "transcript.json")
            if data is None:
                data = self._load_session_json(run_id, "checkpoint.json")
                if isinstance(data, dict):
                    data = {"messages": data.get("messages", [])}
            if data is None:
                data = self._pipeline_messages(run_id)
            if data is None:
                return self._send_json({"error": "no transcript yet"}, 404)
            if isinstance(data, list):
                return self._send_json({"messages": data})
            self._send_json(data)

        def _pipeline_messages(self, run_id):
            """A running pipeline has one checkpoint per phase and no
            transcript yet; stitch the phases together in order."""
            run_dir = os.path.join(cfg.runs_dir, run_id)
            found = []
            try:
                for name in os.listdir(run_dir):
                    match = PHASE_CHECKPOINT_RE.match(name)
                    if match:
                        found.append((int(match.group(2)), match.group(1), name))
            except OSError:
                return None
            messages = []
            for _, role, name in sorted(found):
                state = self._load_session_json(run_id, name)
                if isinstance(state, dict):
                    messages.append({"role": "phase", "content": role})
                    messages.extend(state.get("messages", []))
            return {"messages": messages} if messages else None

        def _api_diff(self, rid):
            view = fold(cfg.index_path).get(rid)
            project = (view or {}).get("project")
            if not project:
                return self._send_json({"error": "unknown project"}, 404)
            result = git_diff_readonly(project, cfg)
            tests = {}
            checkpoint = self._load_session_json(rid, "checkpoint.json")
            if isinstance(checkpoint, dict):
                tests["last_test_output"] = checkpoint.get("last_test_output")
                tests["changed_files"] = checkpoint.get("changed_files")
            result.update(tests)
            self._send_json(result)

        def _api_tests(self, rid):
            checkpoint = self._load_session_json(rid, "checkpoint.json")
            if checkpoint is None:
                return self._send_json({"error": "no checkpoint yet"}, 404)
            profile = self._load_session_json(rid, "final.json") or {}
            self._send_json({
                "last_test_output": checkpoint.get("last_test_output"),
                "changed_files": checkpoint.get("changed_files"),
                "status": checkpoint.get("status"),
                "profile_enforced": profile.get("test_gate_enforced", None),
            })

        def _alive(self, run_id):
            job = self.server.jobs.get(run_id)
            return bool(job and job["proc"].poll() is None)

        def _refuse_if_busy(self, origin, meta):
            """Two agents must not work on one conversation, or in one
            worktree, at the same time."""
            for rid, job in list(self.server.jobs.items()):
                if not self._alive(rid):
                    continue
                other = job["meta"]
                if origin and origin in (rid, other.get("origin")):
                    raise Conflict("session {} is still at work on this; "
                                   "stop it first".format(rid))
                if meta.get("worktree") and all(
                        meta.get(k) == other.get(k)
                        for k in ("workdir", "worktree")):
                    raise Conflict("worktree {!r} is in use by session "
                                   "{}".format(meta["worktree"], rid))

        def _api_spawn(self, payload):
            argv, meta = validate_spawn(payload, cfg)
            pid = self._spawn_argv(argv, meta)
            self._send_json({"ok": True, "run_id": meta["run_id"],
                             "pid": pid, "argv": argv})

        def _spawn_argv(self, argv, meta):
            with self.server.lock:
                self._refuse_if_busy(meta.get("origin"), meta)
                return self._start(argv, meta)

        def _start(self, argv, meta):
            run_id = meta["run_id"]
            run_dir = os.path.join(cfg.runs_dir, run_id)
            try:
                os.makedirs(run_dir)
            except FileExistsError:
                raise ValidationError("run_id {!r} is taken".format(run_id))
            log_path = os.path.join(run_dir, "console.log")
            log_fh = open(log_path, "ab")
            proc = subprocess.Popen(
                argv, cwd=SCRIPT_DIR, stdout=log_fh,
                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                **spawn_options())
            with open(os.path.join(run_dir, "launch.json"), "w",
                      encoding="utf-8") as fh:
                json.dump({"argv": argv, "run_id": run_id,
                           "title": meta.get("title"),
                           "created": time.strftime("%Y-%m-%dT%H:%M:%S")},
                          fh, ensure_ascii=False, indent=2)
            with open(os.path.join(run_dir, "session.json"), "w",
                      encoding="utf-8") as fh:
                json.dump(meta, fh, ensure_ascii=False, indent=2)
            if meta.get("title"):
                try:
                    append_event(cfg.index_path,
                                 {"run_id": run_id, "event": "meta",
                                  "title": meta["title"]})
                except (OSError, TimeoutError):
                    pass
            self.server.jobs[run_id] = {
                "proc": proc, "argv": argv, "log_fh": log_fh,
                "started": time.time(), "meta": meta,
            }
            return proc.pid

        def _api_stop(self, run_id):
            job = self.server.jobs.get(run_id)
            if job is None:
                return self._send_json({"error": "unknown job"}, 404)
            graceful = stop_process(job["proc"])
            try:
                job["log_fh"].close()
            except OSError:
                pass
            with self.server.lock:
                settle_job(cfg, run_id, job, "interrupted", "stopped via UI")
                self.server.jobs.pop(run_id, None)
            self._send_json({"ok": True, "graceful": graceful,
                             "exit_code": job["proc"].returncode})

        def _again(self, old_run_id, new_id, note):
            """argv and session data for running an earlier session's launch
            once more; None when it was not started from here."""
            launch = self._load_session_json(old_run_id, "launch.json")
            if not isinstance(launch, dict):
                return None, None
            argv = list(launch.get("argv", []))
            if "--resume" in argv:
                idx = argv.index("--resume")
                del argv[idx:idx + 2]
            if "--run-id" in argv:
                argv[argv.index("--run-id") + 1] = new_id
            else:
                argv += ["--run-id", new_id]
            meta = self._load_session_json(old_run_id, "session.json")
            meta = dict(meta if isinstance(meta, dict) else {})
            meta.update(run_id=new_id, origin=meta.get("origin") or old_run_id,
                        title=(launch.get("title") or "") + note)
            return argv, meta

        def _api_retry(self, old_run_id):
            new_id = _fresh_run_id(old_run_id)
            argv, meta = self._again(old_run_id, new_id, " (retry)")
            if argv is None:
                return self._send_json(
                    {"error": "launch.json missing (not spawned by UI)"}, 404)
            pid = self._spawn_argv(argv, meta)
            self._send_json({"ok": True, "run_id": new_id, "pid": pid,
                             "retried_from": old_run_id})

        def _api_resume(self, old_run_id):
            new_id = _fresh_run_id(old_run_id) + "-resume"
            argv, meta = self._again(old_run_id, new_id, " (resumed)")
            if argv is None:
                return self._send_json(
                    {"error": "launch.json missing (not spawned by UI)"}, 404)
            if meta.get("mode") == "chat":
                raise Conflict("a chat session cannot be resumed from here; "
                               "use agent.py --mode chat --resume")
            checkpoint = os.path.join(cfg.runs_dir, old_run_id,
                                      "checkpoint.json")
            if not os.path.isfile(checkpoint):
                return self._send_json({"error": "checkpoint.json missing"},
                                       404)
            argv += ["--resume", checkpoint]
            pid = self._spawn_argv(argv, meta)
            self._send_json({"ok": True, "run_id": new_id, "pid": pid,
                             "resumed_from": old_run_id})

        def _api_message(self, rid, body):
            if not NAME_RE.match(rid):
                raise ValidationError("bad session id")
            if not self._alive(rid):
                return self._send_json(
                    {"error": "session is not running; use resume, then "
                              "send the message again"}, 409)
            if self.server.jobs[rid]["meta"].get("mode") == "chat":
                raise Conflict("a chat session answers its opening message "
                               "only")
            text = validate_message((body or {}).get("text"))
            inbox = os.path.join(cfg.runs_dir, rid, "inbox.jsonl")
            append_event(inbox, {"text": text})
            self._send_json({"ok": True, "queued": True, "chars": len(text)})

        def _serve_ui(self):
            ui_path = os.path.join(SCRIPT_DIR, "ui.html")
            try:
                with open(ui_path, "r", encoding="utf-8") as fh:
                    html = fh.read().replace(
                        "__DEFAULT_MODEL__",
                        html_escape(cfg.default_model or "stealth/ox-alpha"))
            except OSError:
                return self._send_json({"error": "ui.html missing"}, 500)
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def _fresh_run_id(base):
        base = re.sub(r"[^A-Za-z0-9._-]+", "-", str(base))[:60].strip("-.")
        return "{}-{}".format(base or "web", secrets.token_hex(3))

    Handler._fresh_run_id = staticmethod(_fresh_run_id)
    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="server.py", description="Local web UI for coding-harness.")
    parser.add_argument("--host", default="127.0.0.1",
                        help="bind address (keep loopback!)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--allow-root", action="append", required=True,
                        help="directory agents may work in (repeatable)")
    parser.add_argument("--allowed-models", default="",
                        help="optional comma-separated model whitelist")
    parser.add_argument("--provider", default="openrouter",
                        choices=["openrouter", "custom", "ollama"],
                        help="model provider every session uses")
    parser.add_argument("--num-ctx", type=int, default=None,
                        help="context length in tokens of the models served "
                             "(passed to every session)")
    parser.add_argument("--workspace", default=None,
                        help="workspace TOML of extra repositories every "
                             "session can read (see agent.py --workspace)")
    parser.add_argument("--base-url", default=None,
                        help="[custom] OpenAI-compatible base URL "
                             "(or CUSTOM_BASE_URL)")
    parser.add_argument("--allow-command", action="append", default=[],
                        metavar="COMMAND",
                        help="command every session may run without asking "
                             "(repeatable; see agent.py --allow-command)")
    parser.add_argument("--default-model", default=None,
                        help="model id pre-filled in the New Session form")
    parser.add_argument("--token", default=None,
                        help="reuse a specific session token")
    parser.add_argument("--runs-dir", default=None,
                        help="where run records are kept (default: runs/ "
                             "next to this script)")
    args = parser.parse_args(argv)

    if not args.host.startswith("127.") and args.host != "localhost":
        print("[warn] binding non-loopback address {}; agents can run shell "
              "commands - keep this local".format(args.host), file=sys.stderr)

    token = args.token or secrets.token_urlsafe(24)
    cfg = Config(token=token, roots=args.allow_root,
                 allowed_models=[m for m in args.allowed_models.split(",")
                                 if m.strip()] or None,
                 provider=args.provider, base_url=args.base_url,
                 num_ctx=args.num_ctx,
                 workspace=(os.path.abspath(args.workspace)
                            if args.workspace else None),
                 default_model=args.default_model,
                 allow_commands=args.allow_command,
                 runs_dir=(os.path.abspath(args.runs_dir)
                           if args.runs_dir else None))

    server = HarnessServer((args.host, args.port), make_handler(cfg), cfg)
    print("[harness-ui] listening on http://{}:{}/?token={}".format(
        args.host, args.port, token), flush=True)
    print("[harness-ui] token: {}".format(token), flush=True)
    print("[harness-ui] allow-roots: {}".format(cfg.roots), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for run_id, job in list(server.jobs.items()):
            if job["proc"].poll() is None:
                stop_process(job["proc"], grace=3.0)
                settle_job(cfg, run_id, job, "interrupted", "server stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
