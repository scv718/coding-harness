#!/usr/bin/env python3
"""Offline self-test: drives the real agent loop and tools with a scripted
fake model against a throwaway git repo. No network, no API key needed."""
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from harness.loop import AgentLoop
from harness.pipeline import _parse_verdict, run_pipeline
from harness.policy import CommandPolicy
from harness.profile import Profile
from harness.providers import (ChatResult, OpenAICompatProvider,
                               ProviderError, ToolCall, build_provider,
                               split_thinking)
from harness.router import ModelRouter
from harness.sandbox import Sandbox, SandboxViolation
from harness.textcalls import recover_tool_calls
from harness.tools import (ToolContext, dispatch_tool, failed_checks,
                           get_tool_specs)
from harness.agents import (AgentSpec, ContextPolicy, InteractiveCompletionPolicy,
                            TaskCompletePolicy, get_spec, register_spec,
                            spec_names)
from harness.chat import run_chat
from harness.runs import append_event, emit_finished, emit_started, fold
from harness import runs as runs_cli
from harness import worktree
import agent as run_driver
import server as ui_server

APP_BUGGY = "def add(a, b):\n    return a - b  # BUG\n"
TEST_FILE = (
    "import unittest\n"
    "\n"
    "from app import add\n"
    "\n"
    "\n"
    "class AddTest(unittest.TestCase):\n"
    "    def test_add(self):\n"
    "        self.assertEqual(add(2, 3), 5)\n"
    "\n"
    "\n"
    "if __name__ == '__main__':\n"
    "    unittest.main()\n"
)


def assistant(content=None, tool_calls=()):
    raw = {"role": "assistant", "content": content}
    calls = []
    for i, tc in enumerate(tool_calls):
        calls.append({
            "id": getattr(tc, "id", "call_{}".format(i)),
            "type": "function",
            "function": {"name": tc.name,
                         "arguments": json.dumps(tc.arguments)},
        })
    if calls:
        raw["tool_calls"] = calls
    return ChatResult(
        content=content,
        tool_calls=list(tool_calls),
        finish_reason="tool_calls" if calls else "stop",
        usage={"prompt_tokens": 10, "completion_tokens": 5},
        raw_assistant_message=raw,
    )


def call(name, arguments, call_id):
    return ToolCall(call_id, name, arguments)


class FakeProvider:
    name = "scripted-fake"

    def __init__(self, steps):
        self.steps = list(steps)
        self.chat_calls = []
        self.tools_offered = []

    def chat(self, *, model, messages, tools=None, temperature=None,
             max_tokens=None, extra_body=None):
        self.chat_calls.append([dict(m) for m in messages])
        self.tools_offered.append([t["name"] for t in tools or []])
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


_repo_counter = [0]


def make_sample_repo(base):
    _repo_counter[0] += 1
    repo = os.path.join(base, "sample-repo-{}".format(_repo_counter[0]))
    os.makedirs(repo)
    def git(*args):
        subprocess.run(["git", "-C", repo] + list(args), check=True,
                       capture_output=True)
    git("init", "-q")
    git("config", "user.email", "selftest@example.com")
    git("config", "user.name", "selftest")
    with open(os.path.join(repo, "app.py"), "w", encoding="utf-8") as fh:
        fh.write(APP_BUGGY)
    with open(os.path.join(repo, "test_app.py"), "w", encoding="utf-8") as fh:
        fh.write(TEST_FILE)
    git("add", "-A")
    git("commit", "-qm", "initial")
    return repo


PASS = 0
FAIL = 0


def report(name, ok, detail=""):
    global PASS, FAIL
    status = "PASS" if ok else "FAIL"
    print("[{}] {}{}".format(status, name, (" - " + detail) if detail else ""))
    if ok:
        PASS += 1
    else:
        FAIL += 1


def scenario_full_cycle(base):
    name = "full cycle: read -> edit -> run tests -> task_complete"
    try:
        repo = make_sample_repo(base)
        sandbox = Sandbox(repo)
        ctx = ToolContext(sandbox)
        provider = FakeProvider([
            assistant(tool_calls=[call("read_file",
                                       {"path": "app.py"}, "c1")]),
            assistant(tool_calls=[call("edit_file",
                                       {"path": "app.py",
                                        "old_string": "return a - b  # BUG",
                                        "new_string": "return a + b"}, "c2")]),
            assistant(tool_calls=[call("run_command",
                                       {"command": '"{}" -m unittest test_app -v'.format(sys.executable)},
                                       "c3")]),
            assistant(tool_calls=[call("task_complete",
                                       {"summary": "Fixed add(); unittest passes."}, "c4")]),
        ])
        loop = AgentLoop(provider, "fake/model", ctx, max_turns=15,
                         total_timeout=120, quiet=True)
        result = loop.run("Fix the bug in app.py so that python test_app.py passes.")
        report(name, result.success,
               "status={} turns={} events={}".format(
                   result.status, result.turns_used, result.tool_events))

        with open(os.path.join(repo, "app.py"), encoding="utf-8") as fh:
            fixed = fh.read()
        report("  file actually edited on disk", "return a + b" in fixed)

        diff = subprocess.run(["git", "-C", repo, "--no-pager", "diff"],
                              capture_output=True, text=True).stdout
        report("  git diff shows the change",
               "+    return a + b" in diff and "-    return a - b  # BUG" in diff)

        flat = [m for turn in provider.chat_calls for m in turn]
        tool_msgs = [m for m in flat if m.get("role") == "tool"]
        fed_back = any("Ran 1 test" in m.get("content", "") and "OK" in m.get("content", "")
                       for m in tool_msgs)
        error_fed_back = False
        report("  test output fed back to model", fed_back)
        report("  every tool_call_id got a tool message",
               len(tool_msgs) >= 4 and all(m.get("tool_call_id") for m in tool_msgs))
        report("  usage accumulated", result.usage.get("prompt_tokens") == 40)
        _ = error_fed_back
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_sandbox_escape(base):
    name = "sandbox: path escape rejected and reported to model"
    try:
        outside = os.path.join(base, "outside.txt")
        with open(outside, "w", encoding="utf-8") as fh:
            fh.write("secret\n")
        repo = make_sample_repo(base)
        sandbox = Sandbox(repo)
        ctx = ToolContext(sandbox)
        escaped = False
        try:
            sandbox.resolve("../outside.txt")
        except SandboxViolation:
            escaped = True
        report(name, escaped)

        provider = FakeProvider([
            assistant(tool_calls=[call("read_file",
                                       {"path": "../outside.txt"}, "e1")]),
            assistant(tool_calls=[call("task_complete",
                                       {"summary": "done"}, "e2")]),
        ])
        loop = AgentLoop(provider, "fake/model", ToolContext(sandbox),
                         max_turns=5, quiet=True)
        result = loop.run("try to read outside the sandbox")
        flat = [m for turn in provider.chat_calls for m in turn]
        tool_msgs = [m for m in flat if m.get("role") == "tool"]
        report("  escape attempt returned ERROR to model (loop survived)",
               result.success and tool_msgs and
               tool_msgs[0]["content"].startswith("ERROR"))
        try:
            sandbox.writable_path(".git/config")
            blocked = False
        except SandboxViolation:
            blocked = True
        report("  .git write blocked", blocked)
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_error_recovery_and_caps(base):
    name = "recovery: bad edit / unknown tool / truncation / max_turns"
    try:
        repo = make_sample_repo(base)
        sandbox = Sandbox(repo)
        ctx = ToolContext(sandbox, max_output_chars=500)
        long_text = "x" * 10000
        provider = FakeProvider([
            assistant(tool_calls=[
                call("write_file", {"path": "big.txt", "content": long_text}, "r1"),
                call("edit_file", {"path": "app.py",
                                   "old_string": "NOT PRESENT",
                                   "new_string": "??"}, "r2"),
                call("definitely_not_a_tool", {}, "r3"),
                call("read_file", {"path": "big.txt"}, "r4"),
            ]),
            assistant(tool_calls=[call("read_file",
                                       {"path": "does-not-exist.txt"}, "r5")]),
            assistant(tool_calls=[call("task_complete",
                                       {"summary": "error paths exercised"}, "r6")]),
        ])
        loop = AgentLoop(provider, "fake/model", ctx, max_turns=3,
                         total_timeout=60, quiet=True)
        result = loop.run("exercise error paths")
        report(name, result.success, "status={}".format(result.status))
        flat = [m for turn in provider.chat_calls for m in turn]
        contents = [m.get("content", "") for m in flat if m.get("role") == "tool"]
        report("  no tool result goes over the limit",
               max(len(c) for c in contents) <= ctx.max_output_chars)
        bad_edit = [c for c in contents if "old_string not found" in c]
        unknown = [c for c in contents if "unknown tool" in c]
        missing = [c for c in contents if "file not found" in c]
        report("  failed edit reported back", bool(bad_edit))
        report("  unknown tool reported back", bool(unknown))
        report("  missing file reported back", bool(missing))

        p2 = FakeProvider([
            assistant(tool_calls=[call("read_file", {"path": "app.py"}, "m1")]),
            assistant(tool_calls=[call("read_file", {"path": "test_app.py"}, "m2")]),
        ])
        r2 = AgentLoop(p2, "fake/model", ctx, max_turns=2,
                       total_timeout=60, quiet=True).run("never finishes")
        report("max_turns stop enforced", r2.status == "max_turns"
               and r2.turns_used == 2)
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_model_fallback(base):
    name = "model router: primary fails -> fallback succeeds"
    try:
        repo = make_sample_repo(base)
        ctx = ToolContext(Sandbox(repo))

        class FlakyProvider:
            name = "flaky"

            def __init__(self):
                self.models_seen = []

            def chat(self, *, model, messages, tools=None, temperature=None,
                     max_tokens=None, extra_body=None):
                self.models_seen.append(model)
                if model == "bad/model":
                    from harness.providers import ProviderError
                    raise ProviderError("HTTP 503: upstream down")
                if len(self.models_seen) < 3:
                    return assistant(tool_calls=[call(
                        "read_file", {"path": "app.py"}, "f1")])
                return assistant(tool_calls=[call(
                    "task_complete", {"summary": "fallback worked"}, "f2")])

        fake = FlakyProvider()
        router = ModelRouter(fake, ["bad/model", "good/model"], log=lambda m: None)
        result = AgentLoop(router, "bad/model", ctx, max_turns=5,
                           total_timeout=60, quiet=True).run("say hi")
        report(name, result.success and fake.models_seen ==
               ["bad/model", "good/model", "good/model"],
               "seen={}".format(fake.models_seen))
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_compaction(base):
    name = "context compaction: old turns summarized, loop continues"
    try:
        repo = make_sample_repo(base)
        ctx = ToolContext(Sandbox(repo))

        class SummarizingProvider(FakeProvider):
            def chat(self, *, model, messages, tools=None, temperature=None,
                     max_tokens=None, extra_body=None):
                first = messages[0].get("content") or ""
                if first.startswith("You compress"):
                    return assistant("GOAL: fix add\nFILES: app.py\nTEST STATUS: pending\nNEXT STEPS: finish")
                return super().chat(model=model, messages=messages, tools=tools,
                                    temperature=temperature,
                                    max_tokens=max_tokens, extra_body=extra_body)

        provider = SummarizingProvider([
            assistant(content="A" * 2500,
                      tool_calls=[call("read_file", {"path": "app.py"}, "k1")]),
            assistant(content="B" * 2500,
                      tool_calls=[call("read_file", {"path": "test_app.py"}, "k2")]),
            assistant(content="C" * 2500,
                      tool_calls=[call("read_file", {"path": "app.py"}, "k3")]),
            assistant(tool_calls=[call("task_complete", {"summary": "done"}, "k4")]),
        ])
        loop = AgentLoop(provider, "fake/model", ctx, max_turns=8,
                         total_timeout=120, quiet=True,
                         compact_chars=600, keep_messages=4)
        result = loop.run("long running task")
        saw_summary = any(
            "[COMPACTED CONTEXT]" in str(m.get("content") or "")
            for turn in provider.chat_calls for m in turn)
        report(name, result.success and saw_summary and result.compactions == 1,
               "status={} compactions={} summary_sent={}".format(
                   result.status, result.compactions, saw_summary))
        flat = [m for turn in provider.chat_calls for m in turn]
        orphan = False
        for i, m in enumerate(flat):
            if m.get("role") == "tool":
                if i == 0 or flat[i - 1].get("role") != "assistant":
                    orphan = True
        report("  no orphaned tool messages after compaction", not orphan)

        shown = []

        class Summarizer(FakeProvider):
            def chat(self, *, messages, **_):
                shown.append(messages[1]["content"])
                return assistant("GOAL: go on")

        task = "x" * 1500 + " never touch billing"
        earlier = "[COMPACTED CONTEXT]\n" + "y" * 1500 + " use sqlite"
        messages = [{"role": "system", "content": "s"},
                    {"role": "user", "content": task},
                    {"role": "user", "content": earlier}]
        messages += [{"role": "assistant", "content": "z" * 900}] * 20
        loop = AgentLoop(Summarizer([]), "m", ctx, quiet=True,
                         compact_chars=9000, keep_messages=4)
        done = loop.maybe_compact(messages)
        report("  the task stays word for word, an earlier summary goes in "
               "whole", done and messages[1]["content"] == task
               and "use sqlite" in shown[0]
               and loop.usage.get("prompt_tokens") == 10)
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_checkpoint_resume(base):
    name = "checkpoint/resume: interrupted run continues with full context"
    try:
        repo = make_sample_repo(base)
        ctx = ToolContext(Sandbox(repo))
        cp = os.path.join(base, "checkpoint.json")

        provider_a = FakeProvider([
            assistant(tool_calls=[call("read_file",
                                       {"path": "app.py"}, "cp1")]),
        ])
        result_a = AgentLoop(provider_a, "fake/model", ctx, max_turns=1,
                             total_timeout=60, quiet=True,
                             checkpoint_path=cp).run("fix the bug")
        report(name + " [interrupted]", result_a.status == "max_turns"
               and os.path.exists(cp))
        with open(cp, encoding="utf-8") as fh:
            state = json.load(fh)
        ok_state = (state["turns_used"] == 1
                    and state["meta"]["model"] == "fake/model"
                    and isinstance(state["changed_files"], list))
        report("  checkpoint state sane", ok_state)
        state["written_paths"] = ["notes.md"]   # written before the break

        provider_b = FakeProvider([
            assistant(tool_calls=[call("edit_file",
                                       {"path": "app.py",
                                        "old_string": "return a - b  # BUG",
                                        "new_string": "return a + b"}, "cp2")]),
            assistant(tool_calls=[call("run_command",
                                       {"command": '"{}" -m unittest test_app'.format(sys.executable)},
                                       "cp3")]),
            assistant(tool_calls=[call("task_complete", {"summary": "resumed+fixed"}, "cp4")]),
        ])
        result_b = AgentLoop(provider_b, "fake/model", ctx, max_turns=5,
                             total_timeout=120, quiet=True,
                             checkpoint_path=cp).run("fix the bug",
                                                     resume_state=state)
        early_context = any(
            m.get("role") == "tool" and "def add" in m.get("content", "")
            for turn in provider_b.chat_calls for m in turn)
        report(name + " [resumed]",
               result_b.success and result_b.turns_used == 4 and early_context,
               "status={} turns={}".format(result_b.status, result_b.turns_used))
        report("  the files written before the break are known again",
               ctx.written_paths == ["notes.md", "app.py"],
               "{}".format(ctx.written_paths))
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_policy(base):
    name = "command policy: deny/approval paths enforced"
    try:
        repo = make_sample_repo(base)
        sandbox = Sandbox(repo)
        ctx = ToolContext(sandbox)
        ctx.policy = CommandPolicy(mode="deny", workdir=sandbox.root)

        out1 = dispatch_tool(ctx, "run_command",
                             {"command": "Remove-Item C:\\Windows\\Temp\\x -Recurse -Force"})
        out2 = dispatch_tool(ctx, "run_command",
                             {"command": "git reset --hard"})
        out3 = dispatch_tool(ctx, "run_command",
                             {"command": "echo still-alive"})
        report(name,
               out1.startswith("ERROR: command denied")
               and out2.startswith("ERROR: command requires operator approval")
               and out3.startswith("exit_code: 0"),
               out1[:60] + " | " + out2[:60])

        ctx2 = ToolContext(Sandbox(make_sample_repo(base)))
        ctx2.policy = CommandPolicy(mode="yolo", workdir=ctx2.sandbox.root)
        out4 = dispatch_tool(ctx2, "run_command",
                             {"command": "git reset --hard"})
        report("  yolo mode approves and executes",
               out4.startswith("exit_code: 0"))

        ctx3 = ToolContext(Sandbox(make_sample_repo(base)))
        ctx3.policy = CommandPolicy(mode="interactive", workdir=ctx3.sandbox.root)
        from unittest import mock
        with mock.patch("builtins.input", side_effect=EOFError):
            out5 = dispatch_tool(ctx3, "run_command",
                                 {"command": "pip install requests"})
        report("  interactive mode without console denies", out5.startswith("ERROR"))

        out6 = dispatch_tool(ctx, "run_command",
                             {"command": "rm -rf ../elsewhere"})
        report("  delete aimed above the working directory denied",
               out6.startswith("ERROR: command denied"), out6[:70])

        def judged(command):
            decision = ctx.policy.check(command)
            return ("denied" if not decision.allowed else
                    "ask" if decision.needs_approval else "ok")

        outside = ("C:\\Users\\Public\\x" if os.name == "nt"
                   else "/etc/cron.d/x")
        home = "%USERPROFILE%\\x" if os.name == "nt" else "$HOME/x"
        wrong = [(command, judged(command)) for command, expected in (
            ("git -C . --no-pager reset --hard", "ask"),
            ("git -c a=b push --force", "ask"),
            ("git branch -D main", "ask"),
            ("git branch --show-current", "ok"),
            ("git rm --cached app.py", "ok"),
            ("echo x > " + home, "denied"),
            ("cp app.py " + outside, "denied"),
            ("mv app.py " + outside, "denied"),
            ("cd .. && cp a b", "denied"),
            ("cp {} app.py".format(outside), "ok"),
            ("mkdir sub && cd sub && cp ../app.py .", "ok"),
            ("find . -name '*.pyc' -delete", "ask"),
            ("mvn -q clean install", "ok"),
            ('pytest -k "rm or add"', "ok"),
            ('pytest -k "a" && rm app.py', "ask"),
            ('pytest "$(rm app.py)"', "ask"),
        ) if judged(command) != expected]
        report("  git options, variables and copies do not get around it",
               not wrong, str(wrong) if wrong else "")

        allowed = CommandPolicy("deny", sandbox.root, allow=["pip install"])
        report("  a command approved beforehand covers its arguments, not "
               "what follows it",
               allowed.approve("pip install -r requirements.txt")
               and not allowed.approve("pip install x && rm app.py")
               and not allowed.approve("pip uninstall x"))

        with mock.patch.dict(os.environ, {"CUSTOM_API_KEY": "k-123",
                                          "GITHUB_PAT": "k-123",
                                          "DB_URL": "pg://me:k-123@db/x",
                                          "PLAIN_SETTING": "s-456"}):
            seen = dispatch_tool(ctx, "run_command", {
                "command": '"{}" -c "import os; print(sorted(os.environ.'
                           'items()))"'.format(sys.executable)})
        report("  commands do not see API keys",
               "s-456" in seen and "k-123" not in seen)
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_worktree_finalize(base):
    name = "worktree isolation + commit/merge finalize"
    try:
        repo = make_sample_repo(base)
        wt_path, branch, created = worktree.ensure_worktree(repo, "wt-a")
        registered = os.path.isdir(wt_path) and branch == "agent/wt-a" and created
        wt_path2, _, created2 = worktree.ensure_worktree(repo, "wt-a")
        report(name, registered and wt_path2 == wt_path and not created2)

        app = os.path.join(wt_path, "app.py")
        with open(app, encoding="utf-8") as fh:
            text = fh.read()
        with open(app, "w", encoding="utf-8") as fh:
            fh.write(text.replace("return a - b  # BUG", "return a + b"))
        notes, landed = worktree.finalize_success(
            wt_path, "fixed add()", do_commit=True, main_repo=repo,
            do_merge=True)
        merged = subprocess.run(["git", "-C", repo, "log", "--oneline", "-2"],
                                capture_output=True, text=True).stdout
        with open(os.path.join(repo, "app.py"), encoding="utf-8") as fh:
            main_fixed = "return a + b" in fh.read()
        report("  commit + merge landed on main checkout",
               landed and len(notes) >= 2 and main_fixed
               and "Merge" in merged, "; ".join(notes))

        def git(where, *args):
            return subprocess.run(["git", "-C", where] + list(args),
                                  capture_output=True, text=True).stdout

        # The user is in the middle of a merge of their own in the main
        # checkout, and the project's commit hook turns the agent's work down.
        git(repo, "checkout", "-qb", "theirs", "HEAD~1")
        with open(os.path.join(repo, "app.py"), "a", encoding="utf-8") as fh:
            fh.write("# theirs\n")
        git(repo, "commit", "-qam", "theirs")
        git(repo, "checkout", "-q", "-")
        git(repo, "merge", "theirs")
        with open(os.path.join(repo, "app.py"), "w", encoding="utf-8") as fh:
            fh.write("resolved by hand\n")
        with open(os.path.join(wt_path, "new.py"), "w",
                  encoding="utf-8") as fh:
            fh.write("x = 1\n")
        git(wt_path, "add", "new.py")
        git(wt_path, "commit", "-qm", "more work")
        notes, landed = worktree.finalize_success(wt_path, main_repo=repo,
                                                  do_merge=True)
        with open(os.path.join(repo, "app.py"), encoding="utf-8") as fh:
            kept = fh.read() == "resolved by hand\n"
        report("  an unfinished merge in the main checkout is left alone",
               not landed and kept
               and bool(git(repo, "rev-parse", "-q", "--verify",
                            "MERGE_HEAD")), "; ".join(notes)[:60])

        git(repo, "merge", "--abort")
        hook = os.path.join(repo, ".git", "hooks", "pre-commit")
        os.makedirs(os.path.dirname(hook), exist_ok=True)
        with open(hook, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("#!/bin/sh\necho lint failed >&2\nexit 1\n")
        os.chmod(hook, 0o755)
        with open(os.path.join(wt_path, "new.py"), "w",
                  encoding="utf-8") as fh:
            fh.write("x = 2\n")
        head = git(repo, "rev-parse", "HEAD")
        args = run_driver.build_parser().parse_args(
            ["--workdir", repo, "--worktree", "wt-a", "--on-complete", "commit",
             "--merge-after-success"])
        outcome = run_driver.SimpleResult("completed", "done", 1, {}, 0.1)
        notes = run_driver.finish_worktree(args, outcome, wt_path, repo)
        report("  a commit that fails is not merged and fails the run",
               not outcome.success and git(repo, "rev-parse", "HEAD") == head
               and "lint failed" in notes[0], "; ".join(notes)[:60])
        worktree.remove_worktree(repo, "wt-a", force=True)
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_profile_gate(base):
    name = "project profile: test gate blocks premature completion"
    try:
        repo = make_sample_repo(base)
        ctx = ToolContext(Sandbox(repo))
        profile = Profile("mem-profile", {"test_commands":
                                          ['"{}" -m unittest test_app'.format(sys.executable)]})
        profile.workdir = ctx.sandbox.root
        ctx.profile = profile

        provider = FakeProvider([
            assistant(tool_calls=[call("task_complete",
                                       {"summary": "claiming done early"}, "g1")]),
            assistant(tool_calls=[call("edit_file",
                                       {"path": "app.py",
                                        "old_string": "return a - b  # BUG",
                                        "new_string": "return a + b"}, "g2")]),
            assistant(tool_calls=[call("task_complete",
                                       {"summary": "now really done"}, "g3")]),
        ])
        result = AgentLoop(provider, "fake/model", ctx, max_turns=6,
                           total_timeout=120, quiet=True).run("fix add()")
        flat = [m for turn in provider.chat_calls for m in turn]
        gate_blocks = [m for m in flat if m.get("role") == "tool"
                       and "TEST GATE FAILED" in m.get("content", "")]
        prompt_has_profile = any("PROJECT PROFILE" in str(m.get("content") or "")
                                 for m in provider.chat_calls[0][:1])
        report(name, result.success and bool(gate_blocks) and prompt_has_profile,
               "status={} blocked={} profile_in_prompt={}".format(
                   result.status, bool(gate_blocks), prompt_has_profile))

        secret = os.path.join(base, "outside-rules.md")
        with open(secret, "w", encoding="utf-8") as fh:
            fh.write("not for the model")
        with open(os.path.join(ctx.sandbox.root, "RULES.md"), "w",
                  encoding="utf-8") as fh:
            fh.write("use tabs")
        section = Profile("p", {"rules_files": [
            "RULES.md", "../outside-rules.md", secret]}).prompt_section(
                ctx.sandbox.root)
        report("  rule files outside the project are not read",
               "use tabs" in section and "not for the model" not in section)
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_workspace(base):
    name = "multi-repo workspace: ro/rw access enforced"
    try:
        primary = make_sample_repo(base)
        other = make_sample_repo(base)
        with open(os.path.join(other, "hidden.py"), "w", encoding="utf-8") as fh:
            fh.write("NEEDLE = 'core-sdk-value'\n")
        sandbox = Sandbox(primary)
        sandbox.register_repo("sdk", other, "ro")
        ctx = ToolContext(sandbox)

        found = dispatch_tool(ctx, "search_files",
                              {"pattern": "NEEDLE", "repo": "sdk"})
        read_ok = dispatch_tool(ctx, "read_file",
                                {"path": "app.py", "repo": "sdk"})
        denied = dispatch_tool(ctx, "edit_file",
                               {"path": "app.py", "old_string": "def add",
                                "new_string": "hacked", "repo": "sdk"})
        unknown = dispatch_tool(ctx, "list_files", {"repo": "nope"})
        report(name,
               "NEEDLE" in found and "def add" in read_ok
               and denied.startswith("ERROR") and "read-only" in denied
               and unknown.startswith("ERROR"),
               "{} | {}".format(denied[:60], unknown[:40]))
        as_folder = dispatch_tool(ctx, "read_file", {"path": "sdk/hidden.py"})
        write_as_folder = dispatch_tool(
            ctx, "write_file", {"path": "sdk/new.py", "content": "x"})
        report("  a repo addressed as a folder resolves, with its access rule",
               "NEEDLE" in as_folder and "read-only" in write_as_folder
               and not os.path.exists(os.path.join(primary, "sdk")),
               write_as_folder[:60])
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


class PipelineFakeProvider:
    name = "pipeline-fake"

    def __init__(self, implementer_steps):
        self.impl = list(implementer_steps)
        self.review_turns = 0
        self.chat_calls = []

    def chat(self, *, model, messages, tools=None, temperature=None,
             max_tokens=None, extra_body=None):
        self.chat_calls.append([dict(m) for m in messages])
        first = messages[0].get("content") or ""
        if first.startswith("You are a senior software planner"):
            return assistant(content="PLAN:\n1. edit app.py fix add()\n2. run unittest")
        if first.startswith("You are a strict but pragmatic code reviewer"):
            self.review_turns += 1
            if self.review_turns == 1:
                return assistant(tool_calls=[
                    call("git_diff", {}, "rv1"),
                    call("run_command",
                         {"command": '"{}" -m unittest test_app'.format(sys.executable)},
                         "rv2"),
                ])
            return assistant(content="Diff is minimal and tests pass.\nVERDICT: LGTM")
        step = self.impl.pop(0)
        return step


def scenario_pipeline(base):
    name = "pipeline: planner -> implementer -> reviewer LGTM"
    try:
        repo = make_sample_repo(base)
        ctx = ToolContext(Sandbox(repo))
        provider = PipelineFakeProvider([
            assistant(tool_calls=[call("edit_file",
                                       {"path": "app.py",
                                        "old_string": "return a - b  # BUG",
                                        "new_string": "return a + b"}, "p1")]),
            assistant(tool_calls=[call("run_command",
                                       {"command": '"{}" -m unittest test_app'.format(sys.executable)},
                                       "p2")]),
            assistant(tool_calls=[call("task_complete", {"summary": "impl done"}, "p3")]),
        ])
        role_models = {"planner": "m-plan", "implementer": "m-impl",
                       "reviewer": "m-rev"}
        events = []
        outcome = run_pipeline(provider, role_models, ctx, "fix the bug",
                               max_turns=10, total_timeout=180, quiet=True,
                               review_rounds=1, event_sink=events.append)
        roles = [p.role for p in outcome.phases]
        models = {p.role: p.model_label for p in outcome.phases}
        report(name, outcome.success and roles == ["planner", "implementer", "reviewer"]
               and outcome.verdict == "LGTM" and models["planner"] == "m-plan",
               "roles={} verdict={}".format(roles, outcome.verdict))

        reviewer_saw_diff = False
        impl_first = next(i for i, p in enumerate(outcome.phases)
                          if p.role == "reviewer")
        _ = impl_first
        for msg in provider.chat_calls[-1]:
            if msg.get("role") == "tool" and ("diff --git" in msg.get("content", "")
                                              or "+    return a + b" in msg.get("content", "")):
                reviewer_saw_diff = True
        report("  reviewer received diff/test evidence", reviewer_saw_diff)
        fixed = open(os.path.join(repo, "app.py"), encoding="utf-8").read()
        report("  implementer actually fixed the file", "return a + b" in fixed)
        report("  each phase reports to the run log and transcript",
               {e.get("phase") for e in events} ==
               {"planner", "implementer", "reviewer"}
               and [m["content"].split()[0] for m in outcome.transcript
                    if m.get("role") == "phase"] ==
               ["planner", "implementer", "reviewer"])

        done = assistant(tool_calls=[call("task_complete",
                                          {"summary": "done"}, "q1")])
        again = FakeProvider([
            assistant(content="PLAN: use Decimal"), done,
            assistant(content="VERDICT: CHANGES_REQUIRED\n1. rounding"), done,
            assistant(content="VERDICT: LGTM")])
        outcome = run_pipeline(again, role_models, ctx, "fix the bug",
                               quiet=True, review_rounds=1)
        rework = again.chat_calls[3][1]["content"]
        report("  the second attempt has the plan and the objections",
               outcome.success and "use Decimal" in rework
               and "1. rounding" in rework)
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_agent_specs(base):
    name = "agentspec: builtin specs scoped correctly"
    try:
        planner = get_spec("planner")
        implementer = get_spec("implementer")
        reviewer = get_spec("reviewer")
        chat = get_spec("chat")
        coding = get_spec("coding")
        ok = ("edit_file" not in planner.allowed_tools
              and implementer.allowed_tools is None
              and "run_command" in reviewer.allowed_tools
              and chat.allowed_tools == ()
              and isinstance(coding.completion, TaskCompletePolicy)
              and isinstance(chat.completion, InteractiveCompletionPolicy))
        report(name, ok)
        unknown_ok = False
        try:
            get_spec("nope")
        except KeyError:
            unknown_ok = True
        custom = AgentSpec(name="gamedev", description="x",
                           system_prompt="make games",
                           allowed_tools=("read_file", "write_file"))
        register_spec(custom)
        report("  unknown spec rejected / custom registered",
               unknown_ok and "gamedev" in spec_names()
               and get_spec("gamedev").system_prompt == "make games")
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_completion_policy(base):
    name = "completion policy drives loop gate without profile"
    try:
        repo = make_sample_repo(base)
        ctx = ToolContext(Sandbox(repo))
        test_cmd = '"{}" -m unittest test_app'.format(sys.executable)
        provider = FakeProvider([
            assistant(tool_calls=[call("task_complete",
                                       {"summary": "too early"}, "q1")]),
            assistant(tool_calls=[call("edit_file",
                                       {"path": "app.py",
                                        "old_string": "return a - b  # BUG",
                                        "new_string": "return a + b"}, "q2")]),
            assistant(tool_calls=[call("task_complete",
                                       {"summary": "done properly"}, "q3")]),
        ])
        loop = AgentLoop(provider, "fake/model", ctx, max_turns=6,
                         total_timeout=120, quiet=True,
                         completion_policy=TaskCompletePolicy(
                             test_commands=[test_cmd]))
        result = loop.run("fix add()")
        blocked = any(m.get("role") == "tool"
                      and "TEST GATE FAILED" in m.get("content", "")
                      for turn in provider.chat_calls for m in turn)
        report(name, result.success and blocked,
               "status={} blocked={}".format(result.status, blocked))

        chat_ctx = ToolContext(Sandbox(make_sample_repo(base)))
        pol = InteractiveCompletionPolicy()
        report("  interactive policy never blocks",
               pol.on_task_complete(chat_ctx) is None)
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_chat_session(base):
    name = "chat vertical slice over shared runtime"
    try:
        repo = make_sample_repo(base)

        class EchoProvider:
            name = "echo"

            def __init__(self):
                self.seen_models = []
                self.tools_seen = []

            def chat(self, *, model, messages, tools=None, temperature=None,
                     max_tokens=None, extra_body=None):
                self.seen_models.append(model)
                self.tools_seen.append(tools)
                last = messages[-1]["content"]
                return assistant(content="echo: {}".format(last))

        echo = EchoProvider()
        cp = os.path.join(base, "chat-checkpoint.json")
        inputs = iter(["hello world", "second message", "exit"])
        outputs = []
        info = run_chat(echo, model="m1",
                        system_prompt="you are chat",
                        input_fn=lambda: next(inputs),
                        output_fn=outputs.append,
                        checkpoint_path=cp)
        history_roles = [m["role"] for m in info["messages"]]
        with open(cp, encoding="utf-8") as fh:
            state = json.load(fh)
        report(name,
               info["status"] == "completed" and info["turns"] == 2
               and history_roles == ["system", "user", "assistant",
                                     "user", "assistant"]
               and state["status"] == "completed"
               and state["type"] == "chat"
               and any("echo: hello world" in o for o in outputs),
               "turns={} roles={}".format(info["turns"], history_roles))
        report("  no tools offered to provider",
               echo.tools_seen == [None, None])

        more = run_chat(echo, model="m1", system_prompt="you are chat",
                        output_fn=outputs.append, checkpoint_path=cp,
                        first_message="third message", non_interactive=True,
                        resume_state=state)
        report("  a resumed chat goes on from where it was",
               more["turns"] == 3 and [m["content"] for m in more["messages"]
                                       if m["role"] == "user"]
               == ["hello world", "second message", "third message"])
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_run_index(base):
    name = "run index: concurrent appends + stale lock + fold"
    try:
        index = os.path.join(base, "index.jsonl")
        import threading

        def worker(tag):
            for i in range(25):
                append_event(index, {"run_id": "{}-{}".format(tag, i // 10),
                                     "event": "started", "type": "coding_agent",
                                     "agent": "coding", "status": "RUNNING"})
                append_event(index, {"run_id": "{}-{}".format(tag, i // 10),
                                     "event": "finished", "status": "DONE"})

        threads = [threading.Thread(target=worker, args=("w{}".format(n),))
                   for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        with open(index, encoding="utf-8") as fh:
            lines = [json.loads(ln) for ln in fh if ln.strip()]
        report(name, len(lines) == 200,
               "lines={}".format(len(lines)))

        lock = index + ".lock"
        with open(lock, "w") as fh:
            fh.write("stale")
        stale_time = __import__("time").time() - 120
        os.utime(lock, (stale_time, stale_time))
        append_event(index, {"run_id": "after-stale", "event": "started",
                             "type": "chat", "agent": "chat",
                             "status": "RUNNING"})
        report("  stale lock broken automatically",
               not os.path.exists(lock))

        emit_started(index, run_id="r-done", type_="pipeline", agent="pipeline",
                     model="m", provider="p", project="proj")
        emit_finished(index, run_id="r-done", result_status="completed",
                      tokens={"total_tokens": 123}, duration=9.5,
                      artifacts=["final.json"])
        view = fold(index).get("r-done")
        report("  fold merges lifecycle",
               view["status"] == "DONE" and view["tokens"]["total_tokens"] == 123
               and view["artifacts"] == ["final.json"])
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_runs_cli(base):
    name = "runs cli: list filters + show detail"
    try:
        index = os.path.join(base, "cli-index.jsonl")
        emit_started(index, run_id="aaa", type_="coding_agent", agent="coding",
                     model="ox", provider="openrouter", project="D:\\proj")
        emit_finished(index, run_id="aaa", result_status="completed",
                      tokens={"total_tokens": 500}, duration=12.0)
        emit_started(index, run_id="bbb", type_="chat", agent="chat",
                     model="ox", provider="openrouter", project="D:\\proj")
        emit_started(index, run_id="ccc", type_="coding_agent", agent="coding",
                     model="glm", provider="openrouter", project="D:\\other")
        emit_finished(index, run_id="ccc", result_status="timeout")

        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc_all = runs_cli.main(["list", "--index", index])
        out_all = buf.getvalue()
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc_running = runs_cli.main(["list", "--index", index,
                                        "--status", "RUNNING"])
        out_running = buf2.getvalue()
        buf3 = io.StringIO()
        with redirect_stdout(buf3):
            rc_show = runs_cli.main(["show", "aaa", "--index", index])
        out_show = buf3.getvalue()
        report(name,
               rc_all == 0 and "aaa" in out_all and "ccc" in out_all
               and rc_running == 0 and "bbb" in out_running
               and "aaa" not in out_running
               and rc_show == 0 and "DONE" in out_show and "500" in out_show,
               "rc={} running_has_bbb={}".format(rc_running, "bbb" in out_running))
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_ui_validation(base):
    name = "ui server: spawn request validation"
    try:
        root = os.path.realpath(base)
        cfg = ui_server.Config(token="t", roots=[root])
        outside = tempfile.gettempdir()

        def expect_error(payload):
            try:
                ui_server.validate_spawn(payload, cfg)
                return False
            except ui_server.ValidationError:
                return True

        good = {"mode": "single", "workdir": root,
                "model": "stealth/ox-alpha", "task": "fix it",
                "policy": "deny"}
        argv, meta = ui_server.validate_spawn(dict(good), cfg)
        report(name,
               "--mode" in argv and argv[argv.index("--mode") + 1] == "single"
               and "--agent" in argv
               and argv[argv.index("--agent") + 1] == "coding"
               and bool(meta["run_id"]))

        checks = [
            ("workdir outside roots",
             dict(good, workdir=outside)),
            ("model id injection", dict(good, model='ox; rm -rf /')),
            ("policy enum", dict(good, policy="yolo;")),
            ("unknown agent spec", dict(good, agent="wizard")),
            ("bad worktree name", dict(good, worktree="../escape")),
            ("merge without commit",
             dict(good, on_complete="none", merge_after_success=True)),
            ("pipeline missing task",
             dict(mode="pipeline", workdir=root,
                  model="stealth/ox-alpha")),
            ("both task and task_file",
             dict(good, task_file=os.path.join(outside, "task.md"))),
            ("run_id bad chars", dict(good, run_id="a b/c")),
        ]
        all_rejected = True
        for label, payload in checks:
            if not expect_error(payload):
                all_rejected = False
                print("      not rejected: {}".format(label))
        report("  all malformed requests rejected", all_rejected)

        wl = ui_server.Config(token="t", roots=[root],
                              allowed_models=["stealth/ox-alpha"])
        whitelist_rejects = False
        try:
            ui_server.validate_spawn(dict(good, model="z-ai/glm-5.2"), wl)
        except ui_server.ValidationError:
            whitelist_rejects = True
        report("  model whitelist enforced",
               whitelist_rejects
               and isinstance(ui_server.validate_spawn(
                   dict(good), wl)[0], list))

        task_file = os.path.join(root, "task.md")
        with open(task_file, "w", encoding="utf-8") as fh:
            fh.write("do things")
        argv2, _ = ui_server.validate_spawn(
            dict(mode="single", workdir=root, model="m/x:free",
                 task_file=task_file, policy="yolo"), cfg)
        tf_idx = argv2.index("--task-file")
        report("  valid task_file resolves inside roots",
              os.path.realpath(argv2[tf_idx + 1]) ==
              os.path.realpath(task_file))
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_stop_graceful(base):
    name = "ui server: graceful stop then force path"
    try:
        p = subprocess.Popen([sys.executable, "-c",
                              "import time;time.sleep(60)"],
                             **ui_server.spawn_options())
        started = time.time()
        stopped = ui_server.stop_process(p, grace=6)
        elapsed = time.time() - started
        report(name, stopped and p.poll() is not None and elapsed < 30,
               "exit={} took={:.1f}s".format(p.returncode, elapsed))

        p2 = subprocess.Popen([sys.executable, "-c",
                               "import time;time.sleep(60)"],
                              **ui_server.spawn_options())
        p2.terminate()
        report("  already-exited process handled",
               ui_server.stop_process(p2) is True)
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_inbox(base):
    name = "inbox: queued instructions consumed at turn boundary"
    try:
        repo = make_sample_repo(base)
        ctx = ToolContext(Sandbox(repo))
        inbox = os.path.join(base, "inbox.jsonl")

        loop0 = AgentLoop(FakeProvider([]), "fake/model", ctx,
                          inbox_path=inbox)
        append_event(inbox, {"text": "first instruction"})
        append_event(inbox, {"text": "second instruction"})
        got = loop0.drain_inbox()
        report(name + " [drain]", got == ["first instruction",
                                          "second instruction"]
               and loop0.drain_inbox() == [])

        provider = FakeProvider([
            assistant(tool_calls=[call("read_file",
                                       {"path": "app.py"}, "i1")]),
            assistant(tool_calls=[call("task_complete",
                                       {"summary": "ok"}, "i2")]),
        ])
        loop = AgentLoop(provider, "fake/model", ctx, max_turns=5,
                         total_timeout=60, quiet=True, inbox_path=inbox)
        append_event(inbox, {"text": "focus on the add function only"})
        result = loop.run("do the task")
        second_call_msgs = provider.chat_calls[1] if \
            len(provider.chat_calls) > 1 else []
        injected = any(m.get("role") == "user"
                       and "[USER INSTRUCTION]" in m.get("content", "")
                       for m in second_call_msgs)
        report(name + " [loop]",
               result.success and injected
               and loop.injected_instructions == 1,
               "injected={}".format(loop.injected_instructions))

        class LateUser(FakeProvider):
            def chat(self, **kwargs):
                if len(self.chat_calls) == 0:
                    append_event(inbox, {"text": "and the README"})
                return super().chat(**kwargs)

        provider = LateUser([
            assistant(tool_calls=[call("task_complete",
                                       {"summary": "first"}, "l1")]),
            assistant(tool_calls=[call("task_complete",
                                       {"summary": "second"}, "l2")]),
        ])
        result = AgentLoop(provider, "fake/model", ctx, max_turns=5,
                           quiet=True, inbox_path=inbox).run("do the task")
        report("  one sent during the last turn is still acted on",
               result.success and result.final_text == "second"
               and "and the README" in provider.chat_calls[1][-1]["content"])
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_review_verdict(base):
    name = "review verdict: the last verdict line counts"
    try:
        wrong = [text for expected, text in (
            ("CHANGES_REQUIRED", "I cannot give VERDICT: LGTM here.\n\n"
                                 "VERDICT: CHANGES_REQUIRED\n1. fix it"),
            ("CHANGES_REQUIRED", "VERDICT: LGTM\nWait, a test fails.\n"
                                 "VERDICT: CHANGES_REQUIRED\n1. fix it"),
            ("LGTM", "All tests pass.\n\n**VERDICT:** **LGTM**"),
            ("LGTM", "VERDICT: LGTM (task done, tests pass)"),
            ("CHANGES_REQUIRED", "VERDICT: LGTM or CHANGES_REQUIRED"),
        ) if _parse_verdict(text)[0] != expected]
        verdict, passed_on = _parse_verdict("The --json flag is missing.")
        report(name, not wrong and verdict == "CHANGES_REQUIRED"
               and "--json flag is missing" in passed_on, str(wrong or ""))
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_one_reply(base):
    name = "several calls in one reply"
    try:
        ctx = ToolContext(Sandbox(make_sample_repo(base)))
        same = [call("read_file", {"path": "app.py"}, "s{}".format(i))
                for i in range(3)]
        result = AgentLoop(FakeProvider([
            assistant(tool_calls=same),
            assistant(tool_calls=[call("task_complete", {"summary": "ok"},
                                       "s9")]),
        ]), "fake/model", ctx, quiet=True).run("look")
        report(name + ": repeats are not a stalled loop",
               result.success, result.status)

        gate = TaskCompletePolicy(test_commands=[
            '"{}" -c "import os,sys; sys.exit(os.path.exists(\'broken\'))"'
            .format(sys.executable)])
        result = AgentLoop(FakeProvider([
            assistant(tool_calls=[
                call("task_complete", {"summary": "verified"}, "t1"),
                call("write_file", {"path": "broken", "content": "x"}, "t2")]),
            assistant(content="stuck"),
        ]), "fake/model", ctx, quiet=True, max_turns=1,
            completion_policy=gate).run("write")
        report("  the checks run after the last edit of the reply",
               result.status == "max_turns", result.status)
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_what_is_shown(base):
    name = "reading and running show what they say they show"
    try:
        repo = make_sample_repo(base)
        ctx = ToolContext(Sandbox(repo))
        long_file = os.path.join(repo, "long.py")
        with open(long_file, "w", encoding="utf-8") as fh:
            fh.writelines("value_{} = {!r}\n".format(i, "x" * 40)
                          for i in range(1, 901))
        offset, seen = 1, []
        while offset:
            out = dispatch_tool(ctx, "read_file",
                                {"path": "long.py", "offset": offset})
            seen += [int(line[:5]) for line in out.splitlines()[1:]
                     if line[:5].strip().isdigit()]
            more = out.rpartition("offset=")[2].rstrip("]")
            offset = int(more) if more.isdigit() else 0
        report(name + ": no line is skipped",
               seen == list(range(1, 901)), "{} lines".format(len(seen)))

        def write(content):
            return dispatch_tool(ctx, "write_file", {"path": "long.py",
                                                     "content": content})
        dispatch_tool(ctx, "read_file", {"path": "app.py"})
        with open(os.path.join(repo, "app.py"), "a", encoding="utf-8") as fh:
            fh.write("# added by the user\n")
        stale = dispatch_tool(ctx, "write_file", {"path": "app.py",
                                                  "content": "x = 1\n"})
        left_out = write("a = 1\n# ... rest of the code unchanged ...\n")
        ctx.seen_files.clear()
        dispatch_tool(ctx, "read_file", {"path": "long.py", "limit": 10})
        report("  a file is not overwritten with parts of it unknown or "
               "left out",
               stale.startswith("ERROR") and left_out.startswith("ERROR")
               and write("a = 1\n").startswith("ERROR")
               and os.path.getsize(long_file) > 900 * 40)

        script = os.path.join(repo, "noisy.py")
        with open(script, "w", encoding="utf-8") as fh:
            fh.write("print('ok line\\n' * 4000 + 'the reason')\n"
                     "raise SystemExit(1)\n")
        gate = failed_checks(ctx, ['"{}" noisy.py'.format(sys.executable)])
        report("  the end of a failing command's output is kept",
               gate is not None and "the reason" in gate
               and len(gate) < 9000)
        two = dispatch_tool(ctx, "run_command",
                            {"command": "echo one\necho two"})
        report("  a command of several lines runs whole or not at all",
               ("one" in two and "two" in two) if os.name != "nt"
               else two.startswith("ERROR"), two[:60])

        with open(os.path.join(repo, "git.bat"), "w") as fh:
            fh.write("@echo not git\n")
        diff = dispatch_tool(ctx, "git_diff", {})
        report("  git_diff comes from git and names the new files",
               "+# added by the user" in diff and "noisy.py" in diff
               and "not git" not in diff, _brief(diff))
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_unfinished_replies(base):
    name = "a conversation the server calls too long is shortened"
    try:
        class NoSummary(FakeProvider):
            def chat(self, *, messages, **options):
                if messages[0]["content"].startswith("You compress"):
                    return assistant(content="")
                return super().chat(messages=messages, **options)

        def run(steps, completion_policy=None, provider_class=FakeProvider,
                **options):
            ctx = ToolContext(Sandbox(make_sample_repo(base)))
            provider = provider_class(steps)
            loop = AgentLoop(provider, "fake/model", ctx, quiet=True,
                             completion_policy=completion_policy, **options)
            return loop.run("the task"), provider, loop

        def use(tool, arguments, n):
            return assistant(tool_calls=[call(tool, arguments,
                                              "u{}".format(n))])
        looks = [use("list_files", {"glob": "*.{}".format(i)}, i)
                 for i in range(6)]
        end = use("task_complete", {"summary": "ok"}, 99)
        too_long = ProviderError("HTTP 400")
        too_long.overflow = True
        result, provider, loop = run(
            looks + [too_long, assistant(content="GOAL: s"), end])
        report(name, result.success and result.compactions == 1
               and "GOAL: s" in str(provider.chat_calls[-1]),
               "status={} compactions={}".format(result.status,
                                                 result.compactions))

        write = use("write_file", {"path": "new.py", "content": "x = 1\n"}, 50)
        result, provider, _loop = run(
            [write] + looks + [end], provider_class=NoSummary,
            compact_chars=400, keep_messages=4)
        report("  without a summary the list of calls takes its place",
               result.success and result.compactions >= 1
               and "Files written: new.py" in str(provider.chat_calls[-1]),
               "compactions={}".format(result.compactions))

        cut = assistant(content="1. first, then")
        cut.finish_reason = "length"
        result, _provider, _loop = run([cut, assistant(content="whole plan")],
                                       get_spec("planner").completion)
        report("  an answer cut off at its limit is asked for again",
               result.final_text == "whole plan", result.final_text)

        result, _provider, _loop = run(
            [write] + [assistant(content="All done.")] * 3)
        report("  work reported in words ends as completed",
               result.success and result.final_text == "All done.",
               result.status)

        result, _provider, _loop = run([
            use(tool, {"path": path}, 2 * i + j) for i in range(5)
            for j, (tool, path) in enumerate((("read_file", "app.py"),
                                              ("list_files", ".")))])
        report("  two calls taking turns are a loop too",
               result.status == "tool_loop_stalled"
               and result.turns_used == 6,
               "{} after {}".format(result.status, result.turns_used))
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_resume_rules(base):
    name = "resume: a spent turn limit is given again"
    try:
        ctx = ToolContext(Sandbox(make_sample_repo(base)))
        first = os.path.join(base, "limit-a.json")
        second = os.path.join(base, "limit-b.json")
        looked = assistant(tool_calls=[call("list_files", {}, "r1")])
        AgentLoop(FakeProvider([looked]), "fake/model", ctx, quiet=True,
                  max_turns=1, checkpoint_path=first).run("task")
        with open(first, encoding="utf-8") as fh:
            state = json.load(fh)
        result = AgentLoop(FakeProvider([
            assistant(tool_calls=[call("task_complete", {"summary": "ok"},
                                       "r2")])]),
            "fake/model", ctx, quiet=True, max_turns=1,
            checkpoint_path=[second, first]).run("task", resume_state=state)
        saved = []
        for path in (first, second):
            with open(path, encoding="utf-8") as fh:
                saved.append(json.load(fh)["status"])
        report(name, state["status"] == "max_turns" and result.success
               and saved == ["completed", "completed"],
               "{} {}".format(result.status, saved))

        parser = run_driver.build_parser()
        refused = []
        for mode in ("pipeline", "chat"):
            args = parser.parse_args(["--workdir", base, "--mode", mode,
                                      "--resume", first])
            try:
                with open(os.devnull, "w") as quiet, \
                        contextlib.redirect_stderr(quiet):
                    run_driver.load_checkpoint(args, parser)
            except SystemExit:
                refused.append(mode)
        report("  a checkpoint of another mode is refused, not overwritten",
               refused == ["pipeline", "chat"], str(refused))
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_server_sessions(base):
    name = "ui server: the page does not hand out the token"
    root = os.path.realpath(make_sample_repo(base))
    cfg = ui_server.Config(token="tok-secret", roots=[root],
                           runs_dir=os.path.join(base, "ui-runs"),
                           allowed_models=["m/ok"])
    stand_in = os.path.join(base, "stand_in_agent.py")
    with open(stand_in, "w", encoding="utf-8") as fh:
        fh.write("import sys, time\n"
                 "if 'fail' in sys.argv: sys.exit('no api key')\n"
                 "time.sleep(60)\n")
    server = ui_server.HarnessServer(("127.0.0.1", 0),
                                     ui_server.make_handler(cfg), cfg)
    real_agent, ui_server.AGENT_PY = ui_server.AGENT_PY, stand_in
    threading.Thread(target=server.serve_forever, daemon=True).start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def ask(path, body=None, token="tok-secret"):
        request = urllib.request.Request(
            "http://127.0.0.1:{}{}".format(server.server_port, path),
            data=None if body is None else json.dumps(body).encode("utf-8"),
            headers={"X-Harness-Token": token} if token else {})
        try:
            with opener.open(request, timeout=30) as reply:
                return reply.status, reply.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8")

    try:
        status, page = ask("/", token=None)
        report(name, status == 200 and "tok-secret" not in page
               and ask("/api/state", token=None)[0] == 401)

        good = {"mode": "single", "workdir": root, "model": "m/ok",
                "task": "wait", "run_id": "one", "worktree": "lane"}
        started = ask("/api/sessions", good)[0]
        refused = [ask("/api/sessions", dict(good, **change))[0]
                   for change in ({"worktree": "other"},   # run_id is taken
                                  {"run_id": "two"},       # worktree in use
                                  {"run_id": ".."},
                                  {"run_id": "three", "worktree": "x",
                                   "fallback_models": ["m/other"]})]
        with open(os.path.join(cfg.runs_dir, "one", "checkpoint.json"), "w",
                  encoding="utf-8") as fh:
            fh.write("{}")
        refused.append(ask("/api/runs/one/resume", {})[0])
        report("  taken ids, busy worktrees, other models and a second "
               "agent on one session are refused",
               started == 200 and refused == [400, 409, 400, 400, 409],
               "{} {}".format(started, refused))

        # Stopped by force, as this stand-in never writes its own ending.
        ask("/api/runs/one/stop", {})
        ask("/api/jobs/one/stop", {})
        ask("/api/sessions", dict(good, run_id="bad", task="fail"))
        server.jobs["bad"]["proc"].wait(timeout=30)
        runs = {run["run_id"]: run for run in
                json.loads(ask("/api/state")[1])["runs"]}
        report("  a stopped session can be resumed, one that never started "
               "says why",
               runs["one"]["status"] == "INTERRUPTED"
               and "checkpoint.json" in runs["one"]["artifacts"]
               and runs["bad"]["status"] == "FAILED"
               and "no api key" in runs["bad"]["error"])

        lane = worktree.ensure_worktree(root, "lane")[0]
        elsewhere = os.path.join(base, "elsewhere-worktrees", "lane")
        os.makedirs(elsewhere)
        try:
            ui_server.git_diff_readonly(elsewhere, cfg)
            strict = False
        except ui_server.ValidationError:
            strict = True
        report("  the diff of a worktree is shown", strict and
               ui_server.git_diff_readonly(lane, cfg)["exit_code"] == 0)
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False
    finally:
        ui_server.AGENT_PY = real_agent
        for job in list(server.jobs.values()):
            ui_server.stop_process(job["proc"], grace=0.5)
            job["log_fh"].close()
        server.shutdown()
        server.server_close()


def scenario_fold_meta_title(base):
    name = "fold: title merged from meta event"
    try:
        index = os.path.join(base, "meta-index.jsonl")
        emit_started(index, run_id="ttt", type_="coding_agent",
                     agent="coding", model="m", provider="p", project="X")
        append_event(index, {"run_id": "ttt", "event": "meta",
                             "title": "TASK-3D-021 worker fix"})
        view = fold(index)["ttt"]
        report(name, view.get("title") == "TASK-3D-021 worker fix"
               and view["status"] == "RUNNING")
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_host_message_validation(base):
    name = "server guards: host header + message validation"
    try:
        ok_hosts = ["127.0.0.1", "127.0.0.1:8765", "localhost",
                    "localhost:80", "[::1]:9", "::1"]
        bad_hosts = ["evil.com", "127.0.0.1.evil.com", "internal.local:443"]
        hosts_ok = all(ui_server.host_allowed(h) for h in ok_hosts) and \
            not any(ui_server.host_allowed(h) for h in bad_hosts)

        short_ok = ui_server.validate_message("  do it  ") == "do it"
        empty_rejected = long_rejected = False
        try:
            ui_server.validate_message("   ")
        except ui_server.ValidationError:
            empty_rejected = True
        try:
            ui_server.validate_message("x" * 8001)
        except ui_server.ValidationError:
            long_rejected = True
        report(name, hosts_ok and short_ok and empty_rejected
               and long_rejected,
               "hosts={} short={} empty={} long={}".format(
                   hosts_ok, short_ok, empty_rejected, long_rejected))

        repo = make_sample_repo(base)
        with open(os.path.join(repo, "app.py"), encoding="utf-8") as fh:
            fixed = fh.read().replace("return a - b  # BUG", "return a + b")
        with open(os.path.join(repo, "app.py"), "w", encoding="utf-8") as fh:
            fh.write(fixed)
        cfg = ui_server.Config(token="t", roots=[repo])
        diff = ui_server.git_diff_readonly(repo, cfg)
        report("  read-only git diff works inside root",
               "+    return a + b" in diff["diff"] and "--stat" not in diff["stat"])
        outside = tempfile.gettempdir()
        rejected = False
        try:
            ui_server.git_diff_readonly(outside, cfg)
        except ui_server.ValidationError:
            rejected = True
        report("  diff outside roots rejected", rejected)
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_plain_text_completion(base):
    name = "plain-text only + nudge exhausted -> analysis_only (비성공)"
    try:
        repo = make_sample_repo(base)
        sandbox = Sandbox(repo)
        provider = FakeProvider([assistant(content="All done already.")] * 5)
        loop = AgentLoop(provider, "fake/model", ToolContext(sandbox),
                         max_turns=5, quiet=True)
        result = loop.run("say something")
        report(name, (not result.success) and result.status == "analysis_only"
               and "All done already." in result.final_text,
               "status={} success={}".format(result.status, result.success))
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_analysis_only_fresh(base):
    name = "analysis_only 이후 재시도는 fresh session으로 시작"
    try:
        repo = make_sample_repo(base)
        sandbox = Sandbox(repo)
        # 1) text-only 5회 → analysis_only (비성공)
        provider = FakeProvider([assistant(content="no changes needed")] * 5)
        loop = AgentLoop(provider, "fake/model", ToolContext(sandbox),
                         max_turns=5, quiet=True)
        r1 = loop.run("implement")
        if r1.success or r1.status != "analysis_only":
            report(name, False, "1차가 analysis_only 아니었음: status={}".format(r1.status))
            return False
        # 2) 실제 task_complete 도구 호출 → completed, 정상 종료 (fresh 세션 재개 시나리오)
        provider2 = FakeProvider([
            assistant(tool_calls=[call("task_complete", {"summary": "done"}, "z1")]),
        ])
        loop2 = AgentLoop(provider2, "fake/model", ToolContext(sandbox),
                          max_turns=5, quiet=True)
        r2 = loop2.run("finish")
        report(name, r2.success and r2.status == "completed",
               "status={} success={}".format(r2.status, r2.success))
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_analysis_only_tool_then_completed(base):
    name = "read/edit/task_complete 도구 사용 → completed (analysis_only 아님)"
    try:
        repo = make_sample_repo(base)
        sandbox = Sandbox(repo)
        provider = FakeProvider([
            assistant(tool_calls=[call("read_file", {"path": "b.txt"}, "r1")]),
            assistant(tool_calls=[call("task_complete", {"summary": "read done"}, "r2")]),
        ])
        loop = AgentLoop(provider, "fake/model", ToolContext(sandbox),
                         max_turns=5, quiet=True)
        result = loop.run("read then finish")
        report(name, result.success and result.status == "completed",
               "status={} success={}".format(result.status, result.success))
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_tool_loop_stalled(base):
    name = "동일 tool 반복(3회) & 변경 없음 → TOOL_LOOP_STALLED"
    try:
        repo = make_sample_repo(base)
        sandbox = Sandbox(repo)
        # read_file 동일 인자 3회 반복하고 아무것도 변경하지 않음
        provider = FakeProvider([
            assistant(tool_calls=[call("read_file", {"path": "b.txt"}, "t1")]),
            assistant(tool_calls=[call("read_file", {"path": "b.txt"}, "t2")]),
            assistant(tool_calls=[call("read_file", {"path": "b.txt"}, "t3")]),
        ])
        loop = AgentLoop(provider, "fake/model", ToolContext(sandbox),
                         max_turns=5, quiet=True)
        result = loop.run("keep reading")
        report(name, (not result.success) and result.status == "tool_loop_stalled",
               "status={} success={}".format(result.status, result.success))

        # 같은 명령이라도 호출할 때마다 작업 폴더가 바뀌면 멈춘 것이 아니다
        grow = {"command": "echo x>>grow.txt"}
        provider2 = FakeProvider(
            [assistant(tool_calls=[call("run_command", grow, "g{}".format(i))])
             for i in range(3)] +
            [assistant(tool_calls=[call("task_complete", {"summary": "ok"}, "g9")])])
        r2 = AgentLoop(provider2, "fake/model", ToolContext(sandbox),
                       max_turns=6, quiet=True).run("append three times")
        report("  repeated call that changes the tree is not a stall",
               r2.success, "status={}".format(r2.status))
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_tool_scope(base):
    name = "tool scope: read-only agent cannot write; plain-text answer completes"
    try:
        repo = make_sample_repo(base)
        spec = get_spec("planner")
        provider = FakeProvider([
            assistant(tool_calls=[call("write_file",
                                       {"path": "sneaky.txt", "content": "x"}, "s1")]),
            assistant(content="PLAN: nothing to change"),
        ])
        loop = AgentLoop(provider, "fake/model", ToolContext(Sandbox(repo)),
                         system_prompt=spec.system_prompt,
                         allowed_tools=spec.allowed_tools,
                         completion_policy=spec.completion,
                         max_turns=4, quiet=True)
        result = loop.run("plan it")
        refused = any(m.get("role") == "tool"
                      and "not available to this agent" in m.get("content", "")
                      for m in provider.chat_calls[-1])
        report(name, result.success and refused
               and result.final_text.startswith("PLAN")
               and not os.path.exists(os.path.join(repo, "sneaky.txt")),
               "status={} refused={}".format(result.status, refused))
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_text_preservation(base):
    name = "edit_file keeps the file's encoding and line endings"
    try:
        repo = make_sample_repo(base)
        ctx = ToolContext(Sandbox(repo))
        original = "# 한글 주석\r\nvalue = 1\r\nprint(value)\r\n".encode("cp949")
        target = os.path.join(repo, "legacy.py")
        with open(target, "wb") as fh:
            fh.write(original)
        out = dispatch_tool(ctx, "edit_file",
                            {"path": "legacy.py",
                             "old_string": "value = 1\nprint(value)",
                             "new_string": "value = 2\nprint(value)"})
        with open(target, "rb") as fh:
            after = fh.read()
        report(name, out.startswith("edited")
               and after == original.replace(b"value = 1", b"value = 2"),
               out[:60])
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_resume_dangling_call(base):
    name = "resume: tool call an interrupted run left unanswered is closed"
    try:
        repo = make_sample_repo(base)
        cut = assistant(tool_calls=[call("read_file", {"path": "app.py"}, "d1")])
        state = {"task": "fix", "turns_used": 1,
                 "messages": [{"role": "system", "content": "s"},
                              {"role": "user", "content": "fix"},
                              cut.raw_assistant_message]}
        provider = FakeProvider([
            assistant(tool_calls=[call("task_complete", {"summary": "ok"}, "d2")])])
        result = AgentLoop(provider, "fake/model", ToolContext(Sandbox(repo)),
                           max_turns=3, quiet=True).run("fix", resume_state=state)
        last_sent = provider.chat_calls[0][-1]
        report(name, result.success and last_sent.get("role") == "tool"
               and last_sent.get("tool_call_id") == "d1")
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_custom_provider(base):
    name = "custom provider: OpenAI-compatible endpoint, no API key"
    try:
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from unittest import mock
        seen = {}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                seen["path"] = self.path
                seen["auth"] = self.headers.get("Authorization")
                seen["model"] = json.loads(self.rfile.read(length)).get("model")
                seen["requests"] = seen.get("requests", 0) + 1
                status, answer = {
                    "too-long": (400, {"error": {
                        "code": "context_length_exceeded"}}),
                    "no-money": (429, {"error": {
                        "code": "insufficient_quota"}}),
                }.get(seen["model"], (200, {"choices": [{"message": {
                    "role": "assistant", "content": "pong"}}]}))
                body = json.dumps(answer).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with mock.patch.dict(os.environ, {"NO_PROXY": "127.0.0.1"}):
                os.environ.pop("CUSTOM_API_KEY", None)
                provider = build_provider(
                    "custom", max_retries=0,
                    base_url="http://127.0.0.1:{}/v1".format(server.server_port))
                result = provider.chat(
                    model="local-model",
                    messages=[{"role": "user", "content": "ping"}])
                report(name, result.content == "pong"
                       and seen.get("auth") is None
                       and seen.get("path") == "/v1/chat/completions"
                       and seen.get("model") == "local-model",
                       "seen={}".format(seen))
                provider.cfg.max_retries = 1
                provider.cfg.backoff_initial = 0.01
                seen["requests"], failed = 0, {}
                for model in ("too-long", "no-money"):
                    try:
                        provider.chat(model=model, messages=[])
                    except ProviderError as exc:
                        failed[model] = exc.overflow
                report("  too long and out of quota are told apart from "
                       "errors that waiting cures",
                       failed == {"too-long": True, "no-money": False}
                       and seen["requests"] == 2,
                       "{} requests={}".format(failed, seen["requests"]))
        finally:
            server.shutdown()
            server.server_close()
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_command_timeout(base):
    name = "run_command: a timeout also stops what the shell started"
    try:
        repo = make_sample_repo(base)
        started = time.time()
        out = dispatch_tool(ToolContext(Sandbox(repo)), "run_command", {
            "command": '"{}" -c "import time; time.sleep(30)"'.format(sys.executable),
            "timeout_sec": 2})
        elapsed = time.time() - started
        report(name, out.startswith("exit_code: TIMEOUT") and elapsed < 15,
               "returned after {:.1f}s".format(elapsed))
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


EXPLORE_FILES = {
    "src/shop/order/OrderStore.java": (
        "package shop.order;\n"
        "\n"
        "import java.util.List;\n"
        "\n"
        "/** class Ghost { void never() {} } */\n"
        "public interface OrderStore {\n"
        "    Order load(long id);\n"
        "    void save(Order order);\n"
        "}\n"),
    "src/shop/order/MemoryStore.java": (
        "package shop.order;\n"
        "\n"
        "public class MemoryStore extends BaseStore implements OrderStore {\n"
        "    private static final String NOTE = \"class Fake { void save() {} }\";\n"
        "    private int count;\n"
        "\n"
        "    public MemoryStore(int size) { this.count = size; }\n"
        "\n"
        "    @Override\n"
        "    public Order load(long id) {\n"
        "        // save(null) in a comment is not a call\n"
        "        return null;\n"
        "    }\n"
        "\n"
        "    @Override\n"
        "    public void save(Order order) {\n"
        "        if (order != null) { count++; }\n"
        "    }\n"
        "\n"
        "    enum Mode { FAST, SAFE }\n"
        "}\n"),
    "src/shop/web/Checkout.java": (
        "package shop.web;\n"
        "\n"
        "import shop.order.OrderStore;\n"
        "\n"
        "public class Checkout {\n"
        "    private final OrderStore store;\n"
        "\n"
        "    Checkout(OrderStore store) { this.store = store; }\n"
        "\n"
        "    void pay(Order order) {\n"
        "        String text = \"store.save(order)\";\n"
        "        store.save(order);\n"
        "    }\n"
        "}\n"),
    "src/shop/db/OrderMapper.java": (
        "package shop.db;\n"
        "\n"
        "public interface OrderMapper {\n"
        "    Order findOrder(long id);\n"
        "}\n"),
    "mapper/OrderMapper.xml": (
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        "<mapper namespace=\"shop.db.OrderMapper\">\n"
        "  <!-- <select id=\"ghost\"> -->\n"
        "  <select id=\"findOrder\" resultType=\"Order\">\n"
        "    select * from orders where id = #{id}\n"
        "  </select>\n"
        "</mapper>\n"),
    "web/basket.ts": (
        "// function ghost() {}\n"
        "export interface Cart { total(): number; size: number }\n"
        "export class Basket implements Cart {\n"
        "  private items: string[] = [];\n"
        "  size = 0;\n"
        "  total(): number { const text = \"function fake() {\"; return this.items.length; }\n"
        "  add = (item: string) => { this.items.push(item); };\n"
        "}\n"
        "export function makeBasket(): Basket { return new Basket(); }\n"
        "export const double = (n: number) => n * 2;\n"
        "type Price = { amount: number };\n"
        "const pattern = /[{}\"]/g;\n"
        "function afterRegex() { return `${pattern} }`; }\n"),
    "web/Pick.vue": (
        "<template><p @click=\"pick(item)\">{{ label }} isn't code</p></template>\n"
        "<script>\n"
        "export default {\n"
        "  methods: {\n"
        "    pick(item) { return item; },\n"
        "  },\n"
        "};\n"
        "function helper() { return 1; }\n"
        "</script>\n"),
    "db/schema.sql": (
        "-- create table ghost (id int);\n"
        "CREATE TABLE IF NOT EXISTS shop.orders (id int, note text default 'create table fake (x int)');\n"
        "create or replace view order_view as select * from shop.orders;\n"),
    "tools/ledger.py": (
        "class Ledger:\n"
        "    rate = 2\n"
        "\n"
        "    def post(self, amount):\n"
        "        def rounded():\n"
        "            return amount\n"
        "        return \"def ghost(): pass\"\n"
        "\n"
        "\n"
        "def audit(ledger):\n"
        "    return ledger.post(1)\n"),
    "tools/draft.py": (
        "class Draft:\n"
        "    def keep(self):\n"
        "        pass\n"
        "\n"
        "def broken(:\n"
        "    pass\n"),
}

_explore_counter = [0]


def make_explore_tree(base):
    """A small mixed-language tree for the exploration scenarios."""
    _explore_counter[0] += 1
    root = os.path.join(base, "explore-tree-{}".format(_explore_counter[0]))
    for rel, text in EXPLORE_FILES.items():
        path = os.path.join(root, rel.replace("/", os.sep))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    return root


def _tree_files(root):
    found = set()
    for folder, _dirs, files in os.walk(root):
        for fname in files:
            found.add(os.path.relpath(os.path.join(folder, fname), root))
    return found


def explore_ctx(tree, store, tokens=None):
    from harness import codetools
    ctx = ToolContext(Sandbox(tree))
    ctx.extra_tools = {"code_map", "find_definition", "find_references"}
    ctx.explore = codetools.Settings(index_dir=store, result_tokens=tokens)
    return ctx


def _brief(text):
    # Tool output on one line, for the detail of a report.
    return " / ".join(part.strip() for part in text.splitlines()
                      if part.strip())


def scenario_search_coverage(base):
    name = "search_files: one file as path, and .gitignore with negation"
    try:
        from harness import fileset, search
        root = os.path.join(base, "search-tree")

        def put(rel, text, mode="w"):
            path = os.path.join(root, rel.replace("/", os.sep))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, mode) as fh:
                fh.write(text)

        put(".gitignore", "ignored/\n*.log\n!keep.log\n")
        put("deep/.gitignore", "inner/secret.txt\n")
        put("a.py", "x = 1\nNEEDLE = 2\ny = 3\n")
        put("ignored/x.py", "NEEDLE\n")
        put("keep.log", "NEEDLE\n")
        put("drop.log", "NEEDLE\n")
        put("deep/inner/secret.txt", "NEEDLE\n")
        put("deep/inner/open.txt", "NEEDLE a(b\n")
        put("big.txt", "NEEDLE\n" + "x" * 1_100_000)
        put("blob.dat", b"NEEDLE\x00\x01", "wb")
        put("slow.txt", "a" * 4000 + "!\n")
        for i in range(30):
            put("many/m{:02d}.txt".format(i), "common\n" * 10)
            put("wide/w{:02d}.txt".format(i),
                ("longline " + "word " * 18 + "\n") * 10)
        put("zlast/z.txt", "common\n")
        ctx = ToolContext(Sandbox(root))

        one = dispatch_tool(ctx, "search_files",
                            {"pattern": "NEEDLE", "path": "a.py"})
        found = dispatch_tool(ctx, "search_files", {"pattern": "NEEDLE"})
        hit_files = sorted(line.split(":")[0] for line in found.splitlines()
                           if not line.startswith("["))
        walked = fileset.collect(root, use_git=False)
        report(name, "a.py:2: NEEDLE = 2" in one
               and hit_files == ["a.py", "deep/inner/open.txt", "keep.log"]
               and walked.ignored == 3,
               "{} | {} | ignored={}".format(one[:30], hit_files,
                                            walked.ignored))
        report("  what was not searched is named: too large, binary, ignored",
               "over 1 MB (big.txt)" in found and "1 binary" in found
               and "ignored by .gitignore" in found, _brief(found[-200:]))

        common = dispatch_tool(ctx, "search_files", {"pattern": "common"})
        report("  past the cap every folder still shows, with counts per file",
               "301 matching lines in 31 files" in common
               and "zlast/z.txt:1: common" in common
               and "many/m29.txt:" in common
               and "[matching lines per file]" in common,
               _brief(common[:120]))

        from harness import codetools
        from harness.context import estimate_tokens
        narrow = ToolContext(Sandbox(root))
        narrow.explore = codetools.Settings(result_tokens=600)
        fitted = dispatch_tool(narrow, "search_files", {"pattern": "longline"})
        report("  with a known context length the counts and the closing "
               "notes are inside the room of one result, not on top of it",
               estimate_tokens(fitted) <= 600 and "over 1 MB" in fitted
               and "wide/w29.txt: 10" in fitted,
               "{} tokens".format(estimate_tokens(fitted)))

        ctx.tool_overrides["search_files"] = search.FULL_SPEC
        counted = dispatch_tool(ctx, "search_files",
                                {"pattern": "common", "files_only": True})
        fixed = dispatch_tool(ctx, "search_files",
                              {"pattern": "a(b", "fixed": True})
        around = dispatch_tool(ctx, "search_files",
                               {"pattern": "NEEDLE", "path": "a.py",
                                "context": 1})
        report("  files_only, fixed and context options",
               ":1: common" not in counted and "zlast/z.txt" in counted
               and "deep/inner/open.txt:1:" in fixed
               and "a.py-1- x = 1" in around and "a.py-3- y = 3" in around,
               _brief("{} | {}".format(fixed[:50], around[:60])))

        def listed(glob, **more):
            return dispatch_tool(ctx, "list_files", dict(more, glob=glob))
        found = dispatch_tool(ctx, "search_files", {
            "pattern": "x = 1", "glob": "**/*.py"})
        report("  `**/` in a wildcard means any folder, and a wildcard that "
               "fits nothing says what is there",
               "a.py" in listed("**/*.py").splitlines()
               and "a.py:1:" in found
               and listed("**/*.kt", recursive=True).startswith(
                   "(no matches for '**/*.kt'; there are: "),
               _brief(listed("**/*.kt", recursive=True)))

        # Time running out: source is searched first, a repository inside
        # the tree last and only when the tree itself was finished, and the
        # answer does not claim "no matches".
        mixed = os.path.join(base, "search_order")
        for rel in ("data/a.json", "lib/inner/.git/HEAD", "lib/inner/x.py",
                    "lib/inner/n.md", "src/z.py"):
            target = os.path.join(mixed, *rel.split("/"))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "w", encoding="utf-8") as fh:
                fh.write("text\n")
        real_scan, order = search.scan.scan, []

        def two_files(paths, *_rest):
            order.extend(os.path.relpath(path, mixed).replace(os.sep, "/")
                         for path in paths)
            return [{"done": 1, "stopped": len(order) in stops}]
        search.scan.scan = two_files
        said = []
        try:
            for stops in ((2,), (4,)):      # in the tree; in the inner one
                del order[:]
                text = dispatch_tool(ToolContext(Sandbox(mixed)),
                                     "search_files", {"pattern": "needle"})
                said.append((text, list(order)))
        finally:
            search.scan.scan = real_scan
        report("  source files are searched first, repositories inside the "
               "tree last, and an unfinished search says so",
               said[0][1] == ["src/z.py", "data/a.json"]
               and said[0][0].startswith("search not finished")
               and said[1][1] == ["src/z.py", "data/a.json",
                                  "lib/inner/x.py", "lib/inner/n.md"]
               and said[1][0].startswith("search not finished")
               and "searched only in part, 1 of 2 files: the separate "
                   "repositories lib/inner/" in said[1][0],
               _brief(str(said)))

        with open(os.path.join(mixed, "lib", "inner", "x.py"), "w",
                  encoding="utf-8") as fh:
            fh.write("needle\n" * 500)
        with open(os.path.join(mixed, "src", "z.py"), "w",
                  encoding="utf-8") as fh:
            fh.write("one needle\n")
        crowded = dispatch_tool(ToolContext(Sandbox(mixed)), "search_files",
                                {"pattern": "needle"})
        report("  a repository inside the tree does not crowd out the "
               "tree's own matches",
               crowded.splitlines()[1] == "src/z.py:1: one needle"
               and "lib/inner/: 500 in 1 files (separate repository" in crowded,
               _brief(crowded[:120]))

        budget, search.SEARCH_SECONDS = search.SEARCH_SECONDS, 2.0
        started = time.time()
        try:
            slow = dispatch_tool(ctx, "search_files", {"pattern": "(a+)+$"})
        finally:
            search.SEARCH_SECONDS = budget
        elapsed = time.time() - started
        report("  a runaway pattern is stopped and reported",
               "stopped: time budget" in slow and elapsed < 15,
               "{:.1f}s {}".format(elapsed, slow[-120:]))
        report("  a repeat around alternatives is run where it can be "
               "stopped as well",
               search.analyse("(a|aa)+$", 0)[2]
               and not search.analyse("(foo|bar)baz", 0)[2])

        outside = os.path.join(base, "search-outside")
        os.makedirs(outside)
        with open(os.path.join(outside, "o.txt"), "w") as fh:
            fh.write("NEEDLE\n")
        link = os.path.join(root, "link")
        try:
            os.symlink(outside, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            # No right to make symlinks here; a Windows junction needs none.
            if os.name == "nt":
                subprocess.run(["cmd", "/c", "mklink", "/J", link, outside],
                               capture_output=True)
        linked = os.path.isfile(os.path.join(link, "o.txt"))
        through = dispatch_tool(ctx, "search_files", {"pattern": "NEEDLE"})
        report("  a link out of the working directory is not followed"
               + ("" if linked else " (links unavailable: not exercised)"),
               "o.txt:1" not in through)
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_code_outline(base):
    name = "code map: Java types, members and enum constants"
    try:
        import re
        from harness import codemap

        def outline(rel, text=None):
            src = codemap.outline(rel, EXPLORE_FILES[rel] if text is None
                                  else text)
            return src, {(s[0], (s[2] + "." if s[2] else "") + s[1], s[3])
                         for s in src.symbols}

        def names(found):
            return {entry[1].rpartition(".")[2] for entry in found}

        _src, face = outline("src/shop/order/OrderStore.java")
        _src, impl = outline("src/shop/order/MemoryStore.java")
        report(name, {("interface", "OrderStore", 6),
                      ("method", "OrderStore.load", 7),
                      ("method", "OrderStore.save", 8)} <= face
               and {("class", "MemoryStore", 3),
                    ("constant", "MemoryStore.NOTE", 4),
                    ("field", "MemoryStore.count", 5),
                    ("constructor", "MemoryStore.MemoryStore", 7),
                    ("method", "MemoryStore.load", 10),
                    ("method", "MemoryStore.save", 16),
                    ("enum", "MemoryStore.Mode", 20),
                    ("constant", "MemoryStore.Mode.SAFE", 20)} <= impl
               and not {"Ghost", "never", "Fake"} & names(face | impl),
               "{}".format(sorted(impl)[:4]))

        _src, line = outline("Line.java", (
            "record Line<T>(@Size(max = 3) Map<String, T> tags,\n"
            "               int... sizes) implements Row<T> {\n"
            "    Line { check(tags); }\n"
            "    int total() { return 0; }\n"
            "}\n"))
        report("  a Java record: its components and compact constructor",
               line == {("record", "Line", 1), ("field", "Line.tags", 1),
                        ("field", "Line.sizes", 2),
                        ("constructor", "Line.Line", 3),
                        ("method", "Line.total", 4)}, "{}".format(sorted(line)))
        _src, several = outline("Several.java",
                                "class Several {\n    int a, b = 3, c;\n}\n")
        report("  every name of one Java field declaration, also after an "
               "initializer", {"Several.a", "Several.b", "Several.c"}
               <= {entry[1] for entry in several}, "{}".format(sorted(several)))

        _src, ts = outline("web/basket.ts")
        _src, vue = outline("web/Pick.vue")
        report("  TypeScript and a Vue script block, past comments, strings "
               "and a regex literal",
               {("interface", "Cart", 2), ("method", "Cart.total", 2),
                ("class", "Basket", 3), ("method", "Basket.total", 6),
                ("method", "Basket.add", 7), ("function", "makeBasket", 9),
                ("function", "double", 10), ("type", "Price", 11),
                ("function", "afterRegex", 13)} <= ts
               and not {"ghost", "fake"} & names(ts)
               and {("method", "default.methods.pick", 5),
                    ("function", "helper", 8)} <= vue,
               "{} | {}".format(sorted(names(ts)), sorted(vue)))

        loose, bare = outline("web/bare.ts", (
            "const label = 'x'\n"
            "let count = 0\n"
            "const tag = /ab+c/\n"
            "export function afterAll() {}\n"
            "class Form {\n"
            "  title = ''\n"
            "  size: number = 1\n"
            "  options: { retries: number } = { retries: 1 }\n"
            "  submit() {}\n"
            "}\n"))
        report("  JavaScript without semicolons: a line that ends in a "
               "string or a regex ends its statement, and nothing is listed "
               "twice",
               bare == {("variable", "label", 1), ("variable", "count", 2),
                        ("variable", "tag", 3), ("function", "afterAll", 4),
                        ("class", "Form", 5), ("property", "Form.title", 6),
                        ("property", "Form.size", 7),
                        ("property", "Form.options", 8),
                        ("method", "Form.submit", 9)}
               and len(loose.symbols) == len(bare), "{}".format(sorted(bare)))

        _src, sql = outline("db/schema.sql")
        _src, xml = outline("mapper/OrderMapper.xml")
        _src, other = outline("pom.xml", "<project><name>x</name></project>")
        report("  SQL objects and MyBatis mapper statements",
               sql == {("table", "shop.orders", 2), ("view", "order_view", 3)}
               and xml == {("mapper", "shop.db.OrderMapper", 2),
                           ("select", "shop.db.OrderMapper.findOrder", 4)}
               and not other, "{} | {}".format(sorted(sql), sorted(xml)))

        _src, py = outline("tools/ledger.py")
        broken, draft = outline("tools/draft.py")
        report("  Python through ast, and by def/class lines when it does "
               "not parse",
               py == {("class", "Ledger", 1), ("attribute", "Ledger.rate", 2),
                      ("method", "Ledger.post", 4),
                      ("function", "Ledger.post.rounded", 5),
                      ("function", "audit", 10)}
               and {("class", "Draft", 1), ("method", "Draft.keep", 2),
                    ("function", "broken", 5)} <= draft
               and "not parsed" in broken.note, "{}".format(sorted(draft)))

        import warnings
        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter("always")
            paged, feed = outline("old.py", (
                "import re\n\x0c\nPAT = re.compile('\\d')\n"
                "def late():\n    pass\n"))
        report("  lines are numbered as read_file numbers them (a form feed "
               "breaks a line), and a file's own warnings stay out",
               feed == {("variable", "PAT", 4), ("function", "late", 5)}
               and paged.symbols[1][5] == "def late():" and not warned,
               "{} warned={}".format(sorted(feed), len(warned)))

        @codemap.language("toy", ".toy", syntax="c")
        def _toy(src):
            for match in re.finditer(r"\bproc\s+(\w+)", src.code):
                src.add("function", match.group(1), match.start(1))
        try:
            _src, toy = outline("x/a.toy", "// proc hidden\nproc shown {}\n")
        finally:
            del codemap.LANGUAGES[".toy"]
        report("  a new language is one registered function",
               toy == {("function", "shown", 2)}, "{}".format(toy))
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_code_index(base):
    name = "code index: kept outside the tree, unchanged files not read again"
    try:
        from harness import codeindex
        tree = make_explore_tree(base)
        store = os.path.join(base, "index-store")
        before = _tree_files(tree)
        index = codeindex.Index(tree, store)
        built = index.refresh()
        again = index.refresh()
        report(name, built.outlined == len(EXPLORE_FILES) and again.read == 0
               and os.path.dirname(index.path) == store
               and _tree_files(tree) == before,
               "outlined={} reread={}".format(built.outlined, again.read))

        ledger = os.path.join(tree, "tools", "ledger.py")
        with open(ledger, "a", encoding="utf-8", newline="\n") as fh:
            fh.write("\n\ndef settle():\n    return 0\n")
        stamp = time.time() + 5
        os.utime(os.path.join(tree, "db", "schema.sql"), (stamp, stamp))
        os.remove(os.path.join(tree, "tools", "draft.py"))
        changed = index.refresh()
        report("  only the changed file is outlined again; a deleted one "
               "leaves the index",
               changed.read == 2 and changed.outlined == 1
               and changed.removed == 1
               and [s.line for s in index.named("settle")] == [14]
               and not index.named("Draft"),
               "read={} outlined={} removed={}".format(
                   changed.read, changed.outlined, changed.removed))

        total = index.totals()
        path = index.path
        index.close()
        with open(path, "wb") as fh:
            fh.write(b"this is not a database" * 50)
        rebuilt = codeindex.Index(tree, store)
        rebuilt.refresh()
        after_damage = rebuilt.totals()
        rebuilt.db.execute("PRAGMA user_version = 999")
        rebuilt.close()
        outdated = codeindex.Index(tree, store)
        emptied = outdated.totals()
        outdated.refresh()
        report("  a damaged or outdated index file is rebuilt",
               after_damage == total and "rebuilt" in rebuilt.note
               and emptied == (0, 0) and outdated.totals() == total,
               "{} {} {} {}".format(total, after_damage, emptied,
                                    outdated.totals()))

        wait, codeindex.BUSY_SECONDS = codeindex.BUSY_SECONDS, 0.2
        try:
            second = codeindex.Index(tree, store)
        finally:
            codeindex.BUSY_SECONDS = wait
        with open(ledger, "a", encoding="utf-8", newline="\n") as fh:
            fh.write("\n\ndef refund():\n    return 0\n")
        outdated.db.execute("BEGIN IMMEDIATE")      # another run is writing
        try:
            held = second.refresh()
            usable = [s.line for s in second.named("settle")] == [14]
        finally:
            outdated.db.execute("COMMIT")
        freed = second.refresh()
        report("  an index another run is writing is used as it stands",
               held.busy and usable and not freed.busy
               and len(second.named("refund")) == 1,
               "busy={} then={}".format(held.busy, freed.busy))
        second.close()
        outdated.close()

        inside = codeindex.Index(tree, os.path.join(tree, ".index"))
        inside.refresh()
        report("  an index folder inside the tree is refused: memory only",
               inside.path is None and "in memory" in inside.note
               and len(inside.named("Ledger")) == 1
               and not os.path.exists(os.path.join(tree, ".index")))
        inside.close()
        blocker = os.path.join(base, "not-a-folder")
        open(blocker, "w").close()
        nowhere = codeindex.Index(tree, os.path.join(blocker, "index"))
        report("  an index folder that cannot be made: memory only, and "
               "said so", nowhere.path is None and "in memory" in nowhere.note,
               nowhere.note)
        nowhere.close()

        # Two runs index the same tree at once: the second compares the
        # tree with the index before the first has stored anything.
        shared = os.path.join(base, "index-shared")
        early = codeindex.Index(tree, shared)
        late = codeindex.Index(tree, shared)
        real_language = codeindex.codemap.language_of

        def first_gets_there(path):
            codeindex.codemap.language_of = real_language
            early.refresh()
            return real_language(path)
        codeindex.codemap.language_of = first_gets_there
        try:
            late.refresh()
        finally:
            codeindex.codemap.language_of = real_language
        report("  two runs building the same index at once both keep it",
               not late.note and late.path and late.totals() == early.totals()
               and early.totals()[0] > 0,
               "{} {} {}".format(late.note, late.totals(), early.totals()))
        early.close()

        # A file another program holds cannot be opened; later it can.
        real_load = late._load
        late._load = lambda item: (b"", "unreadable") \
            if item[0] == "tools/ledger.py" else real_load(item)
        with open(ledger, "a", encoding="utf-8", newline="\n") as fh:
            fh.write("\n\ndef reopen():\n    return 0\n")
        late.refresh()
        held = len(late.named("reopen")), list(late.skipped())
        late._load = real_load
        late.refresh()
        report("  a file that could not be opened is tried again",
               held == (0, ["unreadable"]) and len(late.named("reopen")) == 1
               and not late.skipped(), "{}".format(held))

        odd = os.path.join(tree, "tools", "old_\udcc7.py")
        try:
            with open(odd, "w") as fh:
                fh.write("def other():\n    pass\n")
        except (OSError, UnicodeError):
            odd = None          # this file system has no such names
        if odd:
            unnamed = late.refresh().unnamed
            os.remove(odd)
            report("  a file whose name is not valid Unicode is counted, "
                   "not indexed, and stops nothing",
                   unnamed == 1 and len(late.named("reopen")) == 1,
                   "unnamed={}".format(unnamed))
        late.close()

        # The libraries named in the overview: what several files import,
        # without the standard library and the tree's own packages.
        from harness import codetools
        libs = os.path.join(base, "libs")
        for rel, text in {
            "a/A.java": "package com.own.a;\nimport java.util.List;\n"
                        "import com.own.b.B;\nimport jakarta.ws.rs.GET;\n"
                        "import io.quarkus.runtime.Startup;\nclass A {}\n",
            "a/B.java": "package com.own.b;\nimport jakarta.ws.rs.POST;\n"
                        "import io.quarkus.arc.Arc;\n"
                        "import once.only.Thing;\nclass B {}\n",
            "w/a.ts": "import x from '@kit/core/deep';\nimport './b';\n"
                      "export function a() {}\n",
            "w/b.ts": "const y = require(\"@kit/core\");\n"
                      "export function b() {}\n",
            "p/one.py": "import os\nimport flask\nimport two\n"
                        "def one(): pass\n",
            "p/two.py": "from flask import g\nfrom one import one\n"
                        "def two(): pass\n"}.items():
            os.makedirs(os.path.dirname(os.path.join(libs, rel)),
                        exist_ok=True)
            with open(os.path.join(libs, rel), "w", encoding="utf-8") as fh:
                fh.write(text)
        ctx = ToolContext(Sandbox(libs))
        ctx.explore = codetools.Settings(
            index_dir=os.path.join(base, "index-libs"))
        told = next(line for line in codetools.overview(ctx).splitlines()
                    if line.startswith("libraries"))
        for opened in ctx.explore.indexes.values():
            opened.close()
        report("  the overview names the libraries most files import",
               told == "libraries imported most: @kit/core, flask, "
                       "io.quarkus, jakarta.ws.rs", told)

        # A repository inside the tree waits when there is no time for it,
        # and is read at once when a question points into it.
        os.makedirs(os.path.join(tree, "lib", "other", ".git"))
        with open(os.path.join(tree, "lib", "other", "far.py"), "w",
                  encoding="utf-8") as fh:
            fh.write("class Faraway:\n    pass\n")
        spent, codeindex.NESTED_SECONDS = codeindex.NESTED_SECONDS, -1.0
        try:
            both = codeindex.Index(tree, os.path.join(base, "index-nested"))
            first = both.refresh()
            own = len(both.named("Ledger")), len(both.named("Faraway"))
            then = both.refresh(prefix="lib/other")
        finally:
            codeindex.NESTED_SECONDS = spent
        report("  a repository inside the tree is read after the tree's own "
               "files",
               own == (1, 0) and first.waiting == ["lib/other/"]
               and first.nested == {"lib/other/": 1} and first.pending == 1
               and not then.waiting and len(both.named("Faraway")) == 1,
               "own={} waiting={}".format(own, first.waiting))
        both.close()
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_code_tools(base):
    name = "find_definition: every candidate, and a qualified name narrows"
    try:
        tree = make_explore_tree(base)
        store = os.path.join(base, "index-store-tools")
        ctx = explore_ctx(tree, store)
        every = dispatch_tool(ctx, "find_definition", {"name": "save"})
        one = dispatch_tool(ctx, "find_definition",
                            {"name": "MemoryStore.save"})
        report(name, "src/shop/order/OrderStore.java:8: method" in every
               and "src/shop/order/MemoryStore.java:16: method" in every
               and "public void save(Order order) {" in every
               and "MemoryStore.java:16" in one
               and "OrderStore.java:8: method" not in one, _brief(every[:160]))

        mapped = dispatch_tool(ctx, "find_definition", {"name": "findOrder"})
        face = dispatch_tool(ctx, "find_definition", {"name": "OrderStore"})
        report("  Java: interface method to implementation, mapper method "
               "to MyBatis statement, by name",
               "implemented by: src/shop/order/MemoryStore.java:16" in every
               and "declared in interface: src/shop/order/OrderStore.java:8"
               in every
               and "implemented by: src/shop/order/MemoryStore.java:3" in face
               and "MyBatis statement: mapper/OrderMapper.xml:4" in mapped
               and "mapper method: src/shop/db/OrderMapper.java:4" in mapped,
               _brief(mapped[-200:]))

        uses = dispatch_tool(ctx, "find_references", {"name": "save"})
        report("  find_references: code only, grouped by function, labelled "
               "as name matches",
               "    12: store.save(order);" in uses
               and "in Checkout.pay (method, line 10)" in uses
               and "\n    11:" not in uses and "in a comment" not in uses
               and "not type-resolved" in uses, _brief(uses[:300]))

        whole = dispatch_tool(ctx, "code_map", {})
        one_file = dispatch_tool(ctx, "code_map",
                                 {"path": "src/shop/order/MemoryStore.java"})
        small = dispatch_tool(explore_ctx(tree, store, tokens=150),
                              "code_map", {})
        asked = dispatch_tool(ctx, "code_map", {"query": "basket"})
        report("  code_map: a folder, a file, a query, and less depth when "
               "the room is small",
               "MemoryStore.java" in whole and "16-18 method save" in whole
               and "\n  16-18 method save" in one_file
               and "3-21 class MemoryStore (BaseStore, OrderStore)" in one_file
               and "depth 1" in small and "MemoryStore" not in small
               and "web/basket.ts" in asked and "MemoryStore" not in asked,
               _brief(small[:200]))

        library = make_explore_tree(base)
        kept = _tree_files(library)
        ctx.sandbox.register_repo("lib", library, "ro")
        attached = dispatch_tool(ctx, "find_definition",
                                 {"name": "Ledger", "repo": "lib"})
        escaped = dispatch_tool(ctx, "code_map", {"path": "../"})
        plain = ToolContext(Sandbox(tree))
        report("  same sandbox as the file tools; nothing is written into "
               "a tree; off unless switched on",
               "tools/ledger.py:1: class Ledger" in attached
               and _tree_files(library) == kept
               and escaped.startswith("ERROR")
               and "unknown tool" in dispatch_tool(plain, "code_map", {})
               and "code_map" not in {s["name"] for s in get_tool_specs()},
               escaped[:80])

        import re
        tight = dispatch_tool(explore_ctx(tree, store, tokens=100),
                              "code_map", {"depth": 2})
        listed = len(re.findall(r"^  \S+\.\w+: ", tight, re.M))
        left = re.search(r"left out: (\d+) of (\d+) files", tight)
        report("  code_map: every file is either listed or counted as left "
               "out", left is not None
               and listed + int(left.group(1)) == int(left.group(2)),
               _brief(tight[-160:]))

        # The index follows the run's own edits, a second one of the same
        # file included, also where a refresh is too slow to repeat for
        # every call (a large tree; pretended here).
        def audit_line():
            said = dispatch_tool(ctx, "find_definition", {"name": "audit"})
            return said.splitlines()[1].split(":")[1]
        lines = [audit_line()]
        for old, new in (("def audit", "# one\ndef audit"),
                         ("# one", "# one\n# two")):
            dispatch_tool(ctx, "edit_file", {"path": "tools/ledger.py",
                                             "old_string": old,
                                             "new_string": new})
            lines.append(audit_line())
            for index in ctx.explore.indexes.values():
                index.last.seconds = 5.0
        report("  the index follows a second edit of the same file",
               lines == ["10", "11", "12"], "{}".format(lines))

        from harness import codeindex
        with open(os.path.join(tree, "tools", "huge.py"), "w",
                  encoding="utf-8") as fh:
            fh.write("def unseen():\n    pass\n" + "# pad\n" * 200000)
        os.makedirs(os.path.join(tree, "lib", "other", ".git"))
        with open(os.path.join(tree, "lib", "other", "far.py"), "w",
                  encoding="utf-8") as fh:
            fh.write("class Faraway:\n    pass\n")
        spent, codeindex.NESTED_SECONDS = codeindex.NESTED_SECONDS, -1.0
        try:
            fresh = explore_ctx(tree, os.path.join(base, "index-store-far"))
            inner = dispatch_tool(fresh, "code_map", {"path": "lib/other"})
            absent = dispatch_tool(fresh, "find_definition",
                                   {"name": "unseen"})
        finally:
            codeindex.NESTED_SECONDS = spent
        report("  code_map of a repository inside the tree reads it at "
               "once; a name not found comes with the files that have no "
               "outline",
               "class Faraway" in inner and absent.startswith("no definition")
               and "over 1 MB (tools/huge.py)" in absent,
               _brief(inner[:80] + " | " + absent[-90:]))
        for index in list(ctx.explore.indexes.values()) \
                + list(fresh.explore.indexes.values()):
            index.close()
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_explorer_agent(base):
    name = "explorer agent: read-only tools, cited locations checked"
    try:
        from harness import explorer
        tree = make_explore_tree(base)
        store = os.path.join(base, "index-store-agent")
        spec = get_spec("explorer")

        def run(replies, task, turns):
            ctx = ToolContext(Sandbox(tree))
            loop_class = explorer.setup(ctx, spec, index_dir=store)
            with FakeOllama(replies) as fake:
                loop = run.loop = loop_class(
                    fake.provider(), "m", ctx,
                    system_prompt=spec.system_prompt,
                    allowed_tools=list(spec.allowed_tools),
                    completion_policy=spec.completion,
                    max_turns=turns, total_timeout=60, quiet=True)
                result = loop.run(task)
            for index in ctx.explore.indexes.values():
                index.close()
            return fake, result

        answer = ("save is declared in src/shop/order/OrderStore.java:8 and "
                  "written out in `MemoryStore.java:16`. It is also in "
                  "src/shop/order/OrderStore.java:80 and in gone/Nope.java:3.")
        fake, result = run([
            ollama_reply(calls=[("find_definition", {"name": "save"})]),
        ] + [ollama_reply(answer)] * (explorer.MAX_RETURNS + 1),
            "where is save?", 8)
        offered = {t["function"]["name"] for t in fake.requests[0]["tools"]}
        tool_result = fake.requests[1]["messages"][-1]["content"]
        text = result.final_text
        report(name, result.success
               and offered == {"read_file", "list_files", "search_files",
                               "code_map", "find_definition",
                               "find_references"}
               and "MemoryStore.java:16: method" in tool_result,
               "{}".format(sorted(offered)))
        report("  a location that does not exist is marked, the others "
               "are not",
               "OrderStore.java:80 [NOT FOUND: the file has 9 lines]" in text
               and "gone/Nope.java:3 [NOT FOUND: no such file]" in text
               and "OrderStore.java:8 and" in text
               and "`MemoryStore.java:16`. It" in text
               and "2 of 4 cited locations do not exist" in text,
               _brief(text[-160:]))

        cited = os.path.join(base, "cite-tree")
        for rel in ("src/a.py", "web/[id]/+page.ts"):
            os.makedirs(os.path.dirname(os.path.join(cited, rel)),
                        exist_ok=True)
            with open(os.path.join(cited, rel), "w", encoding="utf-8") as fh:
                fh.write("x = 1\n" * 5)
        _text, counts = explorer.verify_citations(
            ToolContext(Sandbox(cited)),
            "저장은 src/a.py:3에서 하고 화면은 web/[id]/+page.ts:2이다. "
            "캐시는 cache.internal:6379에 있고 없는 곳은 src/b.py:1이다.")
        report("  a citation is read with a word of the answer right after "
               "it and with a bracket in its path; a host:port is none",
               counts == {"cited": 3, "missing": 1, "places": ["src/b.py:1"]},
               "{}".format(counts))

        # What a small model does: answers from memory, cites a place that
        # does not exist, and gets it right once told.
        fake, result = run([
            ollama_reply("It is in com/example/Ledger.java:10."),
            ollama_reply(calls=[("find_definition", {"name": "Ledger"})]),
            ollama_reply("It is in tools/ledger.py:900."),
            ollama_reply("It is in tools/ledger.py:1."),
        ], "where is Ledger?", 8)
        told = [r["messages"][-1]["content"] for r in fake.requests]
        report("  an answer given without looking, or citing a place that "
               "does not exist, is sent back",
               result.success and "source files: " in told[0]
               and "have not looked at the code" in told[1]
               and "do not exist: tools/ledger.py:900" in told[3]
               and result.final_text.startswith("It is in tools/ledger.py:1."),
               "{} | {}".format(result.status, _brief(result.final_text)))
        fake, result = run(
            [ollama_reply("It is in com/example/Ledger.java:10.")]
            * (explorer.MAX_RETURNS + 1), "where is Ledger?", 8)
        report("  one that never looks at the code does not count as an "
               "answer", result.status == "ungrounded" and not result.success
               and result.final_text.startswith("(not an answer"),
               "{} | {}".format(result.status, _brief(result.final_text)))

        # Stopping early: one search for a question about every case, then a
        # part of the question left open. Each is asked about once.
        fake, result = run([
            ollama_reply(calls=[("search_files", {"pattern": "save"})]),
            ollama_reply("It is in MemoryStore.java:16."),
            ollama_reply(calls=[("find_references", {"name": "save"})]),
            ollama_reply("It is in MemoryStore.java:16.\n"
                         "**UNCONFIRMED:** what calls it"),
            ollama_reply(calls=[("find_references", {"name": "pay"})]),
            ollama_reply("It is in MemoryStore.java:16.\nUNCONFIRMED: none"),
        ], "find every place that saves an order", 12)
        told = [r["messages"][-1]["content"] for r in fake.requests]
        report("  an answer that stops early is sent back once: searched one "
               "way only, or part of the question left open",
               result.success and result.turns_used == 6
               and "you have searched for `save`." in told[2]
               and "left part of the question open" in told[4],
               "{} | {}".format(result.turns_used, _brief(told[2])))

        # Sent back for more it goes round in circles: the answer it had
        # already given is kept.
        fake, result = run([
            ollama_reply(calls=[("search_files", {"pattern": "save"})]),
            ollama_reply("It is in MemoryStore.java:16.\n"
                         "UNCONFIRMED: what calls it"),
        ] + [ollama_reply(calls=[("search_files", {
            "pattern": ".*", "glob": "**/*Caller*"})])] * 14,
            "where is an order saved?", 16)
        told = fake.requests[-1]["messages"]
        report("  asking for more does not cost the answer already given",
               result.success and "tool_loop_stalled" in result.final_text
               and result.final_text.startswith("It is in MemoryStore.java:16")
               and any("nothing searched: no file here has a path matching"
                       in str(m.get("content")) for m in told),
               "{} | {}".format(result.status, _brief(result.final_text)))
        fake, result = run([
            ollama_reply(calls=[("search_files", {"pattern": "save"})]),
            ollama_reply("It is in MemoryStore.java:16.\n"
                         "UNCONFIRMED: what calls it"),
            {"error": "model unloaded"},
        ], "where is an order saved?", 16)
        report("  nor does a model that fails after that",
               result.success and "provider_error" in result.final_text
               and result.final_text.startswith("It is in MemoryStore.java:16"),
               "{} | {}".format(result.status, _brief(result.final_text)))

        # Told to look again it only says that it did.
        fake, result = run([
            ollama_reply(calls=[("search_files", {"pattern": "Invoice"})]),
            ollama_reply("There is none.\nUNCONFIRMED: other names"),
            ollama_reply("There is none. I also searched for Bill."),
            ollama_reply(calls=[("search_files", {"pattern": "Bill"})]),
            ollama_reply("There is none: no match for Invoice or Bill "
                         "(tools/ledger.py:1 is the nearest)."),
        ], "where are invoices kept?", 12)
        told = [r["messages"][-1]["content"] for r in fake.requests]
        report("  a search it describes without having run it is not "
               "accepted", result.success and result.turns_used == 5
               and "gives no location" in told[2]
               and "called no tool since" in told[3],
               "{} | {}".format(result.turns_used, _brief(told[3])))

        # The layout is drawn before the first request and may have to
        # index the tree for it: that is time of the run too.
        from harness import codetools
        real_overview, limits = codetools.overview, []

        def slow_overview(ctx, room=28):
            limits.append(ctx.deadline)
            time.sleep(0.3)
            return real_overview(ctx, room)
        codetools.overview = slow_overview
        started = time.time()
        try:
            fake, result = run([
                ollama_reply(calls=[("code_map", {})]),
                ollama_reply("It is in tools/ledger.py:1."),
            ], "where is Ledger?", 4)
        finally:
            codetools.overview = real_overview
        report("  the opening layout has a share of the run's time and "
               "what it takes comes off it",
               result.success and limits[0] is not None
               and limits[0] - started <= 60 * explorer.LAYOUT_SHARE + 1
               and run.loop.total_timeout <= 60 - 0.25,
               "limit={} left={}".format(
                   limits[0] and round(limits[0] - started, 1),
                   round(run.loop.total_timeout, 1)))

        fake, result = run([
            ollama_reply(calls=[("code_map", {})]),
            ollama_reply("It is in tools/ledger.py:1."),
        ], "where is Ledger?", 2)
        last = fake.requests[-1]
        report("  the last turn is kept for the answer: no tools, told to "
               "reply",
               result.success and result.tool_events == 1
               and "ledger.py" in json.dumps(last["messages"])
               and not last.get("tools")
               and "out of turns" in last["messages"][-1]["content"]
               and "all 1 cited locations exist" in result.final_text,
               "{}".format(last["messages"][-1]["content"][:60]))
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_explore_look_first(base):
    name = "--explore: a plan made without a look at the code is sent back"
    try:
        from harness import explorer
        from harness.agents import spec_with_options
        tree = make_explore_tree(base)

        def plan(run_name, mode, replies):
            spec = spec_with_options(get_spec("planner"), explore=mode)
            ctx = ToolContext(Sandbox(tree))
            with FakeOllama(replies) as fake:
                loop_class = explorer.setup(
                    ctx, spec, provider=fake.provider(), model="m",
                    loop_options={"quiet": True},
                    run_dir=os.path.join(base, run_name),
                    index_dir=os.path.join(base, "index-" + run_name))
                result = loop_class(
                    fake.provider(), "m", ctx,
                    system_prompt=spec.system_prompt,
                    allowed_tools=list(spec.allowed_tools),
                    completion_policy=spec.completion, max_turns=8,
                    total_timeout=60, quiet=True).run("plan a new store")
            for index in ctx.explore.indexes.values():
                index.close()
            return [r["messages"][-1]["content"]
                    for r in fake.requests], result

        made_up = ollama_reply("FILES TO CHANGE: src/utils/store.py")
        told, result = plan("tools", "tools", [
            made_up, ollama_reply(calls=[("code_map", {})]),
            ollama_reply("FILES TO CHANGE: src/shop/order/MemoryStore.java"),
        ])
        report(name, result.success and result.turns_used == 3
               and "source files: " in told[0]
               and "have not looked at the code" in told[1]
               and result.final_text.endswith("MemoryStore.java"),
               "{} | {}".format(result.status, _brief(told[1])))
        told, result = plan("delegate", "delegate",
                            [made_up] * (explorer.MAX_RETURNS + 1))
        report("  one that is never based on a look does not count",
               result.status == "ungrounded" and not result.success
               and "ask_explorer" in told[1],
               "{} | {}".format(result.status, _brief(result.final_text)))
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_explorer_delegation(base):
    name = "ask_explorer: a conversation of its own, only the answer returns"
    try:
        import _thread
        from harness import explorer
        from harness.agents import spec_with_options
        tree = make_explore_tree(base)
        store = os.path.join(base, "index-store-delegate")
        spec = spec_with_options(get_spec("planner"), explore="delegate")

        def host(run_name, replies, **limits):
            """A planner that may delegate, on a scripted server."""
            run_dir = os.path.join(base, run_name)
            os.makedirs(run_dir)
            ctx = ToolContext(Sandbox(tree))
            fake = FakeOllama(replies)
            fake.__enter__()
            # A client that is stopped hangs up in the middle of a reply;
            # the server's complaint about that is not a test result.
            fake.server.handle_error = lambda request, address: None
            loop_class = explorer.setup(
                ctx, spec, provider=fake.provider(), model="m",
                loop_options={"quiet": True}, run_dir=run_dir,
                index_dir=store)
            loop = loop_class(fake.provider(), "m", ctx,
                              system_prompt=spec.system_prompt,
                              allowed_tools=list(spec.allowed_tools),
                              completion_policy=spec.completion,
                              max_turns=6, quiet=True,
                              checkpoint_path=os.path.join(
                                  run_dir, "checkpoint.json"), **limits)
            return fake, ctx, loop, run_dir

        def done(fake, ctx):
            fake.__exit__()
            for index in ctx.explore.indexes.values():
                index.close()

        def sub_final(run_dir):
            with open(os.path.join(run_dir, "explorer-01", "final.json"),
                      encoding="utf-8") as fh:
                return json.load(fh)

        ask = ollama_reply(calls=[("ask_explorer",
                                   {"question": "where is save written?"})])
        fake, ctx, loop, run_dir = host("delegate-run", [
            ask,
            ollama_reply(calls=[("read_file",
                                 {"path": "src/shop/order/MemoryStore.java"})],
                         prompt=500, output=30),
            ollama_reply("It is in src/shop/order/MemoryStore.java:16.",
                         prompt=900, output=40),
            ollama_reply("Plan: change MemoryStore.save."),
        ])
        try:
            result = loop.run("plan a change to save")
        finally:
            done(fake, ctx)
        returned = [m for m in loop.messages if m.get("role") == "tool"]
        sub_tools = {t["function"]["name"] for t in fake.requests[1]["tools"]}
        own_tools = {t["function"]["name"] for t in fake.requests[0]["tools"]}
        report(name, result.success and len(returned) == 1
               and returned[0]["content"].startswith(
                   "It is in src/shop/order/MemoryStore.java:16.")
               and "all 1 cited locations exist" in returned[0]["content"]
               and "private int count" not in json.dumps(loop.messages)
               and "private int count" in json.dumps(
                   fake.requests[2]["messages"]),
               _brief(returned[0]["content"][:80]) if returned
               else "no tool result")
        report("  one level only, and read-only: the explorer cannot "
               "delegate or write",
               "ask_explorer" in own_tools and "ask_explorer" not in sub_tools
               and not {"write_file", "edit_file", "run_command"} & sub_tools,
               "{}".format(sorted(sub_tools)))
        folder = os.path.join(run_dir, "explorer-01")
        final = sub_final(run_dir)
        report("  its usage is in the run totals; transcript and events are "
               "under the run folder",
               result.usage.get("prompt_tokens") == 120 + 500 + 900 + 120
               and final["status"] == "completed" and final["turns"] == 2
               and final["usage"]["prompt_tokens"] == 1400
               and os.path.isfile(os.path.join(folder, "transcript.json"))
               and os.path.isfile(os.path.join(folder, "events.jsonl")),
               "usage={}".format(result.usage))

        margins = (explorer.RETURN_MARGIN, explorer.MIN_SECONDS)
        explorer.RETURN_MARGIN, explorer.MIN_SECONDS = 0, 0.5

        def slow(request):
            time.sleep(3.5)
            return ollama_reply(calls=[("code_map", {})])
        fake, ctx, loop, run_dir = host("timeout-run", [
            ask, slow, ollama_reply("never read"),
        ], total_timeout=3)
        started = time.time()
        try:
            result = loop.run("plan a change to save")
        finally:
            done(fake, ctx)
            explorer.RETURN_MARGIN, explorer.MIN_SECONDS = margins
        returned = [m for m in loop.messages if m.get("role") == "tool"]
        report("  the asker's time limit also ends the explorer",
               sub_final(run_dir)["status"] == "timeout"
               and returned[0]["content"].startswith(
                   "ERROR: the explorer stopped without an answer (timeout)")
               and result.status == "timeout" and time.time() - started < 20,
               "{} after {:.1f}s".format(result.status,
                                         time.time() - started))

        def stopping(request):
            _thread.interrupt_main()    # the stop signal, mid-exploration
            time.sleep(0.3)
            return ollama_reply("too late")
        fake, ctx, loop, run_dir = host("stopped-run", [
            ask,
            ollama_reply(calls=[("code_map", {})], prompt=700, output=10),
            stopping,
        ])
        stopped = False
        try:
            loop.run("plan a change to save")
        except KeyboardInterrupt:
            stopped = True
        finally:
            done(fake, ctx)
        with open(os.path.join(run_dir, "checkpoint.json"),
                  encoding="utf-8") as fh:
            saved = json.load(fh)
        final = sub_final(run_dir)
        report("  a stop while it explores ends both; what it did is kept",
               stopped and saved["status"] == "interrupted"
               and final["status"] == "interrupted"
               and loop.usage.get("prompt_tokens", 0) >= 120 + 700
               and os.path.isfile(os.path.join(run_dir, "explorer-01",
                                               "transcript.json"))
               and not ctx.explorer.busy,
               "stopped={} parent={} explorer={}".format(
                   stopped, saved["status"], final["status"]))
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def ollama_reply(content="", calls=(), prompt=120, output=20, reason="stop"):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [
            {"function": {"name": name, "arguments": arguments}}
            for name, arguments in calls]
    return {"model": "fake", "message": message, "done": True,
            "done_reason": reason, "prompt_eval_count": prompt,
            "eval_count": output}


class FakeOllama:
    """Scripted stand-in for an Ollama server's /api/chat route. A reply may
    be a callable taking the request, e.g. to report a prompt size."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def answer(self, request):
        system = request["messages"][0].get("content") or ""
        if system.startswith("You compress"):
            return ollama_reply("GOAL: write the report\nNEXT STEPS: finish")
        reply = self.replies.pop(0)
        return reply(request) if callable(reply) else reply

    def __enter__(self):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from unittest import mock
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                request = json.loads(self.rfile.read(length))
                request["_path"] = self.path
                fake.requests.append(request)
                body = json.dumps(fake.answer(request)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = "http://127.0.0.1:{}".format(self.server.server_port)
        self._env = mock.patch.dict(os.environ, {"NO_PROXY": "127.0.0.1"})
        self._env.start()
        return self

    def __exit__(self, *exc):
        self._env.stop()
        self.server.shutdown()
        self.server.server_close()

    def provider(self):
        return build_provider("ollama", base_url=self.url, max_retries=0)


def scenario_ollama_provider(base):
    name = "ollama provider: native route, num_ctx with each request, usage"
    try:
        repo = make_sample_repo(base)
        events = []
        with FakeOllama([
            ollama_reply(calls=[("read_file", {"path": "app.py"})],
                         prompt=300, output=20),
            ollama_reply(calls=[("task_complete", {"summary": "read it"})],
                         prompt=2040, output=20),
        ]) as fake:
            loop = AgentLoop(fake.provider(), "gemma-test",
                             ToolContext(Sandbox(repo)), max_turns=5,
                             total_timeout=60, quiet=True, temperature=0.2,
                             num_ctx=2048, event_sink=events.append)
            result = loop.run("read app.py")
        first, second = fake.requests[0], fake.requests[1]
        sent = (first["_path"] == "/api/chat" and first["stream"] is False
                and first["options"] == {"num_ctx": 2048, "temperature": 0.2}
                and first["tools"][0]["type"] == "function")
        report(name, result.success and sent
               and result.usage.get("prompt_tokens") == 2340
               and result.usage.get("completion_tokens") == 40,
               "status={} options={} usage={}".format(
                   result.status, first.get("options"), result.usage))
        replayed = second["messages"][-2:]
        report("  history goes back in the native shape",
               replayed[0]["tool_calls"][0]["function"]["arguments"]
               == {"path": "app.py"}
               and replayed[1].get("tool_name") == "read_file"
               and "tool_call_id" not in replayed[1])
        warned = [e for e in events if e.get("type") == "context_warning"]
        report("  a prompt that fills num_ctx is reported",
               len(warned) == 1 and "full" in warned[0]["message"],
               "{}".format([e["message"] for e in warned]))
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_num_ctx_compaction(base):
    name = "num_ctx: compaction and tool output follow the context length"
    try:
        from harness.context import estimate_tokens

        def counted(calls):
            def reply(request):
                size = estimate_tokens(json.dumps(
                    [request["messages"], request.get("tools")],
                    ensure_ascii=False))
                return ollama_reply(calls=calls, prompt=size)
            return reply

        def run(**options):
            repo = make_sample_repo(base)
            with open(os.path.join(repo, "notes.md"), "w",
                      encoding="utf-8") as fh:
                fh.write("회의 내용을 정리한 문장입니다.\n" * 200)
            reads = [counted([("read_file", {"path": "notes.md",
                                             "offset": offset})])
                     for offset in (1, 61, 121)]
            with FakeOllama(reads + [counted(
                    [("task_complete", {"summary": "done"})])]) as fake:
                loop = AgentLoop(fake.provider(), "gemma-test",
                                 ToolContext(Sandbox(repo)), max_turns=6,
                                 total_timeout=60, quiet=True, **options)
                result = loop.run("notes.md를 읽고 요약해 주세요")
            return result, loop

        result, loop = run(num_ctx=4096)
        results = [str(m.get("content")) for m in loop.messages
                   if m.get("role") == "tool"]
        report(name, result.success and result.compactions >= 1
               and loop.messages[1]["content"].startswith("notes.md")
               and all(loop.meter.fit_result(r) == r for r in results),
               "status={} compactions={}".format(
                   result.status, result.compactions))
        explicit, _ = run(num_ctx=4096, compact_chars=240000)
        report("  an explicit compact_chars takes precedence",
               explicit.success and explicit.compactions == 0,
               "compactions={}".format(explicit.compactions))
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_text_tool_calls(base):
    name = "tool calls written as reply text are read and run"
    try:
        repo = make_sample_repo(base)
        events = []
        with FakeOllama([
            ollama_reply('먼저 파일을 읽겠습니다.\n```json\n{"name": "read_file", '
                         '"arguments": {"path": "app.py"}}\n```'),
            ollama_reply('<tool_call>{"name": "edit_file", "arguments": '
                         '{"path": "app.py", "old_string": "a - b  # BUG", '
                         '"new_string": "a + b"}}</tool_call>'),
            ollama_reply('```json\n{"name": "format_disk", "arguments": {}}\n```'),
            ollama_reply('```json\n{"name": "read_file", "arguments": '
                         '{"path": "app.py", "offset": "one"}}\n```'),
            ollama_reply("<start_function_call>call:task_complete{summary:"
                         "<escape>fixed add<escape>}<end_function_call>"),
        ]) as fake:
            loop = AgentLoop(fake.provider(), "gemma-test",
                             ToolContext(Sandbox(repo)), max_turns=8,
                             total_timeout=60, quiet=True,
                             event_sink=events.append)
            result = loop.run("fix add()")
        with open(os.path.join(repo, "app.py"), encoding="utf-8") as fh:
            fixed = "a + b" in fh.read()
        recovered = [e for e in events if e.get("type") == "tool_calls_recovered"]
        report(name, result.success and fixed
               and [e["formats"] for e in recovered]
               == [["fenced_json"], ["tag"], ["gemma"]],
               "status={} recovered={}".format(
                   result.status, [e["formats"] for e in recovered]))
        report("  an unknown tool or arguments off the schema stay text",
               result.tool_events == 3,
               "tool_events={}".format(result.tool_events))

        specs = get_tool_specs()
        call_text = ("<function=read_file>\n<parameter=path>\napp.py\n"
                     "</parameter>\n<parameter=limit>\n50\n</parameter>\n"
                     "</function>")
        report("  a call with one tag per parameter is read, one the model "
               "only thinks about is not",
               recover_tool_calls(call_text, specs)[0]
               == [("read_file", {"path": "app.py", "limit": 50})]
               and recover_tool_calls("<think>" + call_text + "</think>ok",
                                      specs)[0] == []
               and split_thinking("<think>" + call_text + "</think>\nok")
               == ("ok", call_text))
        broken = OpenAICompatProvider._parse({"choices": [{"message": {
            "content": None, "tool_calls": [{"id": "b1", "function": {
                "name": "read_file", "arguments": '{"path": "a'}}]}}]})
        report("  arguments that are no JSON go back as JSON",
               broken.tool_calls[0].parse_error and json.loads(
                   broken.raw_assistant_message["tool_calls"][0]["function"][
                       "arguments"]) == {})
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_writer_spec(base):
    name = "writer agent: drafts into the output folder, reviews, then finishes"
    try:
        import contextlib
        import io
        import agent as agent_cli
        from harness import profile as profile_mod
        repo = make_sample_repo(base)
        style = os.path.join(base, "style-guide")
        os.makedirs(os.path.join(style, "references"))
        with open(os.path.join(style, "references", "ko.md"), "w",
                  encoding="utf-8") as fh:
            fh.write("# 한국어\n")
        with open(os.path.join(style, "SKILL.md"), "w", encoding="utf-8") as fh:
            fh.write("---\nname: style\ndescription: 글을 다듬는 기준\n---\n"
                     "# 문체\n\n## 보고서를 쓸 때\n\n"
                     + "- 쉬운 말로 쓴다.\n" * 400
                     + "\n- [한국어](references/ko.md) · 한국어 문장\n")
        argv = ["--workdir", repo, "--agent", "writer", "--provider", "ollama",
                "--model", "gemma-test", "--task", "회의록을 보고서로 써 주세요",
                "--runs-dir", os.path.join(base, "writer-runs"),
                "--policy", "deny", "--retries", "0", "--quiet"]
        with_guide = profile_mod.tomllib is not None
        if with_guide:
            workspace = os.path.join(base, "writer-workspace.toml")
            with open(workspace, "w", encoding="utf-8") as fh:
                fh.write("[repos.style]\npath = '{}'\naccess = \"ro\"\n"
                         "guide = \"SKILL.md\"\n".format(style))
            argv += ["--workspace", workspace]
        with FakeOllama([
            ollama_reply(calls=[("write_file", {"path": "notes.md",
                                                "content": "x"})]),
            ollama_reply(calls=[("write_file", {"path": "output/report.md",
                                                "content": "초안\n"})]),
            ollama_reply(calls=[("task_complete", {"summary": "draft"})]),
            ollama_reply(calls=[("edit_file", {"path": "output/report.md",
                                               "old_string": "초안",
                                               "new_string": "수정본"})]),
            ollama_reply(calls=[("task_complete",
                                 {"summary": "output/report.md 검토 후 수정"})]),
            ollama_reply(calls=[("read_file", {"path": "style/references/ko.md"})]),
            ollama_reply(calls=[("task_complete",
                                 {"summary": "output/report.md 지침 대조"})]),
        ]) as fake:
            sink = io.StringIO()
            with contextlib.redirect_stdout(sink), \
                    contextlib.redirect_stderr(sink):
                code = agent_cli.main(argv + ["--base-url", fake.url])
        with open(os.path.join(repo, "output", "report.md"),
                  encoding="utf-8") as fh:
            written = fh.read()
        offered = sorted(t["function"]["name"] for t in fake.requests[0]["tools"])
        report(name, code == 0 and written == "수정본\n"
               and not os.path.exists(os.path.join(repo, "notes.md"))
               and offered == ["edit_file", "list_files", "read_file",
                               "search_files", "task_complete", "write_file"],
               "exit={} tools={}".format(code, offered))
        gate = fake.requests[3]["messages"][-1]["content"]
        report("  the first task_complete is answered with the review step",
               gate.startswith("REVIEW BEFORE FINISHING")
               and "output/report.md" in gate)
        if with_guide:
            reminder = fake.requests[5]["messages"][-1]["content"]
            report("  finishing with the attached guide unread is refused once",
                   'repo="style"' in gate and reminder.startswith("NOT DONE")
                   and len(fake.requests) == 7,
                   "requests={}".format(len(fake.requests)))
            prompt = fake.requests[0]["messages"][0]["content"]
        else:
            # No TOML reader on this Python: ask the completion rule itself.
            sandbox = Sandbox(repo)
            sandbox.register_repo("style", style, "ro", guide="SKILL.md")
            prompt = sandbox.prompt_section()
            ctx = ToolContext(sandbox)
            ctx.written_paths.append("output/report.md")
            rule = get_spec("writer").completion
            answers = [rule.on_task_complete(ctx) for _ in range(3)]
            report("  finishing with the attached guide unread is refused once",
                   'repo="style"' in answers[0]
                   and answers[1].startswith("NOT DONE") and answers[2] is None)
        report("  the style guide enters the prompt as an outline, not whole",
               "## 보고서를 쓸 때" in prompt and "글을 다듬는 기준" in prompt
               and "references/ko.md" in prompt and "쉬운 말로 쓴다" not in prompt)
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_writer_options(base):
    name = "writer options: guide in the prompt, review by line, draft kept"
    try:
        import contextlib
        import io
        import agent as agent_cli
        from harness.agents import FACT_CHECKS
        from harness.tools import TASK_COMPLETE_SHORT
        repo = make_sample_repo(base)
        guide = os.path.join(base, "guide.md")
        with open(guide, "w", encoding="utf-8") as fh:
            fh.write("---\nlicense: MIT\n---\n# 문체\n- 쉬운 말로 쓴다.\n")
        checks = os.path.join(base, "checks.md")
        with open(checks, "w", encoding="utf-8") as fh:
            fh.write("# 검토\n\n- 표의 합계가 맞는지 본다.\n")
        runs = os.path.join(base, "option-runs")
        argv = ["--workdir", repo, "--agent", "writer", "--provider", "ollama",
                "--model", "gemma-test", "--task", "회의록을 보고서로 써 주세요",
                "--runs-dir", runs, "--run-id", "opt", "--policy", "deny",
                "--retries", "0", "--quiet", "--short-summary",
                "--guide", guide, "--patch-review", "--keep-draft",
                "--review-checks", "facts", "--review-checks", checks]
        draft = "제목\n첫 줄\n둘째 줄\n"
        path = "output/report.md"
        with FakeOllama([
            ollama_reply(calls=[("write_file", {"path": path,
                                                "content": draft})]),
            ollama_reply(calls=[("task_complete", {"summary": "초안"})]),
            ollama_reply(calls=[("write_file", {"path": path,
                                                "content": "다시 씀\n"})]),
            ollama_reply(calls=[("edit_lines", {"path": path, "edits": [
                {"line": 3, "problem": "말투", "text": "바뀌면 안 되는 줄"},
                {"line": 9, "problem": "없는 줄", "text": "x"}]})]),
            # The list as a JSON string and the number as text also arrive.
            ollama_reply(calls=[("edit_lines", {"path": path, "edits": json.dumps(
                [{"line": "2", "problem": "말투", "text": "첫 줄 고침"}])})]),
            ollama_reply(calls=[("task_complete", {"summary": path})]),
        ]) as fake:
            sink = io.StringIO()
            with contextlib.redirect_stdout(sink), \
                    contextlib.redirect_stderr(sink):
                code = agent_cli.main(argv + ["--base-url", fake.url])
        with open(os.path.join(repo, "output", "report.md"),
                  encoding="utf-8") as fh:
            final = fh.read()
        kept = os.path.join(runs, "opt", "draft", "output", "report.md")
        kept_text = ""
        if os.path.isfile(kept):
            with open(kept, encoding="utf-8") as fh:
                kept_text = fh.read()
        report(name, code == 0 and final == "제목\n첫 줄 고침\n둘째 줄\n"
               and kept_text == draft,
               "exit={} final={!r} draft kept={}".format(
                   code, final, kept_text == draft))

        def offered(request):
            return sorted(t["function"]["name"] for t in request["tools"])

        answers = [r["messages"][-1]["content"] for r in fake.requests]
        report("  once the review has begun only single lines can change",
               offered(fake.requests[0]) == [
                   "edit_file", "list_files", "read_file", "search_files",
                   "task_complete", "write_file"]
               and offered(fake.requests[2]) == [
                   "edit_lines", "list_files", "read_file", "search_files",
                   "task_complete"]
               and answers[3].startswith("ERROR")
               and answers[4].startswith("ERROR"),
               "after the gate: {}".format(offered(fake.requests[2])))
        prompt = fake.requests[0]["messages"][0]["content"]
        gate = answers[2]
        report("  the guide is in the prompt whole; the checklist carries "
               "the numbered draft and the added checks",
               "쉬운 말로 쓴다" in prompt and "license" not in prompt
               and "    2: 첫 줄" in gate and FACT_CHECKS[0] in gate
               and "표의 합계가 맞는지 본다." in gate)
        summary_tool = [t["function"] for t in fake.requests[0]["tools"]
                        if t["function"]["name"] == "task_complete"][0]
        report("  a short summary is what task_complete asks for",
               summary_tool["description"]
               == TASK_COMPLETE_SHORT["description"])
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_date_review(base):
    name = "writer --date-review: only a date no source has goes back"
    try:
        import contextlib
        import io
        import agent as agent_cli
        repo = make_sample_repo(base)
        with open(os.path.join(repo, "memo.txt"), "w", encoding="utf-8") as fh:
            fh.write("(한 과장) 정기 점검은 3. 4.(목)로 예약해 둠.\n"
                     "전산실 이전은 2027년 2월 21일 회의에서 정함.\n")
        path = "output/report.md"

        def run(draft, *then):
            shutil.rmtree(os.path.join(repo, "output"), ignore_errors=True)
            with FakeOllama([
                ollama_reply(calls=[("read_file", {"path": "memo.txt"})]),
                ollama_reply(calls=[("write_file", {"path": path,
                                                    "content": draft})]),
                ollama_reply(calls=[("task_complete", {"summary": path})]),
            ] + list(then)) as fake:
                sink = io.StringIO()
                with contextlib.redirect_stdout(sink), \
                        contextlib.redirect_stderr(sink):
                    code = agent_cli.main([
                        "--workdir", repo, "--agent", "writer", "--provider",
                        "ollama", "--model", "gemma-test", "--task",
                        "memo.txt로 보고서를 써 주세요", "--policy", "deny",
                        "--runs-dir", os.path.join(base, "date-runs"),
                        "--retries", "0", "--quiet", "--date-review",
                        "--base-url", fake.url])
            with open(os.path.join(repo, path), encoding="utf-8") as fh:
                return code, fake.requests, fh.read()

        # Another way to write a date and a year the source leaves out are
        # no reason to ask; numbers that only look like a date are none.
        good = ("# 보고\n1. 점검일: 2027. 3. 4.\n"
                "2. 전산실 이전 결정: 2. 21. 회의\n- 비율 4.21, 1/2 이하\n")
        code, sent, _text = run(good)
        report(name, code == 0 and len(sent) == 3, "requests={}".format(
            len(sent)))
        code, sent, text = run(
            good.replace("2. 21. 회의", "2028. 2. 21. 회의"),
            ollama_reply(calls=[("edit_lines", {"path": path, "edits": [
                {"line": 3, "problem": "연도",
                 "text": "2. 전산실 이전 결정: 2027. 2. 21. 회의"}]})]),
            ollama_reply(calls=[("task_complete", {"summary": path})]))
        gate = sent[3]["messages"][-1]["content"]
        report("  the lines are named and corrected by number",
               code == 0 and "2027. 2. 21. 회의" in text
               and "    3: 2. 전산실 이전 결정" in gate
               and "<- 2028. 2. 21." in gate and "점검일" not in gate
               and "edit_file" not in {t["function"]["name"]
                                       for t in sent[3]["tools"]},
               _brief(gate))

        from harness import evidence
        from harness.agents import WriterCompletionPolicy

        def strange(draft, *sources):
            return [dates for _number, _line, dates
                    in evidence.unsourced_dates(draft, list(sources))]
        dotted = "회의일: 2026.12.21"
        report("  a source's date in another notation is that date; a "
               "section number or a version is no date",
               strange("12월 21일 회의\n## 1.1. 개요\n버전은 3.11. 그대로",
                       dotted) == []
               and strange("12월 22일 회의", dotted) == [["12월 22일"]],
               "{}".format(strange("12월 21일 회의\n## 1.1. 개요", dotted)))
        minutes = ("2027. 2. 23.(화) 회의. 초안은 내일까지, 의견은 이번 주 "
                   "금요일까지 낸다.")
        report("  a day the sources name by a word (내일, 이번 주) may be "
               "written out as its date; without the word it may not",
               strange("초안 2. 24.(수), 의견 2. 26.(금)", minutes) == []
               and strange("의견 3. 5.(금)", minutes) == [["3. 5."]]
               and strange("의견 2. 26.(금)", minutes.replace(
                   "내일", "곧").replace("이번 주 ", "")) == [["2. 26."]],
               "{}".format(strange("초안 2. 24.(수), 의견 2. 26.(금)",
                                   minutes)))

        # A run that does not know what it wrote (resumed from an older
        # checkpoint) still has its document checked, and a long source is
        # cut where the limit falls, not dropped.
        ctx = ToolContext(Sandbox(repo))
        ctx.sandbox.restrict_writes("output")
        ctx.read_files = [os.path.join(ctx.sandbox.root, "memo.txt")]
        with open(os.path.join(repo, path), "w", encoding="utf-8") as fh:
            fh.write("# 보고\n이전 결정: 2. 22. 회의\n")
        gate = WriterCompletionPolicy(date_review=True).on_task_complete(ctx)
        long_source = os.path.join(base, "long-source.txt")
        with open(long_source, "w", encoding="utf-8") as fh:
            fh.write("회의는 2026. 12. 21.에 했다.\n" + "가" * 300000)
        ctx.read_files = [long_source]
        cut = []
        kept = evidence.gather(ctx, [], cut)
        report("  the date check does not depend on the list of written "
               "files, and a source longer than the limit is used up to it "
               "and named",
               gate is not None and "<- 2. 22." in gate
               and len(kept) == 1 and kept[0].startswith("회의는 2026. 12. 21.")
               and cut == [long_source],
               "{} | kept={} cut={}".format(_brief(str(gate))[:60],
                                            [len(text) for text in kept],
                                            len(cut)))
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_edit_repeats(base):
    name = "edit_file: a document edit that would repeat a part is refused"
    try:
        root = os.path.join(base, "edit_repeats")
        os.makedirs(root)
        ctx = ToolContext(Sandbox(root))
        text = ("# 회의록\n\n## 1. 개요\n- 장소: 1층\n\n## 2. 계획\n"
                "- 교육: 날짜 미정\n- 검토: 요청 받음\n\n## 3. 예산\n- 없음\n")
        path = os.path.join(root, "a.md")
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)

        def edit(old, new):
            said = dispatch_tool(ctx, "edit_file", {
                "path": "a.md", "old_string": old, "new_string": new})
            with open(path, encoding="utf-8", newline="") as fh:
                return said, fh.read()

        # The section's heading is rewritten along, but not named as
        # replaced; then the same with the whole document; then the end.
        refused = [edit("- 검토: 요청 받음",
                        "## 2. 계획\n- 교육: 날짜 미정\n- 검토: 요청이 있었음"),
                   edit("## 3. 예산\n- 없음",
                        "# 회의록\n\n## 1. 개요\n- 장소: 1층\n## 3. 예산\n- 0원"),
                   edit("- 검토: 요청 받음", "- 검토: 요청이 있었음\n\n## 3. 예산")]
        said, after = edit("- 검토: 요청 받음",
                           "- 검토: 요청이 있었음\n\n## 2-1. 일정\n- 미정")
        report(name, all(result.startswith("ERROR") and "twice" in result
                         and now == text for result, now in refused)
               and said.startswith("edited") and "## 2-1. 일정" in after,
               "{} | {}".format(_brief(refused[0][0][:90]), said[:60]))
        # Two lines that stand in another section are said again here.
        said, after = edit("- 없음",
                           "- 교육: 날짜 미정\n- 검토: 요청이 있었음\n- 없음")
        report("  what stands in another section may be repeated",
               said.startswith("edited")
               and after.count("- 교육: 날짜 미정") == 2, said[:80])
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def scenario_optional_tool(base):
    name = "edit_lines: not offered to, nor run for, an agent with all tools"
    try:
        repo = make_sample_repo(base)
        provider = FakeProvider([
            assistant(tool_calls=[call("edit_lines", {
                "path": "app.py",
                "edits": [{"line": 1, "problem": "x", "text": "broken"}]},
                "o1")]),
            assistant(tool_calls=[call("task_complete", {"summary": "ok"},
                                       "o2")]),
        ])
        ctx = ToolContext(Sandbox(repo))
        spec = get_spec("coding")
        result = AgentLoop(provider, "fake/model", ctx,
                           system_prompt=spec.system_prompt,
                           allowed_tools=spec.allowed_tools,
                           completion_policy=spec.completion,
                           max_turns=3, quiet=True).run("fix")
        answer = provider.chat_calls[1][-1]["content"]
        with open(os.path.join(repo, "app.py"), encoding="utf-8") as fh:
            untouched = fh.read() == APP_BUGGY
        report(name, result.success and untouched
               and "edit_lines" not in provider.tools_offered[0]
               and answer.startswith("ERROR: unknown tool")
               and "edit_lines" not in answer.split("Available tools:")[1],
               answer[:60])
        # An agent whose scope names the tool gets it.
        ctx.extra_tools = {"edit_lines"}
        original = "첫째\r\n둘째\r\n셋째\r\n넷째".encode("cp949")
        target = os.path.join(repo, "legacy.txt")
        with open(target, "wb") as fh:
            fh.write(original)
        out = dispatch_tool(ctx, "edit_lines", {"path": "legacy.txt", "edits": [
            {"line": 2, "problem": "한 줄 추가", "text": "둘째\n새 줄"},
            {"line": 3, "problem": "필요 없음", "text": "''"}]})
        with open(target, "rb") as fh:
            after = fh.read()
        report("  lines are replaced, inserted and removed in the file's "
               "own encoding and line endings",
               out.startswith("changed 2 of 4 lines")
               and after == "첫째\r\n둘째\r\n새 줄\r\n넷째".encode("cp949"),
               out[:40])
        # The numbers have shifted: old ones must not reach the file.
        again = {"path": "legacy.txt", "edits": [
            {"line": 4, "problem": "x", "text": "끝"}]}
        refused = dispatch_tool(ctx, "edit_lines", again)
        dispatch_tool(ctx, "read_file", {"path": "legacy.txt"})
        out = dispatch_tool(ctx, "edit_lines", again)
        report("  after lines were added or removed, further edits wait "
               "for a fresh read",
               refused.startswith("ERROR") and "read_file" in refused
               and out.startswith("changed 1 of 4 lines"), refused[:60])
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


def main():
    base = tempfile.mkdtemp(prefix="harness_selftest_")
    try:
        specs = get_tool_specs()
        names = {s["name"] for s in specs}
        required = {"read_file", "list_files", "search_files", "write_file",
                    "edit_file", "run_command", "git_status", "git_diff",
                    "task_complete"}
        report("tool registry complete ({})".format(", ".join(sorted(names))),
               required <= names)
        scenario_full_cycle(base)
        scenario_sandbox_escape(base)
        scenario_error_recovery_and_caps(base)
        scenario_plain_text_completion(base)
        scenario_analysis_only_fresh(base)
        scenario_analysis_only_tool_then_completed(base)
        scenario_tool_loop_stalled(base)
        scenario_model_fallback(base)
        scenario_compaction(base)
        scenario_checkpoint_resume(base)
        scenario_policy(base)
        scenario_worktree_finalize(base)
        scenario_profile_gate(base)
        scenario_workspace(base)
        scenario_pipeline(base)
        scenario_agent_specs(base)
        scenario_completion_policy(base)
        scenario_chat_session(base)
        scenario_run_index(base)
        scenario_runs_cli(base)
        scenario_ui_validation(base)
        scenario_stop_graceful(base)
        scenario_inbox(base)
        scenario_review_verdict(base)
        scenario_one_reply(base)
        scenario_what_is_shown(base)
        scenario_unfinished_replies(base)
        scenario_resume_rules(base)
        scenario_server_sessions(base)
        scenario_fold_meta_title(base)
        scenario_host_message_validation(base)
        scenario_tool_scope(base)
        scenario_text_preservation(base)
        scenario_resume_dangling_call(base)
        scenario_custom_provider(base)
        scenario_command_timeout(base)
        scenario_search_coverage(base)
        scenario_code_outline(base)
        scenario_code_index(base)
        scenario_code_tools(base)
        scenario_explorer_agent(base)
        scenario_explore_look_first(base)
        scenario_explorer_delegation(base)
        scenario_ollama_provider(base)
        scenario_num_ctx_compaction(base)
        scenario_text_tool_calls(base)
        scenario_writer_spec(base)
        scenario_writer_options(base)
        scenario_date_review(base)
        scenario_edit_repeats(base)
        scenario_optional_tool(base)
    finally:
        shutil.rmtree(base, ignore_errors=True)
    print("")
    print("{}/{} scenarios passed".format(PASS, PASS + FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
