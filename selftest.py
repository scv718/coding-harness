#!/usr/bin/env python3
"""Offline self-test: drives the real agent loop and tools with a scripted
fake model against a throwaway git repo. No network, no API key needed."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from harness.loop import AgentLoop
from harness.pipeline import run_pipeline
from harness.policy import CommandPolicy
from harness.profile import Profile
from harness.providers import ChatResult, ProviderError, ToolCall
from harness.router import ModelRouter
from harness.sandbox import Sandbox, SandboxViolation
from harness.tools import ToolContext, dispatch_tool, get_tool_specs
from harness.agents import (AgentSpec, ContextPolicy, InteractiveCompletionPolicy,
                            TaskCompletePolicy, get_spec, register_spec,
                            spec_names)
from harness.chat import run_chat
from harness.runs import append_event, emit_finished, emit_started, fold
from harness import runs as runs_cli
from harness import worktree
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

    def chat(self, *, model, messages, tools=None, temperature=None,
             max_tokens=None, extra_body=None):
        self.chat_calls.append([dict(m) for m in messages])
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
            assistant(content="done"),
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
        truncated = [c for c in contents if "truncated" in c]
        report("  oversized tool output truncated", bool(truncated))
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
                return assistant(content="fallback worked")

        fake = FlakyProvider()
        router = ModelRouter(fake, ["bad/model", "good/model"], log=lambda m: None)
        result = AgentLoop(router, "bad/model", ctx, max_turns=5,
                           total_timeout=60, quiet=True).run("say hi")
        report(name, result.success and fake.models_seen == ["bad/model", "good/model"],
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
        notes = worktree.finalize_success(wt_path, "fixed add()",
                                          do_commit=True, main_repo=repo,
                                          do_merge=True)
        merged = subprocess.run(["git", "-C", repo, "log", "--oneline", "-2"],
                                capture_output=True, text=True).stdout
        with open(os.path.join(repo, "app.py"), encoding="utf-8") as fh:
            main_fixed = "return a + b" in fh.read()
        report("  commit + merge landed on main checkout",
               len(notes) >= 2 and main_fixed and "Merge" in merged,
               "; ".join(notes))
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
        outcome = run_pipeline(provider, role_models, ctx, "fix the bug",
                               max_turns=10, total_timeout=180, quiet=True,
                               review_rounds=1)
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
    name = "ui server: graceful CTRL_BREAK then force path"
    try:
        flags = subprocess.CREATE_NEW_PROCESS_GROUP
        p = subprocess.Popen([sys.executable, "-c",
                              "import time;time.sleep(60)"],
                             creationflags=flags)
        started = time.time()
        stopped = ui_server.stop_process(p, grace=6)
        elapsed = time.time() - started
        report(name, stopped and p.poll() is not None and elapsed < 30,
               "exit={} took={:.1f}s".format(p.returncode, elapsed))

        p2 = subprocess.Popen([sys.executable, "-c",
                               "import time;time.sleep(60)"],
                              creationflags=flags)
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
        return True
    except Exception as exc:
        report(name, False, "exception: {!r}".format(exc))
        return False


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
    name = "plain-text only + nudge exhausted -> analysis_only (鍮꾩꽦怨?"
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
    name = "analysis_only ?댄썑 ?ъ떆?꾨뒗 fresh session?쇰줈 ?쒖옉"
    try:
        repo = make_sample_repo(base)
        sandbox = Sandbox(repo)
        # 1) text-only 5????analysis_only (鍮꾩꽦怨?
        provider = FakeProvider([assistant(content="no changes needed")] * 5)
        loop = AgentLoop(provider, "fake/model", ToolContext(sandbox),
                         max_turns=5, quiet=True)
        r1 = loop.run("implement")
        if r1.success or r1.status != "analysis_only":
            report(name, False, "1李④? analysis_only ?꾨땲?덉쓬: status={}".format(r1.status))
            return False
        # 2) ?ㅼ젣 task_complete ?꾧뎄 ?몄텧 ??completed, ?뺤긽 醫낅즺 (fresh ?몄뀡 ?ш컻 ?쒕굹由ъ삤)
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
    name = "read/edit/task_complete ?꾧뎄 ?ъ슜 ??completed (analysis_only ?꾨떂)"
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
    name = "?숈씪 tool 諛섎났(3?? & 蹂寃??놁쓬 ??TOOL_LOOP_STALLED"
    try:
        repo = make_sample_repo(base)
        sandbox = Sandbox(repo)
        # read_file ?숈씪 ?몄옄 3??諛섎났?섍퀬 ?꾨Т寃껊룄 蹂寃쏀븯吏 ?딆쓬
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
        scenario_fold_meta_title(base)
        scenario_host_message_validation(base)
    finally:
        shutil.rmtree(base, ignore_errors=True)
    print("")
    print("{}/{} scenarios passed".format(PASS, PASS + FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
