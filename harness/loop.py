"""Agent loop V2: compaction, checkpoint/resume, tool scoping, test gate."""
import json
import os
import re
import subprocess
import sys
import time

from .runs import _acquire_lock
from .tools import execute_tool, get_tool_specs, run_command_internal

SYSTEM_PROMPT = """You are an autonomous agent working inside a fixed working directory on Windows.

Rules:
- Inspect state before acting; act with focused, minimal steps.
- Verify your work with the tools available to you.
- Paths are relative to the working directory; escaping it is impossible and will error.
- You cannot ask the human questions. Make reasonable assumptions and proceed.
- When the goal is fully met AND verified, call task_complete with a short summary of what was done.
"""

DEFAULT_COMPACT_CHARS = 240000
DEFAULT_KEEP_MESSAGES = 12
TOOL_LOOP_STALL_THRESHOLD = 3

_SANITIZE_ARG_KEYS = frozenset({"path", "query", "pattern", "glob", "dir", "directory",
                                "search", "file_path", "filepath", "target"})


def _sanitize_tool_args(arguments):
    """Strip leading/trailing whitespace/newlines from path-like string args.
    Leave content (file content, code, user text) untouched."""
    if not isinstance(arguments, dict):
        return arguments
    out = {}
    for k, v in arguments.items():
        if k in _SANITIZE_ARG_KEYS and isinstance(v, str):
            out[k] = v.strip()
        else:
            out[k] = v
    return out


def _tool_sig(call):
    """Normalized signature for tool-loop detection: (name, normalized_args_str)."""
    name = getattr(call, "name", "") or ""
    raw_args = getattr(call, "arguments", {}) or {}
    sanitized = _sanitize_tool_args(raw_args)
    try:
        args_str = json.dumps(sanitized, sort_keys=True, ensure_ascii=False)
    except Exception:
        args_str = str(sanitized)
    return (name, args_str)


def changed_files(tool_ctx):
    try:
        proc = subprocess.run(
            ["git", "-C", tool_ctx.sandbox.root, "status", "--porcelain"],
            capture_output=True, text=True, timeout=15)
        return [ln for ln in proc.stdout.splitlines() if ln.strip()][:200]
    except Exception:
        return []


def last_tool_output(messages, marker="exit_code", cap=2500):
    for msg in reversed(messages):
        if msg.get("role") == "tool":
            content = str(msg.get("content") or "")
            if marker in content:
                return content[:cap]
    return ""


class AgentLoop:
    def __init__(self, provider, model, tool_ctx, system_prompt=None,
                 max_turns=40, total_timeout=None, quiet=False,
                 temperature=None, max_tokens=None, extra_body=None,
                 allowed_tools=None, checkpoint_path=None,
                 enable_compaction=True, compact_chars=DEFAULT_COMPACT_CHARS,
                 keep_messages=DEFAULT_KEEP_MESSAGES, run_meta=None,
                 event_sink=None, completion_policy=None, inbox_path=None):
        self.provider = provider
        self.model = model
        self.tool_ctx = tool_ctx
        base_prompt = system_prompt or SYSTEM_PROMPT
        profile = getattr(tool_ctx, "profile", None)
        if profile is not None:
            section = profile.prompt_section(tool_ctx.sandbox.root)
            if section:
                base_prompt += section
        self.system_prompt = base_prompt
        self.max_turns = int(max_turns)
        self.total_timeout = float(total_timeout) if total_timeout else None
        self.quiet = quiet
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_body = extra_body
        self.allowed_tools = set(allowed_tools) if allowed_tools else None
        self.checkpoint_path = checkpoint_path
        self.enable_compaction = bool(enable_compaction)
        self.compact_chars = int(compact_chars)
        self.keep_messages = max(4, int(keep_messages))
        self.run_meta = dict(run_meta or {})
        self.event_sink = event_sink
        self.completion_policy = completion_policy
        self.inbox_path = inbox_path
        self.injected_instructions = 0
        self.usage = {}
        self.turns_used = 0
        self.tool_events = 0
        self.compactions = 0
        self.messages = []
        self._nudges = 0
        self._tool_sigs = []

    def _emit(self, event):
        sink = getattr(self, "event_sink", None)
        if sink is None:
            return
        try:
            sink(event)
        except Exception:
            pass

    def log(self, message):
        if not self.quiet:
            print(message, file=sys.stderr, flush=True)

    def _specs(self):
        specs = get_tool_specs()
        if self.allowed_tools is not None:
            specs = [s for s in specs if s["name"] in self.allowed_tools]
        return specs

    def _estimate_chars(self, messages):
        total = 0
        for m in messages:
            total += len(str(m.get("content") or ""))
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                total += min(len(str(fn.get("arguments") or "")), 4000) + 40
            total += 24
        return total

    def maybe_compact(self, messages):
        if not self.enable_compaction:
            return False
        est = self._estimate_chars(messages)
        if est <= self.compact_chars or len(messages) < self.keep_messages + 3:
            return False
        idx = max(2, len(messages) - self.keep_messages)
        while idx > 2 and messages[idx].get("role") == "tool":
            idx -= 1
        old = messages[1:idx]
        tail = messages[idx:]
        if len(old) < 3 or not tail:
            return False
        summary = self._summarize(old)
        if not summary:
            return False
        replacement = [{
            "role": "user",
            "content": ("[COMPACTED CONTEXT]\nThe earlier part of this session "
                        "was summarized:\n\n" + summary +
                        "\n\nContinue the task from here."),
        }]
        messages[:] = messages[:1] + replacement + tail
        self.compactions += 1
        self.log("  [compact] {} msgs ~{} chars -> summary + {} kept".format(
            len(old), est, len(tail)))
        self._emit({"type": "compaction", "summarized": len(old),
                    "kept": len(tail)})
        return True

    def _summarize(self, old):
        parts = []
        for m in old[-80:]:
            role = m.get("role")
            content = str(m.get("content") or "")[:1200]
            calls = m.get("tool_calls")
            if calls:
                names = ", ".join(
                    "{}({})".format((t.get("function") or {}).get("name"),
                                    str((t.get("function") or {}).get("arguments"))[:150])
                    for t in calls)
                parts.append("[{}] {}".format(role, names))
            elif role == "tool":
                parts.append("[tool_result] " + content[:500])
            else:
                parts.append("[{}] {}".format(role, content))
        transcript = "\n".join(parts)[:30000]
        sys_p = ("You compress coding-agent transcripts. Output terse markdown "
                 "with exactly these sections: GOAL, FILES TOUCHED, KEY DECISIONS, "
                 "FAILURES/BLOCKERS, TEST STATUS, NEXT STEPS. Preserve exact file "
                 "paths, command names and error types. No padding.")
        try:
            res = self.provider.chat(
                model=self.model,
                messages=[{"role": "system", "content": sys_p},
                          {"role": "user",
                           "content": "Transcript to compress:\n\n" + transcript}],
                temperature=0.0, max_tokens=1600, extra_body=self.extra_body)
            text = (res.content or "").strip()
            return text or None
        except Exception as exc:
            self.log("  [compact] summarizer failed ({}); skipping".format(exc))
            return None

    def drain_inbox(self):
        """Consume queued user messages atomically (lock-protected)."""
        path = self.inbox_path
        if not path or not os.path.exists(path):
            return []
        lock = path + ".lock"
        try:
            _acquire_lock(lock, timeout=5.0)
        except (TimeoutError, OSError):
            return []
        messages = []
        try:
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except ValueError:
                        continue
                    text = obj.get("text")
                    if isinstance(text, str) and text.strip():
                        messages.append(text.strip()[:8000])
            if messages:
                tmp = path + ".tmp"
                with open(tmp, "w", encoding="utf-8"):
                    pass
                os.replace(tmp, path)
        finally:
            try:
                os.unlink(lock)
            except OSError:
                pass
        return messages

    def pump_inbox(self, messages):
        for text in self.drain_inbox():
            messages.append({"role": "user",
                             "content": "[USER INSTRUCTION] " + text})
            self.injected_instructions += 1
            self.log("  [inbox] user instruction injected")
            self._emit({"type": "user_instruction", "turn": self.turns_used,
                        "preview": text[:200]})

    def _accumulate_usage(self, usage):
        for key, value in usage.items():
            if isinstance(value, (int, float)):
                self.usage[key] = self.usage.get(key, 0) + value

    def _test_gate(self):
        if self.completion_policy is not None:
            return self.completion_policy.on_task_complete(self.tool_ctx)
        profile = getattr(self.tool_ctx, "profile", None)
        if profile is None or not getattr(profile, "test_commands", None):
            return None
        if not getattr(profile, "enforce_tests", True):
            return None
        outputs = []
        failed = False
        for cmd in profile.test_commands[:4]:
            out = run_command_internal(self.tool_ctx, cmd)
            outputs.append("$ {}\n{}".format(cmd, out))
            first_line = out.splitlines()[0] if out else ""
            if "exit_code: 0" not in first_line:
                failed = True
        if failed:
            self.log("  [gate] test gate FAILED; refusing task_complete")
            return ("TEST GATE FAILED - do NOT call task_complete again until "
                    "these verification commands pass:\n\n" +
                    "\n\n".join(o[:1500] for o in outputs))
        self.log("  [gate] test gate passed ({})".format(
            ", ".join(profile.test_commands)))
        return None

    def write_checkpoint(self, task_text, status, messages):
        path = self.checkpoint_path
        if not path:
            return
        state = {
            "version": 2,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "status": status,
            "task": task_text,
            "meta": dict(self.run_meta,
                         model=self.model,
                         provider=getattr(self.provider, "name", "?")),
            "turns_used": self.turns_used,
            "usage": dict(self.usage),
            "tool_events": self.tool_events,
            "compactions": self.compactions,
            "elapsed_seconds": round(time.time() - getattr(self, "started", time.time()), 1),
            "changed_files": changed_files(self.tool_ctx),
            "last_test_output": last_tool_output(messages),
            "messages": messages,
        }
        try:
            directory = os.path.dirname(path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(state, fh, ensure_ascii=False)
            os.replace(tmp, path)
        except OSError as exc:
            self.log("  [checkpoint] write failed: {}".format(exc))

    def run(self, task_text, resume_state=None):
        self.started = time.time()
        deadline = self.started + self.total_timeout if self.total_timeout else None

        if resume_state:
            messages = list(resume_state.get("messages") or [])
            if not messages:
                raise ValueError("checkpoint has no messages to resume from")
            task = str(resume_state.get("task") or task_text)
            self.turns_used = int(resume_state.get("turns_used") or 0)
            self.usage = dict(resume_state.get("usage") or {})
            self.tool_events = int(resume_state.get("tool_events") or 0)
            self.compactions = int(resume_state.get("compactions") or 0)
            self.log("[resume] continuing from checkpoint: {} turns used".format(
                self.turns_used))
        else:
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": task_text},
            ]
            task = task_text
        self.messages = messages
        specs = self._specs()
        status = "error"
        final_text = ""

        def finish(st, text):
            self.write_checkpoint(task, st, messages)
            return RunResult(status=st, final_text=text,
                             turns_used=self.turns_used,
                             usage=dict(self.usage),
                             tool_events=self.tool_events,
                             compactions=self.compactions,
                             elapsed_seconds=time.time() - self.started)

        while True:
            left = deadline - time.time() if deadline is not None else None
            if left is not None and left <= 0:
                status = "timeout"
                final_text = "(stopped: global timeout exceeded)"
                break
            if self.turns_used >= self.max_turns:
                status = "max_turns"
                final_text = "(stopped: max turns ({}) reached)".format(self.max_turns)
                break
            self.maybe_compact(messages)
            self.pump_inbox(messages)
            self.turns_used += 1
            turn = self.turns_used
            t_llm = time.time()
            self.log("[turn {}/{}] -> model".format(turn, self.max_turns))
            try:
                result = self.provider.chat(
                    model=self.model, messages=messages, tools=specs,
                    temperature=self.temperature, max_tokens=self.max_tokens,
                    extra_body=self.extra_body)
            except KeyboardInterrupt:
                self.write_checkpoint(task, "interrupted", messages)
                raise
            except Exception as exc:
                self.write_checkpoint(task, "provider_error", messages)
                return finish("provider_error",
                              "(provider failure: {})".format(exc))
            llm_ms = (time.time() - t_llm) * 1000.0
            self._accumulate_usage(result.usage)
            model_used = getattr(result, "model_used", None) or self.model
            self.log("[turn {}/{}] <- {} ({} ms)".format(
                turn, self.max_turns, model_used, int(llm_ms)))
            self._emit({"type": "llm_done", "turn": turn,
                        "model": model_used, "duration_ms": int(llm_ms),
                        "prompt_tokens": result.usage.get("prompt_tokens")})

            assistant_msg = dict(result.raw_assistant_message)
            assistant_msg.setdefault("role", "assistant")
            messages.append(assistant_msg)
            self.write_checkpoint(task, "running", messages)

            content = (result.content or "").strip()
            if not result.tool_calls:
                # 도구 없이 완료하려면 content 에 task_complete 명시가 있어야 한다.
                # 그 외에는 파일/도구 변경을 강제하기 위해 리마인더 후 계속 진행.
                wants_complete = bool(re.search(r"\btask_complete\b", content, re.IGNORECASE))
                if self._nudges < 4:
                    self._nudges += 1
                    if not content:
                        hint = ("Your last message was empty. Either continue using the "
                                "tools to actually modify files, or call the task_complete "
                                "tool with a summary.")
                    elif wants_complete:
                        hint = ("You wrote 'task_complete' as text, but no files were "
                                "changed and the task_complete tool was not called. Either "
                                "call the task_complete tool, or continue using tools to "
                                "modify files and verify your work.")
                    else:
                        hint = ("You have produced analysis only and no actual file changes. "
                                "If the task is truly done, call the task_complete tool with a "
                                "summary. Otherwise, use the tools (write_file/edit_file/"
                                "run_command) to actually modify files and verify your work "
                                "before finishing.")
                    messages.append({"role": "user", "content": hint})
                    self.log("  (no tool calls; nudging tools/task_complete)")
                    continue
                status = "analysis_only"
                final_text = content or "(model produced analysis only, no file changes)"
                break

            self._nudges = 0
            completed_summary = None
            for call in result.tool_calls:
                left = deadline - time.time() if deadline is not None else None
                if left is not None and left <= 0:
                    status = "timeout"
                    break
                sig = _tool_sig(call)
                self._tool_sigs.append(sig)
                call.arguments = _sanitize_tool_args(call.arguments)
                preview_args = str(call.arguments)[:200]
                outcome = execute_tool(self.tool_ctx, call)
                self.tool_events += 1
                ok = not outcome.startswith("ERROR")
                self.log("  [{}] {}({}) -> {}".format(
                    turn, call.name, preview_args,
                    "ok" if ok else outcome[:120]))
                self._emit({"type": "tool_done", "turn": turn,
                            "tool": call.name, "ok": ok,
                            "args_preview": str(call.arguments)[:160],
                            "result_chars": len(outcome)})
                if call.name == "task_complete" and ok:
                    gate = self._test_gate()
                    if gate is not None:
                        outcome = gate
                        ok = False
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.name,
                    "content": outcome,
                })
                if call.name == "task_complete" and ok:
                    args = call.arguments if isinstance(call.arguments, dict) else {}
                    completed_summary = str(args.get("summary") or "(no summary given)")
            if status == "timeout":
                final_text = "(stopped: global timeout exceeded mid-tool)"
                break
            if completed_summary is not None:
                status = "completed"
                final_text = completed_summary
                break
            n = len(self._tool_sigs)
            if n >= TOOL_LOOP_STALL_THRESHOLD:
                recent = self._tool_sigs[-TOOL_LOOP_STALL_THRESHOLD:]
                if all(s == recent[0] for s in recent):
                    before = set(changed_files(self.tool_ctx))
                    self.log("  (tool-loop guard: {} identical calls detected)".format(
                        TOOL_LOOP_STALL_THRESHOLD))
                    after = set(changed_files(self.tool_ctx))
                    if before == after:
                        status = "tool_loop_stalled"
                        final_text = ("(stopped: tool-loop stall detected - "
                                      "identical tool call {}x with no state change)".format(
                                          TOOL_LOOP_STALL_THRESHOLD))
                        break

        return finish(status, final_text)


class RunResult:
    def __init__(self, status, final_text, turns_used, usage, tool_events,
                 elapsed_seconds, compactions=0):
        self.status = status
        self.final_text = final_text
        self.turns_used = turns_used
        self.usage = usage
        self.tool_events = tool_events
        self.elapsed_seconds = elapsed_seconds
        self.compactions = compactions

    @property
    def success(self):
        return self.status == "completed"
