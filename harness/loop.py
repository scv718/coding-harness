"""Agent loop V2: compaction, checkpoint/resume, tool scoping, test gate."""
import json
import os
import re
import subprocess
import sys
import time
import uuid

from .context import ContextMeter, cut_to_tokens, estimate_tokens
from .gitpath import git_path
from .providers import ToolCall
from .runs import _acquire_lock, _release_lock, save_json
from .textcalls import recover_tool_calls
from .tools import (PLATFORM_NAME, execute_tool, get_tool_specs,
                    failed_checks, optional_tools, shorten)

SYSTEM_PROMPT = """You are an autonomous agent working inside a fixed working directory on {platform}.

Rules:
- Inspect state before acting; act with focused, minimal steps.
- Verify your work with the tools available to you.
- Paths are relative to the working directory; escaping it is impossible and will error.
- You cannot ask the human questions. Make reasonable assumptions and proceed.
- When the goal is fully met AND verified, call task_complete with a short summary of what was done.
""".format(platform=PLATFORM_NAME)

DEFAULT_COMPACT_CHARS = 240000
DEFAULT_KEEP_MESSAGES = 12
TOOL_LOOP_STALL_THRESHOLD = 3
STALL_CYCLE = 4             # longest round of calls recognised as a loop
LENGTH_REPLIES = 2          # how often a reply cut at its limit is asked again
SHORT_RESULT = 2000         # characters a tool result keeps when it must shrink

COMPACTED_MARK = "[COMPACTED CONTEXT]"
SUMMARY_FRAME = ("The earlier part of this session was summarized:",
                 "Continue the task from here.")
INSTRUCTION_MARK = "[USER INSTRUCTION] "

INTERRUPTED_CALL_NOTE = ("ERROR: the run was interrupted before this tool call "
                         "finished. Its effect is unknown - inspect the current "
                         "state before retrying.")
TIMEOUT_CALL_NOTE = "ERROR: not executed - the global timeout was reached."
CUT_CALL_NOTE = ("ERROR: not executed - your reply reached its length limit, so "
                 "the arguments of this call are incomplete. Send less at a "
                 "time: write the first part of a long file with write_file "
                 "and add the rest with edit_file, part by part.")
CUT_REPLY = ("Your last reply reached its length limit and is incomplete. "
             "Nothing in it was carried out. Go on in smaller steps: one tool "
             "call per reply, and little text around it.")
CUT_ANSWER = ("Your last reply reached its length limit and its end is missing. "
              "Give the complete answer again, short enough to fit.")
CUT_MARK = "\n\n[This reply was cut off at its length limit; its end is missing.]"
REPEAT_NOTE = ("\n[HARNESS] Same call and same result as before. If nothing "
               "changes, the run is stopped at the next repeat: do something "
               "else, or finish.")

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
            [git_path(), "-C", tool_ctx.sandbox.root, "status",
             "--porcelain"],
            capture_output=True, text=True, timeout=15)
        return [ln for ln in proc.stdout.splitlines() if ln.strip()][:200]
    except Exception:
        return []


def workspace_fingerprint(tool_ctx):
    """Cheap change detector: git status lines plus size/mtime of each path."""
    root = tool_ctx.sandbox.root
    parts = []
    for line in changed_files(tool_ctx):
        path = line[3:].split(" -> ")[-1].strip().strip('"')
        try:
            st = os.stat(os.path.join(root, path))
            parts.append((line, st.st_size, st.st_mtime_ns))
        except OSError:
            parts.append((line, None, None))
    return tuple(parts)


def close_dangling_tool_calls(messages, note):
    """Give every assistant tool call a tool reply.

    A run cut off mid-turn leaves tool calls without results, and the API
    rejects such a transcript on the next request."""
    added = 0
    i = 0
    while i < len(messages):
        calls = (messages[i].get("tool_calls")
                 if messages[i].get("role") == "assistant" else None)
        i += 1
        if not calls:
            continue
        answered = set()
        while i < len(messages) and messages[i].get("role") == "tool":
            answered.add(messages[i].get("tool_call_id"))
            i += 1
        for index, tc in enumerate(calls):
            call_id = tc.get("id") or "call_{}".format(index)
            if call_id in answered:
                continue
            messages.insert(i, {
                "role": "tool", "tool_call_id": call_id,
                "name": (tc.get("function") or {}).get("name") or "",
                "content": note})
            i += 1
            added += 1
    return added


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
                 enable_compaction=True, compact_chars=None,
                 keep_messages=DEFAULT_KEEP_MESSAGES, run_meta=None,
                 event_sink=None, completion_policy=None, inbox_path=None,
                 num_ctx=None, text_tool_calls=True):
        self.provider = provider
        self.model = model
        self.tool_ctx = tool_ctx
        base_prompt = system_prompt or SYSTEM_PROMPT
        profile = getattr(tool_ctx, "profile", None)
        if profile is not None:
            section = profile.prompt_section(tool_ctx.sandbox.root)
            if section:
                base_prompt += section
        base_prompt += tool_ctx.sandbox.prompt_section()
        self.system_prompt = base_prompt
        self.max_turns = int(max_turns)
        self.total_timeout = float(total_timeout) if total_timeout else None
        self.quiet = quiet
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_body = extra_body
        # None = every tool; an empty collection = no tools at all.
        self.allowed_tools = (set(allowed_tools)
                              if allowed_tools is not None else None)
        # Optional tools exist only for an agent whose scope names them.
        tool_ctx.extra_tools = optional_tools(self.allowed_tools)
        # One path, or several that are kept in step.
        if isinstance(checkpoint_path, str):
            checkpoint_path = [checkpoint_path]
        self.checkpoint_paths = list(checkpoint_path or [])
        self.enable_compaction = bool(enable_compaction)
        # With a known context length (num_ctx, in tokens) the loop measures
        # the conversation against that window; an explicit compact_chars
        # still decides when to compact.
        self.num_ctx = int(num_ctx) if num_ctx else None
        self.meter = (ContextMeter(self.num_ctx, max_tokens,
                                   self._specs(self.allowed_tools))
                      if self.num_ctx else None)
        self.compact_by_tokens = self.meter is not None and compact_chars is None
        self.compact_chars = int(compact_chars if compact_chars is not None
                                 else DEFAULT_COMPACT_CHARS)
        self.keep_messages = max(4, int(keep_messages))
        self.text_tool_calls = bool(text_tool_calls)
        self.run_meta = dict(run_meta or {})
        self.event_sink = event_sink
        self.completion_policy = completion_policy
        # Conversation-style agents (planner, reviewer, chat) finish by
        # answering in plain text; task-style agents must call task_complete.
        self.text_completes = bool(
            getattr(completion_policy, "text_completes", False))
        self.inbox_path = inbox_path
        self.injected_instructions = 0
        self.usage = {}
        self.turns_used = 0
        self.tool_events = 0
        self.compactions = 0
        self.messages = []
        self._nudges = 0
        self._cut_replies = 0
        self._recent = []       # [call and result, working tree or None]
        self._ran_command = False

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

    def _allowed_now(self):
        """The tool scope as it stands. A completion policy may change it as
        the work moves on (tools_now), so it is asked before every request
        and again before every call."""
        hook = getattr(self.completion_policy, "tools_now", None)
        if hook is None:
            return self.allowed_tools
        return hook(self.tool_ctx, self.allowed_tools)

    def _specs(self, allowed):
        specs = get_tool_specs(self.tool_ctx)
        if allowed is not None:
            specs = [s for s in specs if s["name"] in allowed]
        return specs

    def _estimate_chars(self, messages):
        total = 0
        for m in messages:
            total += len(str(m.get("content") or ""))
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                total += len(str(fn.get("arguments") or "")) + 40
            total += 24
        return total

    def _chat(self, **kwargs):
        if self.num_ctx:
            kwargs["num_ctx"] = self.num_ctx
        return self.provider.chat(model=self.model,
                                  extra_body=self.extra_body, **kwargs)

    def _window_split(self, messages, limit):
        """Where the kept tail starts when compacting against a token budget:
        at most keep_messages, and never more than half the budget, so the
        tail cannot refill the window by itself. Returns (first, tail_start).

        The task statement is what everything else is judged against, so it
        stays verbatim whenever it fits the budget together with the system
        prompt; the tail then only gets the room that is left."""
        fixed = self.meter.estimate(messages[:2])
        keep_task = len(messages) > 2 and fixed <= limit
        tail_cap = min(limit // 2, limit - fixed) if keep_task else limit // 2
        idx = max(2, len(messages) - self.keep_messages)
        while idx > 2 and messages[idx].get("role") == "tool":
            idx -= 1
        while len(messages) - idx > 2 \
                and self.meter.size(messages[idx:]) > tail_cap:
            step = idx + 1
            while step < len(messages) and messages[step].get("role") == "tool":
                step += 1
            if step >= len(messages):
                break
            idx = step
        return (2 if keep_task else 1), idx

    def maybe_compact(self, messages, force=False):
        """Summarize the older messages when the conversation has outgrown
        its limit, or at once when the server has said that it has."""
        if not self.enable_compaction:
            return False
        if self.compact_by_tokens:
            est, limit, unit = (self.meter.estimate(messages),
                                self.meter.compact_tokens, "tokens")
            if est <= limit and not force:
                return False
            first, idx = self._window_split(messages, limit)
            fewest = 2      # one call and its result can already be large
        else:
            est, unit = self._estimate_chars(messages), "chars"
            if not force and (est <= self.compact_chars or
                              len(messages) < self.keep_messages + 3):
                return False
            # The task stays word for word unless it fills the window itself.
            first = 2 if self._estimate_chars(messages[:2]) \
                <= self.compact_chars // 2 else 1
            keep = min(self.keep_messages, len(messages) // 2) if force \
                else self.keep_messages
            idx = max(2, len(messages) - keep)
            while idx > 2 and messages[idx].get("role") == "tool":
                idx -= 1
            fewest = 2
        old = messages[first:idx]
        tail = messages[idx:]
        if len(old) < fewest or not tail:
            return False
        summary = self._summarize(old)
        if not summary:
            return False
        replacement = [{
            "role": "user",
            "content": "{}\n{}\n\n{}\n\n{}".format(
                COMPACTED_MARK, SUMMARY_FRAME[0], summary, SUMMARY_FRAME[1]),
        }]
        messages[:] = messages[:first] + replacement + tail
        self.compactions += 1
        self.log("  [compact] {} msgs ~{} {} -> summary + {} kept".format(
            len(old), est, unit, len(tail)))
        self._emit({"type": "compaction", "summarized": len(old),
                    "kept": len(tail)})
        return True

    def _summarize(self, old):
        # A summary made earlier is all that is left of what came before it,
        # so it goes in whole, ahead of what is cut to size.
        earlier = ""
        for index, m in enumerate(old[:2]):
            if m.get("role") == "user" and \
                    str(m.get("content")).startswith(COMPACTED_MARK):
                earlier = str(m["content"])[len(COMPACTED_MARK):]
                for line in SUMMARY_FRAME:
                    earlier = earlier.replace(line, "", 1)
                earlier = earlier.strip()
                old = old[:index] + old[index + 1:]
                break
        parts = []
        for m in old:
            role = m.get("role")
            content = str(m.get("content") or "")
            if not content.startswith(INSTRUCTION_MARK):
                content = content[:1200]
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
        full = "\n".join(parts)
        cap = 30000
        if self.compact_by_tokens:
            # The summary request has to fit the same window.
            budget = int(self.meter.compact_tokens * 0.6 / self.meter.ratio)
            earlier = cut_to_tokens(earlier, budget // 2)
            budget -= estimate_tokens(earlier)
            cap = min(cap, len(cut_to_tokens(full, budget)))

        def transcript(cap):
            text = full
            if len(text) > cap:
                head = cap // 3
                text = (text[:head]
                        + "\n[... middle of the transcript omitted ...]\n"
                        + text[len(text) - (cap - head):])
            if earlier:
                text = ("[SUMMARY OF WHAT CAME BEFORE - carry over what "
                        "still matters]\n" + earlier +
                        "\n\n[SINCE THEN]\n" + text)
            return text
        sys_p = ("You compress agent transcripts. Output terse markdown "
                 "with exactly these sections: GOAL, FILES TOUCHED, KEY DECISIONS, "
                 "FACTS AND RULES LEARNED, FAILURES/BLOCKERS, TEST STATUS, "
                 "NEXT STEPS. Under GOAL keep every requirement of the task. "
                 "Under FACTS AND RULES LEARNED keep what was read from files "
                 "and still matters for the rest of the work. Preserve exact "
                 "file paths, command names and error types. No padding.")
        reply = 1600
        for _attempt in range(3):
            try:
                res = self._chat(
                    messages=[{"role": "system", "content": sys_p},
                              {"role": "user",
                               "content": "Transcript to compress:\n\n" +
                                          transcript(cap)}],
                    temperature=0.0, max_tokens=reply)
            except Exception as exc:
                if getattr(exc, "overflow", False):
                    cap //= 2           # the window is smaller than thought
                    continue
                self.log("  [compact] summarizer failed ({}); skipping".format(
                    exc))
                return None
            self._accumulate_usage(res.usage or {})
            text = (res.content or "").strip()
            if text:
                return text
            # Nothing came back; a model that thinks first may have spent
            # the whole reply on that.
            reply, cap = 3200, cap // 2
        self.log("  [compact] WARNING: the model wrote no summary; a list of "
                 "the calls made takes its place")
        self._emit({"type": "context_warning", "turn": self.turns_used,
                    "message": "no summary could be made of the earlier part "
                               "of the conversation; a list of the calls made "
                               "takes its place",
                    "num_ctx": self.num_ctx, "prompt_tokens": None})
        return self._digest(old, earlier)

    def _digest(self, old, earlier=""):
        """What stands in for a summary the model did not write: the
        conversation is over its limit, so the old messages go either way."""
        lines = []
        for m in old:
            if m.get("role") == "user":
                lines.append(str(m.get("content") or "")[:2000])
            for call in m.get("tool_calls") or []:
                fn = call.get("function") or {}
                lines.append("- {}({})".format(
                    fn.get("name"), str(fn.get("arguments"))[:100]))
        wrote = ", ".join(self.tool_ctx.written_paths[-40:])
        note = ("(No summary could be made. This is a list of what was done; "
                "read files again where you need their content.)")
        text = "\n".join(
            [note] + (["Files written: " + wrote] if wrote else []) +
            [line for line in earlier.splitlines() if line != note
             and not line.startswith("Files written: ")][:60] + lines[-40:])
        if self.meter is not None:
            text = cut_to_tokens(text, self.meter.compact_tokens // 4)
        return text[:8000]

    def _make_room(self, messages, attempt):
        """The server refused the conversation as too long. Shorten it and
        say whether another try makes sense."""
        size = self._estimate_chars(messages)
        # The limit in use was too high; compact earlier from now on.
        if self.compact_by_tokens:
            self.meter.compact_tokens = max(256, min(
                self.meter.compact_tokens,
                int(self.meter.estimate(messages) * 0.75)))
        else:
            self.compact_chars = min(self.compact_chars, int(size * 0.75))
        done = attempt == 1 and self.maybe_compact(messages, force=True)
        if not done:
            for m in messages:
                content = m.get("content")
                if m.get("role") == "tool" and isinstance(content, str) \
                        and len(content) > SHORT_RESULT + 200:
                    m["content"] = shorten(content, SHORT_RESULT)
                    done = True
        if done:
            self.log("  [context] the conversation was too long for the "
                     "model; shortened it and trying again")
            self._emit({"type": "context_warning", "turn": self.turns_used,
                        "message": "the server refused the conversation as "
                                   "too long; it was shortened",
                        "num_ctx": self.num_ctx, "prompt_tokens": None})
        return done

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
            _release_lock(lock)
        return messages

    def _is_stalled(self, sig, outcome):
        """How far the run is in a loop: 0, 1 when the last call - or a short
        round of calls, A B A B - has come a second time with the same
        results, 2 once it has come three times and the working tree did not
        change over the last round."""
        recent = self._recent
        recent.append([(sig, hash(outcome)), None])
        del recent[:-STALL_CYCLE * TOOL_LOOP_STALL_THRESHOLD]
        keys = [key for key, _ in recent]
        level = 0
        for size in range(1, STALL_CYCLE + 1):
            rounds = 1
            while keys[-size:] == keys[len(keys) - size * (rounds + 1):
                                       len(keys) - size * rounds]:
                rounds += 1
            if rounds < TOOL_LOOP_STALL_THRESHOLD - 1:
                continue
            if recent[-1][1] is None:
                recent[-1][1] = workspace_fingerprint(self.tool_ctx)
            before = recent[-1 - size][1]
            if rounds >= TOOL_LOOP_STALL_THRESHOLD \
                    and before == recent[-1][1]:
                return 2
            level = 1
        return level

    def _recover_text_calls(self, result, assistant_msg, specs, turn):
        """Turn tool calls the model wrote as reply text into real ones."""
        found, remaining, formats = recover_tool_calls(result.content or "",
                                                       specs)
        if not found:
            return
        calls, stored = [], []
        for name, arguments in found:
            call_id = "text_" + uuid.uuid4().hex[:12]
            calls.append(ToolCall(call_id, name, arguments))
            stored.append({
                "id": call_id, "type": "function",
                "function": {"name": name,
                             "arguments": json.dumps(arguments,
                                                     ensure_ascii=False)}})
        result.tool_calls = calls
        result.content = remaining
        assistant_msg["content"] = remaining
        assistant_msg["tool_calls"] = stored
        names = [name for name, _ in found]
        self.log("  [recover] read {} tool call(s) from the reply text "
                 "({}): {}".format(len(calls), ", ".join(formats),
                                   ", ".join(names)))
        self._emit({"type": "tool_calls_recovered", "turn": turn,
                    "tools": names, "formats": formats})

    def pump_inbox(self, messages):
        """Add queued user messages to the conversation; how many came."""
        queued = self.drain_inbox()
        for text in queued:
            messages.append({"role": "user",
                             "content": INSTRUCTION_MARK + text})
            self.injected_instructions += 1
            self.log("  [inbox] user instruction injected")
            self._emit({"type": "user_instruction", "turn": self.turns_used,
                        "preview": text[:200]})
        return len(queued)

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
        objection = failed_checks(self.tool_ctx, profile.test_commands)
        if objection:
            self.log("  [gate] test gate FAILED; refusing task_complete")
            return objection
        self.log("  [gate] test gate passed ({})".format(
            ", ".join(profile.test_commands)))
        return None

    def write_checkpoint(self, task_text, status, messages):
        if not self.checkpoint_paths:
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
            "read_files": list(self.tool_ctx.read_files),
            "written_paths": list(self.tool_ctx.written_paths),
            "seen_files": self.tool_ctx.seen_files,
            "messages": messages,
        }
        for path in self.checkpoint_paths:
            try:
                save_json(path, state)
            except OSError as exc:
                self.log("  [checkpoint] write failed: {}".format(exc))

    def _turn_begins(self):
        """Called before each request, ahead of choosing its tools."""

    # Hooks for a loop whose agent finishes with a plain reply.
    def _answer_gate(self, content):
        """Why the reply is not accepted as the answer yet, or None."""
        return None

    def _empty_hint(self):
        return ("Your last message was empty. Reply with your final answer "
                "as plain text.")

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
            self.tool_ctx.read_files = list(resume_state.get("read_files")
                                            or [])
            self.tool_ctx.written_paths = list(
                resume_state.get("written_paths") or [])
            self.tool_ctx.seen_files = dict(resume_state.get("seen_files")
                                            or {})
            self.log("[resume] continuing from checkpoint: {} turns used".format(
                self.turns_used))
            if self.turns_used >= self.max_turns:
                # The limit that stopped the earlier run is spent; resuming
                # is asking for as many turns again.
                self.max_turns += self.turns_used
                self.log("[resume] turn limit is now {}".format(
                    self.max_turns))
            closed = close_dangling_tool_calls(messages, INTERRUPTED_CALL_NOTE)
            if closed:
                self.log("[resume] {} tool call(s) had no result; marked as "
                         "interrupted".format(closed))
        else:
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": task_text},
            ]
            task = task_text
            # A new conversation has not seen what an earlier one read.
            self.tool_ctx.seen_files = {}
        self.messages = messages
        self.tool_ctx.meter = self.meter

        self.tool_ctx.deadline = deadline
        self.tool_ctx.task_text = task
        try:
            status, final_text = self._run_turns(task, messages, deadline)
        except KeyboardInterrupt:
            self.write_checkpoint(task, "interrupted", messages)
            raise
        finally:
            self.tool_ctx.deadline = None
        self.write_checkpoint(task, status, messages)
        return RunResult(status=status, final_text=final_text,
                         turns_used=self.turns_used,
                         usage=dict(self.usage),
                         tool_events=self.tool_events,
                         compactions=self.compactions,
                         elapsed_seconds=time.time() - self.started)

    def _run_turns(self, task, messages, deadline):
        status = "error"
        final_text = ""
        refused = 0     # requests in a row the server called too long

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
            self._turn_begins()
            specs = self._specs(self._allowed_now())
            if self.meter is not None:
                self.meter.set_tools(specs)
            self.maybe_compact(messages)
            self.pump_inbox(messages)
            self.turns_used += 1
            turn = self.turns_used
            t_llm = time.time()
            self.log("[turn {}/{}] -> model".format(turn, self.max_turns))
            expected = self.meter.estimate(messages) if self.meter else None
            try:
                result = self._chat(
                    messages=messages, tools=specs,
                    temperature=self.temperature, max_tokens=self.max_tokens)
            except Exception as exc:
                refused += 1
                if getattr(exc, "overflow", False) and refused <= 2 \
                        and self._make_room(messages, refused):
                    self.turns_used -= 1
                    continue
                return "provider_error", "(provider failure: {})".format(exc)
            refused = 0
            llm_ms = (time.time() - t_llm) * 1000.0
            self._accumulate_usage(result.usage)
            model_used = getattr(result, "model_used", None) or self.model
            self.log("[turn {}/{}] <- {} ({} ms)".format(
                turn, self.max_turns, model_used, int(llm_ms)))
            done = {"type": "llm_done", "turn": turn,
                    "model": model_used, "duration_ms": int(llm_ms),
                    "prompt_tokens": result.usage.get("prompt_tokens"),
                    "completion_tokens": result.usage.get("completion_tokens")}
            if getattr(result, "thinking_chars", None) is not None:
                done["thinking_chars"] = result.thinking_chars
            self._emit(done)
            if self.meter is not None:
                for warning in self.meter.observe(
                        expected, result.usage,
                        getattr(result, "finish_reason", None)):
                    self.log("  [context] WARNING: " + warning)
                    self._emit({"type": "context_warning", "turn": turn,
                                "message": warning, "num_ctx": self.num_ctx,
                                "prompt_tokens":
                                    result.usage.get("prompt_tokens")})

            assistant_msg = dict(result.raw_assistant_message)
            assistant_msg.setdefault("role", "assistant")
            if not result.tool_calls and specs and self.text_tool_calls:
                self._recover_text_calls(result, assistant_msg, specs, turn)
            messages.append(assistant_msg)
            self.write_checkpoint(task, "running", messages)

            content = (result.content or "").strip()
            # A reply that ran into its length limit is not a finished one.
            cut_off = getattr(result, "finish_reason", None) == "length"
            if cut_off and not result.tool_calls \
                    and self._cut_replies < LENGTH_REPLIES \
                    and self.turns_used < self.max_turns:
                self._cut_replies += 1
                self.log("  (reply cut off at its length limit; asking again)")
                messages.append({"role": "user", "content":
                                 CUT_ANSWER if self.text_completes
                                 else CUT_REPLY})
                continue
            if not cut_off:
                self._cut_replies = 0
            if not result.tool_calls:
                if content and self.text_completes:
                    objection = self._answer_gate(content)
                    if not objection and self.turns_used < self.max_turns \
                            and self.pump_inbox(messages):
                        continue    # the user added something meanwhile
                    if objection:
                        messages.append({"role": "user", "content": objection})
                        self.log("  (answer sent back: {})".format(
                            objection[:80]))
                        continue
                    status = "completed"
                    final_text = content + (CUT_MARK if cut_off else "")
                    break
                # 도구 없이 완료하려면 content 에 task_complete 명시가 있어야 한다.
                # 그 외에는 파일/도구 변경을 강제하기 위해 리마인더 후 계속 진행.
                wants_complete = bool(re.search(r"\btask_complete\b", content, re.IGNORECASE))
                worked = bool(self.tool_ctx.written_paths) or self._ran_command
                if worked and content and not cut_off and self._nudges >= 2:
                    # Told twice how to finish or go on, it says in words that
                    # it is done. The checks decide, as for task_complete.
                    gate = self._test_gate()
                    self._nudges = 0
                    if gate is not None:
                        messages.append({"role": "user", "content": gate})
                    elif self.turns_used >= self.max_turns \
                            or not self.pump_inbox(messages):
                        self.log("  (finished without task_complete)")
                        return "completed", content
                    continue
                if self._nudges < 4:
                    self._nudges += 1
                    if self.text_completes:
                        hint = self._empty_hint()
                    elif not content:
                        hint = ("Your last message was empty. Either continue using the "
                                "tools to actually modify files, or call the task_complete "
                                "tool with a summary.")
                    elif worked:
                        hint = ("A reply in plain text does not end the run. If the "
                                "task is done and verified, call the task_complete "
                                "tool with a summary. Otherwise go on with the "
                                "tools.")
                    elif wants_complete:
                        hint = ("You wrote 'task_complete' as text, but no files were "
                                "changed and the task_complete tool was not called. Either "
                                "call the task_complete tool, or continue using tools to "
                                "modify files and verify your work.")
                    else:
                        offered = {s["name"] for s in specs}
                        work_tools = "/".join(
                            n for n in ("write_file", "edit_file",
                                        "edit_lines", "run_command")
                            if n in offered)
                        hint = ("You have produced analysis only and no actual file changes. "
                                "If the task is truly done, call the task_complete tool with a "
                                "summary. Otherwise, use the tools ({}) to actually modify "
                                "files and verify your work before finishing.".format(
                                    work_tools))
                    messages.append({"role": "user", "content": hint})
                    self.log("  (no tool calls; nudging tools/task_complete)")
                    continue
                status = "analysis_only"
                final_text = content or "(model produced analysis only, no file changes)"
                break

            self._nudges = 0
            completed_summary = None
            stalled = 0
            counted = set()
            # task_complete speaks for everything else in the same reply, so
            # it is taken last and the checks see the finished work.
            for call in sorted(result.tool_calls,
                               key=lambda c: c.name == "task_complete"):
                left = deadline - time.time() if deadline is not None else None
                if left is not None and left <= 0:
                    status = "timeout"
                    break
                sig = _tool_sig(call)
                call.arguments = _sanitize_tool_args(call.arguments)
                preview_args = str(call.arguments)[:200]
                allowed = self._allowed_now()
                if allowed is not None and call.name not in allowed:
                    # The model can name tools it was never offered; the scope
                    # has to hold at execution time, not only in the tool list.
                    outcome = ("ERROR: tool {!r} is not available to this agent. "
                               "Available tools: {}".format(
                                   call.name,
                                   ", ".join(sorted(allowed)) or "(none)"))
                elif cut_off and call.parse_error:
                    outcome = CUT_CALL_NOTE
                else:
                    self._ran_command = self._ran_command \
                        or call.name == "run_command"
                    outcome = execute_tool(self.tool_ctx, call)
                    if self.meter is not None:
                        outcome = self.meter.fit_result(outcome)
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
                # Repeats within one reply are one attempt, not several.
                repeated = 0
                if (sig, outcome) not in counted:
                    counted.add((sig, outcome))
                    repeated = self._is_stalled(sig, outcome)
                    stalled = max(stalled, repeated)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.name,
                    "content": outcome + (REPEAT_NOTE if repeated == 1 and
                                          call.name != "task_complete"
                                          else ""),
                })
                if call.name == "task_complete" and ok:
                    args = call.arguments if isinstance(call.arguments, dict) else {}
                    completed_summary = str(args.get("summary") or "(no summary given)")
            if status == "timeout":
                close_dangling_tool_calls(messages, TIMEOUT_CALL_NOTE)
                final_text = "(stopped: global timeout exceeded mid-tool)"
                break
            if completed_summary is not None:
                if self.turns_used < self.max_turns \
                        and self.pump_inbox(messages):
                    continue
                status = "completed"
                final_text = completed_summary
                break
            if stalled == 2:
                self.log("  (tool-loop guard: the same calls {} times with no "
                         "change)".format(TOOL_LOOP_STALL_THRESHOLD))
                status = "tool_loop_stalled"
                final_text = ("(stopped: tool-loop stall detected - the same "
                              "tool calls {}x with no state change)".format(
                                  TOOL_LOOP_STALL_THRESHOLD))
                break

        return status, final_text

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
