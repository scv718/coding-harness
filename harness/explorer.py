"""The explorer: a read-only agent that answers a question about a code base
with conclusions and `path:line` evidence, and the delegation that lets
another agent hand it a question.

A delegated explorer works in a conversation of its own, with its own turn
and token limits. The agent that asked gets the answer and nothing else, so
what the explorer read does not fill the asker's context. Delegation is one
level deep (an explorer cannot delegate) and one at a time.
"""
import copy
import json
import os
import re
import time

from . import fileset, scan
from .agents import DELEGATE_TOOL, EXPLORE_TOOLS, get_spec
from .context import ContextMeter
from .loop import AgentLoop
from .tools import (MAX_READ_BYTES, SKIP_DIRS, ToolContext, ToolFailure,
                    _fallback_encodings, optional_tools)

DEFAULT_TURNS = 12
DEFAULT_TOKENS = 120000
MIN_SECONDS = 20            # less than this left: do not start an explorer
RETURN_MARGIN = 10          # seconds kept for the asker after the answer
LIST_SECONDS = 5.0
LAYOUT_SHARE = 0.25         # of a run's time limit, for the opening layout

# Loop settings an explorer takes over from the run that hosts it.
_PASSED = ("quiet", "temperature", "max_tokens", "num_ctx", "text_tool_calls",
           "extra_body", "enable_compaction", "compact_chars",
           "keep_messages")

WRAP_UP = ("[HARNESS] You are out of {}. No more tools are available. Reply "
           "now with your answer: the conclusion first, then each point "
           "with its path:line, then what you could not confirm.")


# An answer is sent back at most this often before it is taken as it is.
MAX_RETURNS = 3

NOT_LOOKED = ("[HARNESS] Not accepted: you have not looked at the code yet, "
              "so nothing in that answer comes from this code base. Call a "
              "tool now ({}), then answer from what it returns.")
NO_LOCATION = ("[HARNESS] Not accepted yet: the answer gives no location. "
               "Write each point with the path:line you saw in a tool "
               "result, and look it up first if you have not seen it. If "
               "the code has no such thing, say so and say what you searched "
               "for.")
BAD_LOCATION = ("[HARNESS] Not accepted: these locations do not exist: {}. "
                "Find the right ones with the tools, or leave those points "
                "out, then give the whole answer again.")


# Asked at most once each, and only while there are turns left to act on it.
STILL_OPEN = ("[HARNESS] Not finished: you left part of the question open and "
              "have {} turns left. Look it up now - try another name, another "
              "word or another folder than so far - then give the whole "
              "answer again. If it still cannot be found, say what you "
              "searched for.")
ONE_WAY = ("[HARNESS] Not finished: the question asks for every case, and you "
           "have searched for {}. The same thing can be written in other "
           "ways. Search for two or three of them now, then give the "
           "complete list with a path:line for each.")
IDLE = ("[HARNESS] Not accepted: you called no tool since you were asked to "
        "look again, so nothing new was looked up, and a search you describe "
        "without having run it does not count. Your next reply must be a "
        "tool call ({}).")
EARLIER = ("\n\n[the explorer was asked to look further and ended without a "
           "new answer ({}); this is the answer it gave before that]")
ROOM_TO_GO_ON = 4           # turns that must be left to be sent back for more
FEW_SEARCHES = 3
_OPEN = re.compile(r"^[\s>*_#-]*UNCONFIRMED[\s*_]*:[\s*_]*(.*)$",
                   re.IGNORECASE | re.MULTILINE)
_NOTHING_OPEN = re.compile(r"^(?:none|nothing|n/?a|-|\uc5c6\uc74c|"
                           r"\uc5c6\uc2b5\ub2c8\ub2e4)?[\s.*_]*$",
                           re.IGNORECASE)
_EVERY = re.compile(r"\b(?:all|every|each)\b|\ubaa8\ub450|\ubaa8\ub4e0|"
                    r"\uc804\ubd80|\ube60\uc9d0\uc5c6\uc774", re.IGNORECASE)


LAYOUT = ("\n\n[HARNESS] The code base in outline, to choose where to look "
          "and what names to search for (not evidence yet):\n{}")


class LookingLoop(AgentLoop):
    """The loop of an agent that was given the exploration tools. A reply
    that would end the run is sent back while no tool has been used: a small
    model plans a change from its idea of such a project, with files that
    are not there."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._returns = {}      # objection -> times made

    def _looked(self):
        """Whether any tool has returned something about the code."""
        return bool(self.compactions) or any(
            m.get("role") == "tool"
            and not str(m.get("content")).startswith("ERROR")
            for m in self.messages)

    def _tool_names(self):
        return ", ".join(sorted(self._allowed_now() or ()))

    def _answer_gate(self, content):
        if self._looked() or self.turns_used >= self.max_turns \
                or sum(self._returns.values()) >= MAX_RETURNS:
            return None
        return self._send_back("not_looked",
                               NOT_LOOKED.format(self._tool_names()))

    def _send_back(self, kind, text):
        self._returns[kind] = self._returns.get(kind, 0) + 1
        self._emit({"type": "answer_returned", "turn": self.turns_used,
                    "reason": kind})
        return text

    def _mark_ungrounded(self, result):
        """An answer that still comes from no look at the code is none."""
        if result.status == "completed" and self.text_completes \
                and not self._looked():
            result.status = "ungrounded"
            result.final_text = (
                "(not an answer: the model never looked at the code; "
                "what it said follows)\n\n" + result.final_text)
        return result

    def _layout(self):
        """The task's opening: what kind of code base this is. Without it a
        small model starts by guessing the language."""
        if "code_map" not in (self._allowed_now() or ()) \
                or getattr(self.tool_ctx, "explore", None) is None:
            return ""
        try:
            from . import codetools
            text = codetools.overview(self.tool_ctx)
        except Exception as exc:        # only a help; the tools will report
            self.log("  (no layout: {})".format(type(exc).__name__))
            return ""
        return LAYOUT.format(text) if text else ""

    def run(self, task_text, resume_state=None):
        if not resume_state:
            # Drawn before the clock of the run starts, and it may have to
            # index the tree first: it gets a share of the run's time, and
            # what it takes comes off that time.
            began = time.time()
            if self.total_timeout:
                self.tool_ctx.deadline = began \
                    + LAYOUT_SHARE * self.total_timeout
            try:
                task_text += self._layout()
            finally:
                self.tool_ctx.deadline = None
            if self.total_timeout:
                self.total_timeout = max(
                    1.0, self.total_timeout - (time.time() - began))
        return self._mark_ungrounded(
            super().run(task_text, resume_state=resume_state))


class ExplorerLoop(LookingLoop):
    """The loop of an explorer. An answer has to come from the code: one
    given without a look at it, or citing places that do not exist, is sent
    back. The last turn is kept for the answer: when turns, tokens or time
    run low the tools are withdrawn and it is told to reply with what it
    has. Locations cited in the final answer are checked against the files."""

    def __init__(self, *args, token_limit=None, label="", **kwargs):
        super().__init__(*args, **kwargs)
        self.token_limit = int(token_limit) if token_limit else None
        self.label = label
        self.citations = None
        self._ending = None     # what ran out
        self._told = False
        self._last_return = None
        self._earlier = None    # a usable answer that was sent back for more
        # Kept here because compaction takes old messages away.
        self._searches = []     # texts and names looked for, in order
        self._question = ""

    def log(self, message):
        super().log("[{}] {}".format(self.label, message) if self.label
                    else message)

    def _turn_begins(self):
        self._take_note()
        # Decided once per request: a tool offered in a turn still runs in it.
        if self._ending is None:
            spent = (self.usage.get("prompt_tokens", 0)
                     + self.usage.get("completion_tokens", 0))
            deadline = getattr(self.tool_ctx, "deadline", None)
            if self.turns_used >= self.max_turns - 1:
                self._ending = "turns"
            elif self.token_limit and spent >= self.token_limit:
                self._ending = "tokens"
            elif deadline is not None and self.total_timeout and \
                    deadline - time.time() < 0.2 * self.total_timeout:
                self._ending = "time"

    def _allowed_now(self):
        if self._ending:
            return set()
        return super()._allowed_now()

    def _answer_gate(self, content):
        if self._ending or sum(self._returns.values()) >= MAX_RETURNS:
            return None
        if not self._looked():
            kind, text = "not_looked", NOT_LOOKED.format(self._tool_names())
        else:
            _text, counts = verify_citations(self.tool_ctx, content)
            if counts["missing"]:
                kind = "bad_location"
                text = BAD_LOCATION.format(", ".join(counts["places"][:8]))
            elif self._idle(counts["cited"]):
                kind, text = "idle", IDLE.format(self._tool_names())
            elif not counts["cited"] and not self._returns.get("no_location"):
                kind, text = "no_location", NO_LOCATION
            else:
                kind, text = self._more_to_find(content)
                if kind is None:
                    return None
                self._earlier = content
        self._last_return = kind
        return self._send_back(kind, text)

    def _take_note(self):
        """Remember what the messages so far show of the search."""
        for message in self.messages:
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                try:
                    given = json.loads(function.get("arguments") or "{}")
                except (TypeError, ValueError):
                    continue
                key = {"search_files": "pattern", "find_definition": "name",
                       "find_references": "name"}.get(function.get("name"))
                value = given.get(key) if isinstance(given, dict) else None
                if value and str(value) not in self._searches:
                    self._searches.append(str(value))

    def _idle(self, cited):
        """Whether an answer sent back for more looking came again without
        a single tool call. Asked once."""
        if self._returns.get("idle") or self._last_return not in (
                "no_location", "still_open", "one_way") \
                or self._last_return == "no_location" and cited \
                or self.max_turns - self.turns_used < 2:
            return False
        for message in reversed(self.messages):
            if message.get("role") == "tool":
                return False
            if message.get("role") == "user":
                return True
        return False

    def _more_to_find(self, content):
        """An answer that may stand but stops early: (objection, text) the
        first time, (None, None) otherwise."""
        left = self.max_turns - self.turns_used - 1
        if left < ROOM_TO_GO_ON:
            return None, None
        if any(not _NOTHING_OPEN.match(said.strip())
               for said in _OPEN.findall(content)) \
                and not self._returns.get("still_open"):
            return "still_open", STILL_OPEN.format(left)
        if _EVERY.search(self._question) \
                and not self._returns.get("one_way"):
            self._take_note()
            searched = self._searches
            if len(searched) < FEW_SEARCHES:
                return "one_way", ONE_WAY.format(
                    " and ".join("`{}`".format(what[:60])
                                 for what in searched) or "nothing yet")
        return None, None

    def _empty_hint(self):
        if self._ending:
            return super()._empty_hint()
        if self._looked():
            return ("Your last message was empty. Call a tool ({}) to go on, "
                    "or reply with your final answer.".format(
                        self._tool_names()))
        return ("Your last message was empty. Call one of these tools to "
                "look at the code: {}.".format(self._tool_names()))

    def pump_inbox(self, messages):
        queued = super().pump_inbox(messages)
        if self._ending and not self._told:
            self._told = True
            messages.append({"role": "user",
                             "content": WRAP_UP.format(self._ending)})
            self._emit({"type": "explorer_wrap_up", "turn": self.turns_used,
                        "reason": self._ending})
        return queued

    def run(self, task_text, resume_state=None):
        self._question = (str(resume_state.get("task") or task_text)
                          if resume_state else task_text).split("[HARNESS]")[0]
        result = super().run(task_text, resume_state=resume_state)
        if self._earlier and result.status != "completed":
            # Asking for more must not cost the answer that was there,
            # however the run ended after that.
            result.final_text = self._earlier + EARLIER.format(result.status)
            result.status = "completed"
        if result.status in ("completed", "ungrounded"):
            result.final_text, self.citations = verify_citations(
                self.tool_ctx, result.final_text)
            self._emit(dict(self.citations, type="citation_check"))
        return result


class HostLoop(LookingLoop):
    """The loop of an agent that can delegate to an explorer: what the
    explorer spends is added to this run's totals."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        host = getattr(self.tool_ctx, "explorer", None)
        if host is not None:
            host.parent = self


class _EventFile:
    def __init__(self, path):
        self.path = path
        self._fh = None

    def __call__(self, event):
        try:
            if self._fh is None:
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
                self._fh = open(self.path, "a", encoding="utf-8")
            self._fh.write(json.dumps(event, ensure_ascii=False,
                                      default=str) + "\n")
            self._fh.flush()
        except OSError:
            pass

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None


class _ReadSettings:
    """Stands in for the project profile in an explorer's context: only the
    part that decides how files are decoded."""

    test_commands = ()

    def __init__(self, profile):
        self.fallback_encodings = getattr(profile, "fallback_encodings", None)

    def prompt_section(self, root):
        return ""


def _dump(path, data):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2, default=str)
    except OSError:
        pass


class Host:
    """What a run holds to delegate questions to an explorer."""

    def __init__(self, provider, model, loop_options=None, run_dir=None,
                 event_sink=None, max_turns=None, token_limit=None):
        self.provider = provider
        self.model = model
        self.loop_options = {key: value
                             for key, value in (loop_options or {}).items()
                             if key in _PASSED}
        self.run_dir = run_dir
        self.event_sink = event_sink
        self.max_turns = int(max_turns or DEFAULT_TURNS)
        self.token_limit = int(token_limit or DEFAULT_TOKENS)
        self.parent = None      # the asking loop, for the usage totals
        self.count = 0
        self.busy = False

    def _emit(self, event):
        if self.event_sink is not None:
            try:
                self.event_sink(event)
            except Exception:
                pass

    def _context(self, ctx):
        """A context of the explorer's own on the same files. The asker's
        record of what it has read and written stays the asker's."""
        sandbox = copy.copy(ctx.sandbox)
        sandbox.read_repos = set()
        sub = ToolContext(sandbox, max_output_chars=ctx.max_output_chars,
                          default_command_timeout=ctx.default_command_timeout)
        sub.policy = ctx.policy
        sub.profile = _ReadSettings(getattr(ctx, "profile", None))
        sub.tool_overrides = dict(getattr(ctx, "tool_overrides", None) or {})
        # The same index settings, so a tree is not indexed twice.
        sub.explore = getattr(ctx, "explore", None)
        return sub

    def ask(self, ctx, question):
        if not isinstance(question, str) or not question.strip():
            raise ToolFailure("question must be a non-empty string")
        if self.busy:
            raise ToolFailure("an explorer is already running; wait for its "
                              "answer")
        seconds = None
        if getattr(ctx, "deadline", None) is not None:
            seconds = ctx.deadline - time.time() - RETURN_MARGIN
            if seconds < MIN_SECONDS:
                raise ToolFailure("not enough time left in this run to "
                                  "start an explorer; answer from what you "
                                  "have")
        spec = get_spec("explorer")
        self.count += 1
        name = "explorer-{:02d}".format(self.count)
        folder = os.path.join(self.run_dir, name) if self.run_dir else None
        sink = _EventFile(os.path.join(folder, "events.jsonl")) \
            if folder else None
        loop = ExplorerLoop(
            self.provider, self.model, self._context(ctx),
            system_prompt=spec.system_prompt,
            allowed_tools=list(spec.allowed_tools),
            completion_policy=spec.completion,
            max_turns=self.max_turns, total_timeout=seconds,
            event_sink=sink, token_limit=self.token_limit, label=name,
            run_meta={"mode": "single", "agent": "explorer",
                      "workdir": ctx.sandbox.root},
            **self.loop_options)
        self._emit({"type": "explorer_started", "id": name,
                    "question": question.strip()[:300]})
        self.busy = True
        started = time.time()
        status, answer = "interrupted", "(interrupted before finishing)"
        try:
            result = loop.run(question.strip())
            status, answer = result.status, result.final_text
        finally:
            # Also when the run is being stopped: what the explorer spent
            # and said so far is kept.
            self.busy = False
            if self.parent is not None:
                self.parent._accumulate_usage(loop.usage)
            if folder:
                _dump(os.path.join(folder, "transcript.json"), loop.messages)
                _dump(os.path.join(folder, "final.json"), {
                    "status": status, "success": status == "completed",
                    "question": question.strip(),
                    "turns": loop.turns_used,
                    "tool_events": loop.tool_events,
                    "elapsed_seconds": round(time.time() - started, 1),
                    "usage": dict(loop.usage),
                    "citations": loop.citations,
                    "final_text": answer})
            if sink is not None:
                sink.close()
            self._emit({"type": "explorer_done", "id": name, "status": status,
                        "turns": loop.turns_used,
                        "tool_events": loop.tool_events,
                        "duration_ms": int((time.time() - started) * 1000),
                        "prompt_tokens": loop.usage.get("prompt_tokens"),
                        "completion_tokens":
                            loop.usage.get("completion_tokens")})
        if status != "completed":
            raise ToolFailure(
                "the explorer stopped without an answer ({}): {} Ask a "
                "narrower question, or look yourself.".format(
                    status, answer[:300]))
        return answer


def delegate(ctx, question):
    host = getattr(ctx, "explorer", None)
    if host is None:
        raise ToolFailure("delegation is not set up for this run")
    return host.ask(ctx, question)


# ---------------------------------------------------------------- citations

# What follows the line number may be a word of the answer's own language
# written right after it (`a.py:3에서`); only more of a number or name is not.
# A colon in front is a label's (`위치:a.py:3`) unless it ends a host or a
# drive (`host:8080/a.py:3`).
_CITE = re.compile(
    r"(?<![\w/\\.@-])(?<![A-Za-z0-9]:)"
    r"((?:[\w.@+~-]+[/\\])*[\w.@+~-]*\.[A-Za-z]\w{0,9})"
    r"(?::(\d+)(?:\s?[-\u2013~]\s?(\d+))?|#L(\d+)(?:-L?(\d+))?)"
    r"(?![A-Za-z0-9_])")


class _Files:
    """Looks cited paths up in the working directory and the attached
    repositories, the way the file tools would."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.lengths = {}
        self.listings = None

    def _roots(self):
        sandbox = self.ctx.sandbox
        return [sandbox.root] + [entry["root"]
                                 for entry in sandbox.repos.values()]

    def _resolve(self, path, repo=None):
        try:
            full = self.ctx.sandbox.resolve(path, must_exist=True, repo=repo)
        except Exception:
            return None     # missing, or outside what this run may read
        return full if os.path.isfile(full) else None

    def locate(self, path, before=""):
        """The files a cited path stands for. `before` is the text in front
        of the citation: a file name with a character a citation is not
        read with (a bracket, a space) arrives here without its beginning."""
        path = path.replace("\\", "/")
        while path.startswith("./"):
            path = path[2:]
        found = []
        for repo in [None] + sorted(self.ctx.sandbox.repos):
            full = self._resolve(path, repo)
            if full and full not in found:
                found.append(full)
        if found:
            return found
        # Models often cite the tail of a path; accept it where a listed
        # file ends with it.
        if self.listings is None:
            self.listings = []
            for root in self._roots():
                listing = fileset.collect(
                    root, None, SKIP_DIRS, max_files=200000,
                    deadline=time.monotonic() + LIST_SECONDS)
                self.listings.append((root, listing.files))
        low = path.lower()
        before = before.replace("\\", "/").lower()
        for root, files in self.listings:
            for rel, _size, _mtime in files:
                name = rel.lower()
                if name == low or name.endswith("/" + low):
                    found.append(os.path.join(root, rel.replace("/", os.sep)))
                elif before and name.endswith(low):
                    # `[id]/+page.svelte:2` is read as `page.svelte:2`: it
                    # is this file when the text in front completes the name.
                    start = name[:-len(low)].rpartition("/")[2]
                    if start and before.endswith(start):
                        found.append(os.path.join(root,
                                                  rel.replace("/", os.sep)))
        return found

    def has_kind(self, path):
        """Whether any listed file ends like this bare `name.ext`. Where
        none does, `cache.internal:6379` or `Service.save:42` is no file."""
        end = path[path.rfind("."):].lower()
        return any(rel.lower().endswith(end)
                   for _root, files in self.listings or ()
                   for rel, _size, _mtime in files)

    def length(self, full):
        if full not in self.lengths:
            count = 0
            last = b"\n"
            try:
                with open(full, "rb") as fh:
                    while True:
                        chunk = fh.read(1 << 20)
                        if not chunk:
                            break
                        count += chunk.count(b"\n")
                        last = chunk[-1:]
            except OSError:
                count, last = -1, b"\n"
            self.lengths[full] = count + (0 if last == b"\n" else 1)
        return self.lengths[full]

    def shown_length(self, full):
        """The number of lines read_file shows, which is more than length()
        where the file has a form feed or another break `\\n` is not."""
        try:
            if os.path.getsize(full) > MAX_READ_BYTES:
                return self.length(full)
            with open(full, "rb") as fh:
                text, _exact = scan.decode(fh.read(),
                                           _fallback_encodings(self.ctx))
        except OSError:
            return self.length(full)
        return len(text.splitlines()) if text is not None \
            else self.length(full)

    def problem(self, path, first, last, before=""):
        """Why a cited location does not exist, or None when it does."""
        files = self.locate(path, before)
        if not files:
            return "no such file"
        if first < 1:
            return "no line {}".format(first)
        longest = max(self.length(full) for full in files)
        if longest < max(first, last or first):
            longest = max(self.shown_length(full) for full in files)
        if longest < max(first, last or first):
            return "the file has {} lines".format(max(longest, 0))
        return None


def verify_citations(ctx, text):
    """Check every `path:line` (or `path:line-line`, `path#Lline`) in an
    answer against the files. Returns the text with the ones that do not
    exist marked and a closing line, and the counts. Only existence is
    checked, not whether the line says what the answer claims."""
    files = _Files(ctx)
    verdicts = {}
    pieces = []
    position = 0
    for match in _CITE.finditer(text):
        path = match.group(1)
        first = int(match.group(2) or match.group(4))
        last = match.group(3) or match.group(5)
        key = (path, first, last)
        if key not in verdicts:
            problem = files.problem(path, first, int(last) if last else None,
                                    text[max(0, match.start() - 200):
                                         match.start()])
            if problem == "no such file" and "/" not in path \
                    and "\\" not in path and not files.has_kind(path):
                continue        # a host:port, a Class.method:line
            verdicts[key] = problem
        if verdicts[key]:
            end = match.end()
            if text[end:end + 1] == "`":
                end += 1
            pieces.append(text[position:end])
            pieces.append(" [NOT FOUND: {}]".format(verdicts[key]))
            position = end
    pieces.append(text[position:])
    missing = sum(1 for problem in verdicts.values() if problem)
    if not verdicts:
        note = "[citation check: this answer cites no path:line location]"
    elif missing:
        note = ("[citation check: {} of {} cited locations do not exist and "
                "are marked NOT FOUND; treat those points as unverified]"
                .format(missing, len(verdicts)))
    else:
        note = "[citation check: all {} cited locations exist]".format(
            len(verdicts))
    return ("".join(pieces).rstrip() + "\n\n" + note,
            {"cited": len(verdicts), "missing": missing,
             "places": ["{}:{}".format(path, first)
                        for (path, first, _last), problem in verdicts.items()
                        if problem]})


# -------------------------------------------------------------------- setup

def setup(ctx, spec, provider=None, model=None, loop_options=None,
          run_dir=None, event_sink=None, index_dir=None, turns=None,
          tokens=None):
    """Prepare a single-agent run for the exploration tools its spec names
    and return the loop class to run it in.

    A spec gets those tools by definition (the explorer) or through the
    explore run option (agents.spec_with_options). For a spec without them
    nothing is prepared and the loop is the plain AgentLoop."""
    from . import codetools, search
    names = set(spec.allowed_tools or ()) if spec is not None else set()
    delegates = DELEGATE_TOOL in names
    if not delegates and not names & set(EXPLORE_TOOLS):
        return AgentLoop
    options = loop_options or {}
    result_tokens = None
    if options.get("num_ctx"):
        # The share of the window one tool result may take, as the loop
        # itself will cut it.
        result_tokens = ContextMeter(options["num_ctx"],
                                     options.get("max_tokens")).result_tokens
    ctx.explore = codetools.Settings(index_dir=index_dir,
                                     result_tokens=result_tokens)
    # With exploration on, search_files also offers its extra parameters.
    ctx.tool_overrides["search_files"] = search.FULL_SPEC
    ctx.extra_tools = optional_tools(names)
    if delegates:
        ctx.explorer = Host(provider, model, loop_options=options,
                            run_dir=run_dir, event_sink=event_sink,
                            max_turns=turns, token_limit=tokens)
        return HostLoop
    return ExplorerLoop if spec.name == "explorer" else LookingLoop
