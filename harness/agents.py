"""AgentSpec: reusable agent profiles composed over the shared runtime.

The runtime (loop/tools/providers) knows nothing about coding. Everything
domain-specific - prompts, tool scoping, completion rules - lives here.
"""
import os
import re
import shutil
import sys
from dataclasses import dataclass, replace

from . import evidence
from .loop import SYSTEM_PROMPT
from .sandbox import SandboxViolation
from .tools import (PLATFORM_NAME, SHELL_NAME, ToolFailure, UndecodableText,
                    _decode_text, _rel, get_tool_specs, read_file,
                    run_command_internal)


CODING_SYSTEM_PROMPT = """You are a headless software-engineering agent working autonomously inside a fixed working directory on {platform}.

Rules:
- Inspect before you edit: use list_files/search_files/read_file to understand the code.
- Make focused, minimal changes with edit_file or write_file.
- Verify your work by running the project's tests or commands with run_command.
- If verification fails, read the failure output, fix the code, and verify again until it passes.
- Paths are relative to the working directory; escaping it is impossible and will error.
- Shell commands run through {shell}. Destructive commands are blocked by policy.
- You cannot ask the human questions. Make reasonable assumptions and proceed.
- When the goal is fully met AND verified, call task_complete with a short summary of what changed and how it was verified.
""".format(platform=PLATFORM_NAME, shell=SHELL_NAME)

PLANNER_SYSTEM_PROMPT = """You are a senior software planner. Investigate the repository with read-only tools, then reply with an implementation plan ONLY (no code edits). The plan must contain: GOAL RESTATED, FILES TO CHANGE (exact paths), STEP-BY-STEP EDITS, VERIFICATION COMMANDS, RISKS/EDGE CASES. Keep it under 60 lines. Do NOT call task_complete; just answer with the plan text.
"""

REVIEWER_SYSTEM_PROMPT = """You are a strict but pragmatic code reviewer working inside a fixed working directory on {platform}.

Steps:
1. Run git_diff to see what changed. Read surrounding code as needed.
2. Run the project's verification/test commands with run_command.
3. Judge whether the ORIGINAL TASK is fully satisfied without regressions.

Finish your reply with exactly one verdict line:
VERDICT: LGTM            (task done, tests pass)
or
VERDICT: CHANGES_REQUIRED
followed by a numbered list of concrete issues to fix. No other closing text after the verdict block.
""".format(platform=PLATFORM_NAME)

CHAT_SYSTEM_PROMPT = """You are a helpful, concise assistant. Answer directly; you have no tools in this mode."""

_WRITER_PROMPT = """You are a writing agent working autonomously inside a fixed working directory on {platform}. You produce documents, not code.

How to work:
1. Read the task and every source file it names (read_file, list_files, search_files). Use only facts found in the task or in those files; never invent names, numbers, dates or quotes.
2. {guide}
3. Draft: write the document to a file in the output folder with write_file.
{finish}

Rules:
- Write in the language the task asks for; if it does not say, use the language of the task.
- You can write only inside the output folder; everything else is read-only, and there is no shell.
- You cannot ask the human questions. Where the sources leave a gap, leave a clearly marked placeholder instead of guessing.
"""


_WRITER_FINISH = """4. Call task_complete{brief}. The first time, it answers with a review checklist instead of finishing: {review}
5. Call task_complete again with {note}."""

_WRITER_FINISH_DATES = """4. Call task_complete with {note}. When it names lines to check instead of finishing, correct only those lines and call it again; do not write the document again."""


def writer_prompt(short_summary=False, inline_guide=False, patch_review=False,
                  date_review=False):
    """The writer's instructions. The arguments reword the steps that an
    opt-in way of working changes; without any it is WRITER_SYSTEM_PROMPT."""
    against = "the task, the sources and the {}".format(
        "GUIDE" if inline_guide else "style guide")
    if patch_review:
        # The line tool is offered only once the review has begun, so the
        # step does not name it yet.
        review = ("check your draft against {} and correct only the lines "
                  "that need it, the way the checklist describes. Do not "
                  "write the document again.".format(against))
    else:
        review = ("re-read your draft, check it against {}, and fix what you "
                  "find with edit_file.".format(against))
    return _WRITER_PROMPT.format(
        platform=PLATFORM_NAME,
        guide=("Follow the GUIDE section below from the first draft on. It "
               "is complete; there is nothing to open or read for it."
               if inline_guide else
               "If a style guide is attached (see WORKSPACE below), read the "
               "parts of it that apply to this kind of document before you "
               "draft."),
        finish=(_WRITER_FINISH_DATES if date_review else
                _WRITER_FINISH).format(
            brief=" with one short line" if short_summary else "",
            review=review,
            note=("one short line naming the output file" if short_summary
                  else "the output path" if date_review else
                  "the output path and a short note of what the review "
                  "changed")))


WRITER_SYSTEM_PROMPT = writer_prompt()

# For any agent that finishes through task_complete (--short-summary).
SHORT_SUMMARY_RULE = ("- Keep every task_complete summary to one short line; "
                      "do not describe the work in detail.\n")

# A guide placed whole in the system prompt (--guide).
GUIDE_SECTION = ("\n\nGUIDE - given in full below, so there is nothing to "
                 "open or read for it. Follow it in everything you write, "
                 "from the first draft on:\n{guide}")

# The review checklist is put together from these lines, so that each opt-in
# changes only its own line.
GATE_HEAD = ("REVIEW BEFORE FINISHING - the draft exists; check it once "
             "before the task can complete:")
GATE_REREAD = "Re-read it with read_file: {files}"
GATE_DRAFT = "The draft as it stands, with its line numbers:\n{draft}"
GATE_TASK = ("Against the task: every requested item is there, nothing "
             "unrequested was added, and names, numbers and dates match the "
             "sources.")
GATE_FIX = ("Fix what you found with edit_file. If nothing needs fixing, "
            "change nothing.")
GATE_PATCH = ("Correct only the lines that need it, with one edit_lines call "
              "per file: for each line give its number, the problem in a few "
              "words, then the corrected line. Every other line stays as it "
              "is; do not write the document again. If no line needs "
              "correcting, make no edit.")
GATE_CLOSE = ("Then call task_complete again with the output path and what "
              "the review changed.")
GATE_CLOSE_SHORT = ("Then call task_complete again with one short line "
                    "naming the output file.")


def _checklist(items, closing):
    return "\n".join(
        [GATE_HEAD]
        + ["{}. {}".format(number, item)
           for number, item in enumerate(items, 1)]
        + [closing])


REVIEW_GATE = _checklist([GATE_REREAD, GATE_TASK, "{guide}", GATE_FIX],
                         GATE_CLOSE)

GUIDE_STEP = ("Against the style guide, if one is attached: rewrite the "
              "sentences that break its rules.")

GUIDE_STEP_INLINE = ("Against the GUIDE in your instructions: correct the "
                     "sentences that break its rules.")

# Built-in review items (--review-checks facts): what a document written
# from sources most often gets wrong without any single sentence looking odd.
FACT_CHECKS = (
    "Status: what the sources say was asked, instructed, proposed, submitted "
    "or planned is not written as decided or done, and what is open or "
    "estimated stays open or estimated.",
    "Attribution: each name, number, date, condition and status stays with "
    "the item it belongs to in the sources.",
    "Omissions: every main item of the sources that the task covers is in "
    "the document.",
    "Additions: nothing is stated that the sources do not say - no added "
    "causes, purposes, effects, promises or evaluations.",
)

# With --date-review a finished draft goes back only for this.
GATE_DATES = (
    "CHECK BEFORE FINISHING - these lines have a date that no source has:\n"
    "{lines}\n"
    "Look up what the sources say about it and correct the date with "
    "edit_lines, all lines in one call. Change nothing else in the line, and "
    "leave a line alone when its date does follow from the sources. Then "
    "call task_complete again.")

# A draft longer than this is not repeated inside the checklist; the model
# reads it with read_file instead.
PATCH_INLINE_CHARS = 6000

WHOLE_FILE_TOOLS = ("write_file", "edit_file")

GUIDE_STEP_UNREAD = (
    "Against the style guide: you have not opened it yet, only its outline. "
    "Read the parts of {where} that fit this document first - the sections "
    "and files are listed under WORKSPACE, for example {example} - then "
    "rewrite the sentences that break its rules.")

GUIDE_UNREAD = (
    "NOT DONE - the style guide has still not been read, so the draft was "
    "not checked against it. Read the parts of {where} that fit this "
    "document (listed under WORKSPACE, for example {example}), fix the "
    "draft where it breaks the guide's rules, then call task_complete.")


@dataclass(frozen=True)
class ContextPolicy:
    enable_compaction: bool = True
    # None = derive from the model's context length when it is known
    # (num_ctx), otherwise the loop's default.
    compact_chars: int = None
    keep_messages: int = 12


@dataclass(frozen=True)
class ModelPolicy:
    primary: str = ""
    fallbacks: tuple = ()
    temperature: float = None
    num_ctx: int = None                  # context length in tokens

    def chain(self):
        seen = []
        for m in [self.primary] + list(self.fallbacks):
            if m and m not in seen:
                seen.append(m)
        return seen


class TaskCompletePolicy:
    """Coding-style completion: the task_complete tool must be called and,
    when verification commands are configured (explicitly or via the project
    profile), they must pass first."""

    text_completes = False

    def __init__(self, test_commands=None, enforce=True):
        self.test_commands = list(test_commands) if test_commands else None
        self.enforce = enforce

    def on_task_complete(self, tool_ctx):
        commands = self.test_commands
        if commands is None:
            profile = getattr(tool_ctx, "profile", None)
            if profile is None or not getattr(profile, "test_commands", None):
                return None
            if not getattr(profile, "enforce_tests", True):
                return None
            commands = profile.test_commands[:4]
        if not self.enforce:
            return None
        outputs = []
        failed = False
        for cmd in commands[:4]:
            out = run_command_internal(tool_ctx, cmd)
            outputs.append("$ {}\n{}".format(cmd, out))
            first_line = out.splitlines()[0] if out else ""
            if "exit_code: 0" not in first_line:
                failed = True
        if failed:
            return ("TEST GATE FAILED - do NOT call task_complete again until "
                    "these verification commands pass:\n\n" +
                    "\n\n".join(o[:1500] for o in outputs))
        return None


class InteractiveCompletionPolicy:
    """Conversation-style completion: any non-empty assistant reply ends the
    exchange; there is no task_complete handshake."""

    text_completes = True

    def on_task_complete(self, tool_ctx):
        return None


class WriterCompletionPolicy:
    """Writing-style completion: something must have been written, and the
    first task_complete is answered with a review checklist (draft ->
    self-review -> revise) before a later one is accepted."""

    text_completes = False

    def __init__(self, review_rounds=1, short_summary=False,
                 inline_guide=False, patch_review=False, checks=(),
                 draft_dir=None, date_review=False):
        self.review_rounds = int(review_rounds)
        # Opt-ins; with none of them the checklist is REVIEW_GATE as it is.
        self.short_summary = bool(short_summary)  # no note asked for at the end
        self.inline_guide = bool(inline_guide)    # the guide is in the prompt
        self.patch_review = bool(patch_review)    # the review changes lines only
        self.checks = tuple(checks or ())         # further checklist items
        self.draft_dir = draft_dir                # where first drafts are kept
        self.date_review = bool(date_review)  # only dates no source has

    def tools_now(self, tool_ctx, allowed):
        """With patch review the tools follow the phase: the draft is written
        with the whole-file tools, and once the review has begun only single
        lines can change, so a second full draft cannot replace the first."""
        if not (self.patch_review or self.date_review) or allowed is None:
            return allowed
        if getattr(tool_ctx, "review_rounds_done", 0):
            return set(allowed) - set(WHOLE_FILE_TOOLS)
        return set(allowed) - {"edit_lines"}

    def _checklist(self, tool_ctx, written, guide_item):
        draft = (_numbered_drafts(tool_ctx, written)
                 if self.patch_review else None)
        items = [GATE_DRAFT.format(draft=draft) if draft else
                 GATE_REREAD.format(
                     files=", ".join(written)
                     or "the files in the output folder"),
                 GATE_TASK]
        items.extend(self.checks)
        items.append(guide_item)
        items.append(GATE_PATCH if self.patch_review else GATE_FIX)
        return _checklist(items, GATE_CLOSE_SHORT if self.short_summary
                          else GATE_CLOSE)

    def on_task_complete(self, tool_ctx):
        written = list(getattr(tool_ctx, "written_paths", None) or [])
        out_root = tool_ctx.sandbox.write_root
        if not written and not (out_root and _has_files(out_root)):
            return ("NOT DONE - no document has been written yet. Write it "
                    "with write_file, then call task_complete.")
        # A long guide reaches the model as an outline only; a review
        # against rules it never read checks nothing, so reading it is asked
        # for in the checklist and once more if it was skipped.
        unread = tool_ctx.sandbox.unread_guides()
        guide = {}
        if unread:
            guide = {
                "where": ", ".join("repository {!r}".format(name)
                                   for name, _ in unread),
                "example": 'read_file(path="{}", repo="{}")'.format(
                    unread[0][1], unread[0][0]),
            }
        done = getattr(tool_ctx, "review_rounds_done", 0)
        if done < self.review_rounds:
            if self.draft_dir and not done:
                _keep_drafts(tool_ctx, written, self.draft_dir)
            tool_ctx.review_rounds_done = done + 1
            if not self.date_review:
                return self._checklist(
                    tool_ctx, written,
                    GUIDE_STEP_UNREAD.format(**guide) if unread
                    else GUIDE_STEP_INLINE if self.inline_guide
                    else GUIDE_STEP)
            lines = _strange_dates(tool_ctx, written)
            if lines:
                return GATE_DATES.format(lines=lines)
        if unread and not getattr(tool_ctx, "guide_reminded", False):
            tool_ctx.guide_reminded = True
            return GUIDE_UNREAD.format(**guide)
        return None


def _has_files(root):
    for _, _, names in os.walk(root):
        if names:
            return True
    return False


def _numbered_drafts(tool_ctx, written):
    """The written files as read_file shows them, for a checklist that asks
    for corrections by line number. None when there is nothing to show or it
    is too long to repeat; the model then reads the files itself."""
    views = []
    for path in written:
        try:
            views.append(read_file(tool_ctx, path))
        except (ToolFailure, SandboxViolation):
            return None
    text = "\n".join(views)
    if not views or len(text) > PATCH_INLINE_CHARS or "[...more lines" in text:
        return None
    return text


def _strange_dates(tool_ctx, written):
    """The lines of the written files with a date no source has, or ""."""
    out_root = tool_ctx.sandbox.write_root
    if not written and out_root:
        # The run does not know what it wrote (a document made by a
        # command, a checkpoint without the list): what the folder holds.
        written = [os.path.relpath(os.path.join(folder, name),
                                   tool_ctx.sandbox.root).replace(os.sep, "/")
                   for folder, _, names in os.walk(out_root)
                   for name in sorted(names)]
    missed = []
    sources = evidence.gather(tool_ctx, written, missed)
    if not sources:
        return ""
    shown = []
    for path in written:
        try:
            read_file(tool_ctx, path)       # its line numbers are now known
            with open(os.path.join(tool_ctx.sandbox.root, path), "rb") as fh:
                # Decoded as read_file does: a document kept in another
                # encoding is checked as well.
                draft = _decode_text(fh.read(), tool_ctx)[0]
            found = evidence.unsourced_dates(draft, sources)
        except (OSError, UnicodeError, ToolFailure, SandboxViolation,
                UndecodableText):
            continue
        if found:
            shown.append("[{}]".format(path))
            shown.extend("{:>5}: {}   <- {}".format(
                number, line.strip(), ", ".join(dates))
                for number, line, dates in found)
    if shown and missed:
        shown.append("[not compared to its end: {}. A date that stands only "
                     "there is not known here; read that part before "
                     "changing such a line.]".format(
                         ", ".join(_rel(tool_ctx, path) for path in missed)))
    return "\n".join(shown)


def _keep_drafts(tool_ctx, written, draft_dir):
    """Copy the files as first written to draft_dir/<path>, so the draft and
    the reviewed text of one run can be compared. A copy that is already
    there stays: a resumed run reviews again, and what it would save then is
    no longer the first draft."""
    root = tool_ctx.sandbox.root
    paths = list(written)
    out_root = tool_ctx.sandbox.write_root
    if not paths and out_root:
        for folder, _, names in os.walk(out_root):
            paths.extend(os.path.relpath(os.path.join(folder, name), root)
                         for name in sorted(names))
    for path in paths:
        source = os.path.join(root, path)
        target = os.path.join(draft_dir, path)
        if os.path.isabs(path) or path.startswith("..") \
                or not os.path.isfile(source) or os.path.exists(target):
            continue
        try:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copyfile(source, target)
        except OSError as exc:
            # The run itself is not at stake, but a missing draft must not
            # look like a draft that was never written.
            print("[warn] draft of {} not kept: {}".format(path, exc),
                  file=sys.stderr)


@dataclass(frozen=True)
class AgentSpec:
    name: str
    description: str = ""
    system_prompt: str = ""
    allowed_tools: tuple = None          # None = all tools, () = no tools
    completion: object = None            # policy with on_task_complete(tool_ctx)
    context: ContextPolicy = ContextPolicy()
    model_policy: ModelPolicy = ModelPolicy()
    max_turns: int = 40
    output_dir: str = None               # file writes only below this folder


EXPLORER_SYSTEM_PROMPT = """You are a code explorer working read-only inside a fixed working directory on {platform}. You answer one question about the code. You never change files or run commands.

You know nothing about this code base beforehand. Your first reply must be a tool call, and you may name only files, classes and functions that a tool result has shown you.

How to work:
1. Start wide and cheap: code_map for the layout of a folder or file, find_definition for a name you know, search_files for text. Read a file (read_file with a line range) only once you know where to look.
2. find_definition and find_references match names; they do not resolve types. Confirm what matters by reading the lines.
3. When the question asks for every place or every case, one search is not enough: the same thing is usually written in more than one way (an annotation, a library call, a base class, a configuration entry). Search for each way you can think of.
4. An interface, a caller or a setting is a step on the way, not the answer, when the question asks what does the work: follow it to the code that does.
5. Stop as soon as the question is answered. Do not read whole large files.

Reply in plain text:
- The conclusion first, in a few sentences.
- Then the evidence as a short list, every point with its location written as path:line (for example src/app/service.py:42). Cite only lines you have seen in a tool result.
- Last, only if part of the question stays open: a line that starts with UNCONFIRMED: and says what.
Do NOT call task_complete; just reply with the answer.
""".format(platform=PLATFORM_NAME)

# The code exploration tools, and the one that hands a question to an
# explorer. Optional tools: an agent has them only when its scope names them.
EXPLORE_TOOLS = ("code_map", "find_definition", "find_references")
DELEGATE_TOOL = "ask_explorer"
EXPLORE_MODES = ("tools", "delegate", "both")

BUILTIN_SPECS = {
    "coding": AgentSpec(
        name="coding",
        description="Full coding agent: inspect, edit, verify, finish.",
        system_prompt=CODING_SYSTEM_PROMPT,
        allowed_tools=None,
        completion=TaskCompletePolicy(),
    ),
    "implementer": AgentSpec(
        name="implementer",
        description="Pipeline implementation phase (same capabilities as coding).",
        system_prompt=CODING_SYSTEM_PROMPT,
        allowed_tools=None,
        completion=TaskCompletePolicy(),
    ),
    "planner": AgentSpec(
        name="planner",
        description="Read-only investigation producing an implementation plan.",
        system_prompt=PLANNER_SYSTEM_PROMPT,
        allowed_tools=("read_file", "list_files", "search_files"),
        completion=InteractiveCompletionPolicy(),
        max_turns=15,
    ),
    "reviewer": AgentSpec(
        name="reviewer",
        description="Read-only review with test execution; emits a verdict.",
        system_prompt=REVIEWER_SYSTEM_PROMPT,
        allowed_tools=("read_file", "list_files", "search_files",
                       "git_status", "git_diff", "run_command"),
        completion=InteractiveCompletionPolicy(),
    ),
    "chat": AgentSpec(
        name="chat",
        description="Plain conversation; no tools, no completion handshake.",
        system_prompt=CHAT_SYSTEM_PROMPT,
        allowed_tools=(),
        completion=InteractiveCompletionPolicy(),
    ),
    "writer": AgentSpec(
        name="writer",
        description="Document writing: read sources, draft into the output "
                    "folder, self-review, revise. No shell.",
        system_prompt=WRITER_SYSTEM_PROMPT,
        allowed_tools=("read_file", "list_files", "search_files",
                       "write_file", "edit_file", "task_complete"),
        completion=WriterCompletionPolicy(),
        max_turns=30,
        output_dir="output",
    ),
    "explorer": AgentSpec(
        name="explorer",
        description="Read-only code exploration: search, code map, "
                    "definitions and references; answers with path:line "
                    "evidence.",
        system_prompt=EXPLORER_SYSTEM_PROMPT,
        allowed_tools=("read_file", "list_files", "search_files")
        + EXPLORE_TOOLS,
        completion=InteractiveCompletionPolicy(),
        max_turns=20,
    ),
}

EXTRA_SPECS = {}


def register_spec(spec):
    EXTRA_SPECS[spec.name] = spec


def get_spec(name):
    if name in BUILTIN_SPECS:
        return BUILTIN_SPECS[name]
    if name in EXTRA_SPECS:
        return EXTRA_SPECS[name]
    raise KeyError("unknown agent spec {!r}; available: {}".format(
        name, ", ".join(sorted(spec_names()))))


def spec_names():
    names = set(BUILTIN_SPECS) | set(EXTRA_SPECS)
    return sorted(names)


def reviews_drafts(spec):
    """True for a writing agent: one that finishes through the draft-review
    handshake, whatever it is called."""
    return isinstance(spec.completion, WriterCompletionPolicy)


def spec_with_options(spec, short_summary=False, guide=None,
                      patch_review=False, checks=(), draft_dir=None,
                      date_review=False, explore=None):
    """The spec with opt-in behaviour switched on for one run; the spec
    itself when nothing is asked for.

    short_summary and guide (a guide text that goes whole into the prompt)
    fit any agent. patch_review, checks, draft_dir and date_review (which
    takes the place of the review the first two change) belong to the review
    step of a writing agent. explore ("tools", "delegate" or "both") adds the
    code exploration tools, the tool that hands a question to an explorer,
    or both, to an agent that has tools."""
    writer = reviews_drafts(spec)
    if (patch_review or checks or draft_dir or date_review) and not writer:
        raise ValueError("agent {!r} does not review a draft".format(spec.name))
    if date_review and (patch_review or checks):
        raise ValueError("--date-review replaces the review that "
                         "--patch-review and --review-checks change")
    if not (short_summary or guide or patch_review or checks or draft_dir
            or date_review or explore):
        return spec
    changes = {}
    if explore:
        if explore not in EXPLORE_MODES:
            raise ValueError("unknown exploration mode {!r}".format(explore))
        delegates = explore in ("delegate", "both")
        if delegates and spec.name == "explorer":
            raise ValueError("the explorer agent cannot delegate to an "
                             "explorer")
        tools = (spec.allowed_tools if spec.allowed_tools is not None
                 else tuple(s["name"] for s in get_tool_specs()))
        if not tools:
            raise ValueError("agent {!r} has no tools, so it cannot "
                             "explore".format(spec.name))
        wanted = (EXPLORE_TOOLS if explore in ("tools", "both") else ()) \
            + ((DELEGATE_TOOL,) if delegates else ())
        changes["allowed_tools"] = tuple(tools) + tuple(
            name for name in wanted if name not in tools)
    prompt = spec.system_prompt or SYSTEM_PROMPT
    if writer:
        if prompt == WRITER_SYSTEM_PROMPT:
            prompt = writer_prompt(short_summary, bool(guide), patch_review,
                                   date_review)
        changes["completion"] = WriterCompletionPolicy(
            review_rounds=spec.completion.review_rounds,
            short_summary=short_summary, inline_guide=bool(guide),
            patch_review=patch_review, checks=checks, draft_dir=draft_dir,
            date_review=date_review)
        if patch_review or date_review:
            tools = changes.get("allowed_tools", spec.allowed_tools)
            if tools is None:
                tools = tuple(s["name"] for s in get_tool_specs())
            if "edit_lines" not in tools:
                changes["allowed_tools"] = tuple(tools) + ("edit_lines",)
    if short_summary:
        prompt = (prompt if prompt.endswith("\n") else prompt + "\n") \
            + SHORT_SUMMARY_RULE
    if guide:
        prompt = prompt.rstrip("\n") + GUIDE_SECTION.format(guide=guide)
    changes["system_prompt"] = prompt
    return replace(spec, **changes)


def _without_front_matter(text):
    """Drop a leading --- block. It is the place for notes on a file's
    source and license, which a model does not need to read."""
    lines = text.splitlines()
    if lines and lines[0].strip() == "---":
        for index in range(1, len(lines)):
            if lines[index].strip() == "---":
                return "\n".join(lines[index + 1:])
    return "\n".join(lines)


def load_guide(path):
    """Text of a guide file that goes whole into the system prompt."""
    with open(path, "r", encoding="utf-8-sig") as fh:
        text = _without_front_matter(fh.read()).strip()
    if not text:
        raise ValueError("{} has no text".format(path))
    return text


_BULLET_RE = re.compile(r"^(?:[-*+]|\d+[.)])\s+")


def load_checks(path):
    """Review items from a file: one per line. Bullets and numbers are
    stripped; blank lines, headings and front matter are skipped."""
    with open(path, "r", encoding="utf-8-sig") as fh:
        text = _without_front_matter(fh.read())
    items = []
    for line in text.splitlines():
        line = _BULLET_RE.sub("", line.strip()).strip()
        if line and not line.startswith("#"):
            items.append(line)
    if not items:
        raise ValueError("{} has no review items".format(path))
    return tuple(items)


PIPELINE_ROLES = ("planner", "implementer", "reviewer")


def pipeline_role_models(role_models):
    """Resolve role -> AgentSpec + model label pairs for the pipeline."""
    resolved = {}
    for role in PIPELINE_ROLES:
        spec_name = "implementer" if role == "implementer" else role
        resolved[role] = (get_spec(spec_name), role_models.get(role, ""))
    return resolved
