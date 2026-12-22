"""AgentSpec: reusable agent profiles composed over the shared runtime.

The runtime (loop/tools/providers) knows nothing about coding. Everything
domain-specific - prompts, tool scoping, completion rules - lives here.
"""
import os
from dataclasses import dataclass

from .tools import PLATFORM_NAME, SHELL_NAME, run_command_internal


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

WRITER_SYSTEM_PROMPT = """You are a writing agent working autonomously inside a fixed working directory on {platform}. You produce documents, not code.

How to work:
1. Read the task and every source file it names (read_file, list_files, search_files). Use only facts found in the task or in those files; never invent names, numbers, dates or quotes.
2. If a style guide is attached (see WORKSPACE below), read the parts of it that apply to this kind of document before you draft.
3. Draft: write the document to a file in the output folder with write_file.
4. Call task_complete. The first time, it answers with a review checklist instead of finishing: re-read your draft, check it against the task, the sources and the style guide, and fix what you find with edit_file.
5. Call task_complete again with the output path and a short note of what the review changed.

Rules:
- Write in the language the task asks for; if it does not say, use the language of the task.
- You can write only inside the output folder; everything else is read-only, and there is no shell.
- You cannot ask the human questions. Where the sources leave a gap, leave a clearly marked placeholder instead of guessing.
""".format(platform=PLATFORM_NAME)

REVIEW_GATE = """REVIEW BEFORE FINISHING - the draft exists; check it once before the task can complete:
1. Re-read it with read_file: {files}
2. Against the task: every requested item is there, nothing unrequested was added, and names, numbers and dates match the sources.
3. {guide}
4. Fix what you found with edit_file. If nothing needs fixing, change nothing.
Then call task_complete again with the output path and what the review changed."""

GUIDE_STEP = ("Against the style guide, if one is attached: rewrite the "
              "sentences that break its rules.")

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

    def __init__(self, review_rounds=1):
        self.review_rounds = int(review_rounds)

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
            tool_ctx.review_rounds_done = done + 1
            return REVIEW_GATE.format(
                files=", ".join(written) or "the files in the output folder",
                guide=GUIDE_STEP_UNREAD.format(**guide) if unread
                else GUIDE_STEP)
        if unread and not getattr(tool_ctx, "guide_reminded", False):
            tool_ctx.guide_reminded = True
            return GUIDE_UNREAD.format(**guide)
        return None


def _has_files(root):
    for _, _, names in os.walk(root):
        if names:
            return True
    return False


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


PIPELINE_ROLES = ("planner", "implementer", "reviewer")


def pipeline_role_models(role_models):
    """Resolve role -> AgentSpec + model label pairs for the pipeline."""
    resolved = {}
    for role in PIPELINE_ROLES:
        spec_name = "implementer" if role == "implementer" else role
        resolved[role] = (get_spec(spec_name), role_models.get(role, ""))
    return resolved
