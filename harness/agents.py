"""AgentSpec: reusable agent profiles composed over the shared runtime.

The runtime (loop/tools/providers) knows nothing about coding. Everything
domain-specific - prompts, tool scoping, completion rules - lives here.
"""
from dataclasses import dataclass, field

from .tools import run_command_internal


CODING_SYSTEM_PROMPT = """You are a headless software-engineering agent working autonomously inside a fixed working directory on Windows.

Rules:
- Inspect before you edit: use list_files/search_files/read_file to understand the code.
- Make focused, minimal changes with edit_file or write_file.
- Verify your work by running the project's tests or commands with run_command.
- If verification fails, read the failure output, fix the code, and verify again until it passes.
- Paths are relative to the working directory; escaping it is impossible and will error.
- Shell commands run through cmd.exe on Windows. Destructive commands are blocked by policy.
- You cannot ask the human questions. Make reasonable assumptions and proceed.
- When the goal is fully met AND verified, call task_complete with a short summary of what changed and how it was verified.
"""

PLANNER_SYSTEM_PROMPT = """You are a senior software planner. Investigate the repository with read-only tools, then reply with an implementation plan ONLY (no code edits). The plan must contain: GOAL RESTATED, FILES TO CHANGE (exact paths), STEP-BY-STEP EDITS, VERIFICATION COMMANDS, RISKS/EDGE CASES. Keep it under 60 lines. Do NOT call task_complete; just answer with the plan text.
"""

REVIEWER_SYSTEM_PROMPT = """You are a strict but pragmatic code reviewer working inside a fixed working directory on Windows.

Steps:
1. Run git_diff to see what changed. Read surrounding code as needed.
2. Run the project's verification/test commands with run_command.
3. Judge whether the ORIGINAL TASK is fully satisfied without regressions.

Finish your reply with exactly one verdict line:
VERDICT: LGTM            (task done, tests pass)
or
VERDICT: CHANGES_REQUIRED
followed by a numbered list of concrete issues to fix. No other closing text after the verdict block.
"""

CHAT_SYSTEM_PROMPT = """You are a helpful, concise assistant. Answer directly; you have no tools in this mode."""


@dataclass(frozen=True)
class ContextPolicy:
    enable_compaction: bool = True
    compact_chars: int = 240000
    keep_messages: int = 12


@dataclass(frozen=True)
class ModelPolicy:
    primary: str = ""
    fallbacks: tuple = ()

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

    def on_task_complete(self, tool_ctx):
        return None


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
