"""Planner -> Implementer -> Reviewer multi-phase pipeline."""
import os
import re
import time

from .agents import get_spec
from .loop import AgentLoop

IMPLEMENTER_SUFFIX = """

---
IMPLEMENTATION PLAN produced by the planner (follow it, adapt if it proves wrong):

{plan}
"""

# A verdict stands on a line of its own; list marks, emphasis and a remark set
# off behind it are fine. One quoted inside a sentence is not a verdict.
VERDICT_RE = re.compile(
    r"^[\s>#*_`-]*VERDICT[\s*_`]*[:\uff1a][\s*_`]*(LGTM|CHANGES[_ ]REQUIRED)"
    r"(?![A-Za-z0-9])[\s*_`!]*(?:[(\[.:;\u2013\u2014-].*)?$",
    re.IGNORECASE | re.MULTILINE)


def _parse_verdict(text):
    """(verdict, the reviewer's text). The last verdict line counts: a
    reviewer that changes its mind says so further down."""
    text = (text or "").strip()
    found = VERDICT_RE.findall(text)
    if not found:
        return "CHANGES_REQUIRED", (
            "Reviewer returned no explicit verdict." +
            (" Its reply was:\n" + text if text else ""))
    return found[-1].upper().replace(" ", "_"), text


class PhaseReport:
    def __init__(self, role, model_label, result, messages=None):
        self.role = role
        self.model_label = model_label
        self.status = result.status
        self.turns_used = result.turns_used
        self.tool_events = result.tool_events
        self.usage = result.usage
        self.elapsed_seconds = result.elapsed_seconds
        self.final_text = result.final_text
        self.messages = list(messages or [])


class PipelineOutcome:
    def __init__(self):
        self.phases = []
        self.success = False
        self.status = "error"
        self.final_text = ""
        self.verdict = None
        self.rounds_used = 0

    @property
    def turns_used(self):
        return sum(p.turns_used for p in self.phases)

    @property
    def tool_events(self):
        return sum(p.tool_events for p in self.phases)

    @property
    def usage(self):
        merged = {}
        for p in self.phases:
            for k, v in p.usage.items():
                merged[k] = merged.get(k, 0) + v
        return merged

    @property
    def elapsed_seconds(self):
        return sum(p.elapsed_seconds for p in self.phases)

    @property
    def transcript(self):
        """Every phase's conversation in order, each led by a phase marker."""
        out = []
        for p in self.phases:
            out.append({"role": "phase",
                        "content": "{} ({})".format(p.role, p.model_label)})
            out.extend(p.messages)
        return out


def run_pipeline(router, role_models, tool_ctx, task, *,
                 max_turns=40, total_timeout=None, quiet=False,
                 temperature=None, max_tokens=None, extra_body=None,
                 review_rounds=1, checkpoint_dir=None,
                 compact_chars=None, keep_messages=12,
                 enable_compaction=True, run_meta=None,
                 event_sink=None, inbox_path=None,
                 num_ctx=None, text_tool_calls=True):
    started = time.time()
    deadline = started + total_timeout if total_timeout else None

    def remaining():
        if deadline is None:
            return None
        left = deadline - time.time()
        return left if left > 10 else 0

    outcome = PipelineOutcome()
    meta = dict(run_meta or {})

    def emit(event):
        if event_sink is not None:
            try:
                event_sink(event)
            except Exception:
                pass

    def tools_for(role):
        spec = get_spec(role)
        return list(spec.allowed_tools) if spec.allowed_tools is not None else None

    def make_loop(role, system_prompt, phase_task, turn_cap):
        models = get_spec(role).model_policy
        ckpt = None
        if checkpoint_dir:
            ckpt = os.path.join(
                checkpoint_dir, "checkpoint-{}-{}.json".format(role, len(outcome.phases)))
        loop = AgentLoop(
            router, role_models[role], tool_ctx,
            system_prompt=system_prompt, max_turns=turn_cap,
            total_timeout=remaining() if remaining() is not None else None,
            quiet=quiet,
            temperature=(temperature if temperature is not None
                         else models.temperature),
            max_tokens=max_tokens, num_ctx=num_ctx or models.num_ctx,
            text_tool_calls=text_tool_calls,
            extra_body=extra_body, allowed_tools=tools_for(role),
            checkpoint_path=ckpt, enable_compaction=enable_compaction,
            compact_chars=compact_chars, keep_messages=keep_messages,
            run_meta=dict(meta, phase=role),
            completion_policy=get_spec(role).completion,
            event_sink=(None if event_sink is None else
                        lambda event: event_sink(dict(event, phase=role))),
            inbox_path=inbox_path)
        return loop

    def execute(role, phase_task, turn_cap):
        if remaining() == 0:
            report = PhaseReport(role, role_models[role],
                                 _dead_result("timeout"))
            outcome.phases.append(report)
            return report
        spec = get_spec(role)
        loop = make_loop(role, spec.system_prompt, phase_task, turn_cap)
        emit({"type": "phase_start", "phase": role,
              "model": role_models[role]})
        result = loop.run(phase_task)
        emit({"type": "phase_done", "phase": role, "status": result.status,
              "turns": result.turns_used})
        report = PhaseReport(role, role_models[role], result, loop.messages)
        outcome.phases.append(report)
        return report

    plan_report = execute(
        "planner",
        "TASK:\n{}\n\nProduce the implementation plan now.".format(task),
        min(15, max_turns))
    if plan_report.status != "completed":
        outcome.status = "planner_" + plan_report.status
        outcome.final_text = plan_report.final_text
        return outcome
    plan_text = plan_report.final_text

    impl_task = ("TASK:\n{}\n{}".format(task, IMPLEMENTER_SUFFIX.format(plan=plan_text)))
    verdict_text = ""
    max_rounds = max(0, int(review_rounds)) + 1
    for round_index in range(max_rounds):
        outcome.rounds_used = round_index + 1
        impl_report = execute("implementer", impl_task, max_turns)
        if impl_report.status != "completed":
            outcome.status = "implementer_" + impl_report.status
            outcome.final_text = impl_report.final_text
            return outcome
        written = getattr(tool_ctx, "written_paths", None) or []
        review_task = (
            "ORIGINAL TASK:\n{}\n\nIMPLEMENTER SUMMARY:\n{}\n\n{}"
            "Review the current working tree against the task now.".format(
                task, impl_report.final_text,
                "FILES WRITTEN: {}\n\n".format(", ".join(written[:60]))
                if written else ""))
        review_report = execute("reviewer", review_task,
                                max(6, max_turns // 2))
        if review_report.status != "completed":
            outcome.status = "reviewer_" + review_report.status
            outcome.final_text = review_report.final_text
            return outcome
        verdict, verdict_text = _parse_verdict(review_report.final_text)
        outcome.verdict = verdict
        if verdict == "LGTM":
            outcome.success = True
            outcome.status = "completed"
            outcome.final_text = impl_report.final_text
            return outcome
        if round_index < max_rounds - 1:
            impl_task = (
                "TASK:\n{}\n{}\nYour previous attempt was reviewed and needs "
                "changes.\n\nREVIEWER ISSUES:\n{}\n\nFix these issues in the "
                "working tree, re-run verification, then call task_complete.".format(
                    task, IMPLEMENTER_SUFFIX.format(plan=plan_text),
                    verdict_text))
    outcome.status = "changes_required"
    outcome.final_text = "Review still requires changes after {} round(s):\n{}".format(
        outcome.rounds_used, verdict_text)
    return outcome


def _dead_result(status):
    from .loop import RunResult
    return RunResult(status=status, final_text="", turns_used=0, usage={},
                     tool_events=0, elapsed_seconds=0.0)
