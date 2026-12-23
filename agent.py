#!/usr/bin/env python3
"""coding-harness V2: headless coding-agent runtime over OpenAI-compatible APIs.

Examples:
    python agent.py --workdir D:\\game --model stealth/ox-alpha --task-file task.md
    python agent.py --workdir . --model stealth/ox-alpha --fallback-models "z-ai/glm-5.2:free" --mode pipeline
"""
import argparse
import json
import os
import re
import shutil
import signal
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from harness.context import ContextMeter, estimate_tokens
from harness.loop import AgentLoop
from harness.pipeline import run_pipeline
from harness.policy import CommandPolicy
from harness.profile import load_profile, load_toml
from harness.providers import ProviderError, build_provider
from harness.router import ModelRouter
from harness.sandbox import Sandbox, SandboxViolation
from harness.tools import (TASK_COMPLETE_SHORT, ToolContext, optional_tools,
                           withheld_variables)
from harness.agents import (FACT_CHECKS, ContextPolicy, TaskCompletePolicy,
                            get_spec, load_checks, load_guide, reviews_drafts,
                            spec_names, spec_with_options)
from harness.runs import emit_finished, emit_started
from harness import worktree

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args(argv=None):
    return build_parser().parse_args(argv)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="agent.py",
        description="Headless coding-agent runtime (OpenRouter/OpenAI-compatible).")
    parser.add_argument("--workdir", required=True,
                        help="working-directory sandbox for all tools")
    parser.add_argument("--model", default=None,
                        help="primary model id (falls back to the agent "
                             "spec's model policy)")
    parser.add_argument("--agent", default="coding",
                        help="AgentSpec for single/chat modes: {} "
                             "(default coding)".format("|".join(spec_names())))
    parser.add_argument("--fallback-models", default="",
                        help="comma-separated backup model ids, tried in order on failure")
    parser.add_argument("--provider", default="openrouter",
                        choices=["openrouter", "custom", "ollama"],
                        help="custom = any OpenAI-compatible endpoint; "
                             "ollama = an Ollama server's own /api/chat route")
    parser.add_argument("--base-url", default=None,
                        help="[custom] OpenAI-compatible base URL, e.g. "
                             "http://localhost:8000/v1 (or CUSTOM_BASE_URL); "
                             "[ollama] server address, default "
                             "http://localhost:11434 (or OLLAMA_HOST)")
    parser.add_argument("--api-key", default=None,
                        help="API key (or OPENROUTER_API_KEY / CUSTOM_API_KEY; "
                             "optional for custom and ollama)")
    parser.add_argument("--num-ctx", type=int, default=None,
                        help="the model's context length in tokens. Sizes "
                             "compaction and tool output to that window and "
                             "warns when a prompt no longer fits; with "
                             "--provider ollama it is also sent with every "
                             "request (options.num_ctx)")
    parser.add_argument("--think", default=None,
                        choices=["off", "on", "low", "medium", "high", "max"],
                        help="[ollama] thinking for models that support it "
                             "(default: the model's own setting)")
    task_group = parser.add_mutually_exclusive_group()
    task_group.add_argument("--task", help="task text (not needed in --mode chat)")
    task_group.add_argument("--task-file", help="file containing the task text")
    parser.add_argument("--mode", choices=["single", "pipeline", "chat"],
                        default="single",
                        help="pipeline = planner -> implementer -> reviewer; "
                             "chat = plain conversation, no tools")
    parser.add_argument("--planner-model", default=None)
    parser.add_argument("--implementer-model", default=None)
    parser.add_argument("--reviewer-model", default=None)
    parser.add_argument("--review-rounds", type=int, default=1,
                        help="implementer/reviewer retry rounds (default 1)")
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=1800,
                        help="wall-clock budget seconds (0 disables)")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--variant", choices=["low", "high", "max"], default=None,
                        help="reasoning-effort hint forwarded as reasoning.effort")
    parser.add_argument("--request-timeout", type=float, default=240.0)
    parser.add_argument("--retries", type=int, default=6)
    parser.add_argument("--max-output-chars", type=int, default=16000)
    parser.add_argument("--cmd-timeout", type=int, default=120)
    parser.add_argument("--worktree", default=None,
                        help="run inside an isolated git worktree with this name")
    parser.add_argument("--worktree-base", default=None,
                        help="directory holding worktrees (default sibling of repo)")
    parser.add_argument("--on-complete", choices=["none", "commit"], default="none",
                        help="commit changes in the worktree on success")
    parser.add_argument("--merge-after-success", action="store_true",
                        help="merge the agent branch back into the main checkout")
    parser.add_argument("--resume", default=None,
                        help="checkpoint.json to resume an interrupted run")
    parser.add_argument("--no-checkpoint", action="store_true")
    parser.add_argument("--compact-chars", type=int, default=None,
                        help="estimated context size that triggers compaction "
                             "(default 240000, or derived from --num-ctx)")
    parser.add_argument("--keep-messages", type=int, default=None)
    parser.add_argument("--no-compaction", action="store_true")
    parser.add_argument("--no-text-tool-calls", action="store_true",
                        help="do not accept tool calls a model wrote as "
                             "reply text instead of using the tool channel")
    parser.add_argument("--output-dir", default=None,
                        help="folder inside the workdir that file tools may "
                             "write to; everything else becomes read-only "
                             "(the writer agent defaults to output)")
    parser.add_argument("--workspace", default=None,
                        help="TOML file registering additional repos "
                             "([repos.NAME] path=... access=\"rw\"|\"ro\")")
    parser.add_argument("--short-summary", action="store_true",
                        help="[--mode single] ask for a one-line "
                             "task_complete summary instead of an account "
                             "of the work")
    parser.add_argument("--guide", default=None, metavar="FILE",
                        help="[--mode single] put this file whole into the "
                             "system prompt as the guide to follow (a "
                             "leading --- front-matter block is left out). "
                             "For a short guide; use it instead of a "
                             "workspace guide, not with one")
    parser.add_argument("--patch-review", action="store_true",
                        help="[writer] the review corrects single lines "
                             "(edit_lines) instead of writing the document "
                             "again")
    parser.add_argument("--review-checks", action="append", default=None,
                        metavar="facts|FILE",
                        help="[writer] add items to the review checklist: "
                             "facts for the built-in set, or a file with "
                             "one item per line (repeatable)")
    parser.add_argument("--date-review", action="store_true",
                        help="[writer] instead of a review of the whole "
                             "draft, send it back only when it has a date "
                             "none of the sources has, naming those lines")
    parser.add_argument("--keep-draft", action="store_true",
                        help="[writer] keep the first draft under "
                             "<run dir>/draft/ before the review changes it")
    parser.add_argument("--policy", choices=["interactive", "yolo", "deny"],
                        default=None,
                        help="command approval mode (default: interactive if "
                             "a console is attached, otherwise deny)")
    parser.add_argument("--allow-command", action="append", default=[],
                        metavar="COMMAND",
                        help="approve this command beforehand, also with "
                             "further arguments (repeatable), for example "
                             "\"pip install\"; denied commands stay denied")
    parser.add_argument("--profile", default=None,
                        help="explicit .project-agent.toml path")
    parser.add_argument("--no-test-gate", action="store_true",
                        help="do not enforce profile test_commands on task_complete")
    parser.add_argument("--explore", choices=["tools", "delegate", "both"],
                        default=None,
                        help="[--mode single] give the agent the code "
                             "exploration tools (tools: code_map, "
                             "find_definition, find_references), let it hand "
                             "questions to a read-only explorer (delegate: "
                             "ask_explorer), or both")
    parser.add_argument("--index-dir", default=None,
                        help="where the code index is kept (default: the "
                             "user cache folder, or HARNESS_INDEX_DIR); an "
                             "explored tree is never written to")
    parser.add_argument("--explorer-turns", type=int, default=None,
                        help="[--explore delegate] turn limit of an "
                             "explorer (default 12)")
    parser.add_argument("--explorer-tokens", type=int, default=None,
                        help="[--explore delegate] token limit of an "
                             "explorer (default 120000)")
    parser.add_argument("--runs-dir", default=os.path.join(SCRIPT_DIR, "runs"))
    parser.add_argument("--run-id", default=None,
                        help="explicit run id (dir name under --runs-dir); "
                             "used by external launchers such as the web UI")
    parser.add_argument("--quiet", "-q", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def load_task_text(args, parser):
    parts = []
    if args.task:
        parts.append(args.task)
    if args.task_file:
        try:
            with open(args.task_file, "r", encoding="utf-8-sig") as fh:
                parts.append(fh.read())
        except OSError as exc:
            parser.error("cannot read --task-file: {}".format(exc))
    if not parts:
        parser.error("provide --task and/or --task-file")
    return "\n\n".join(parts).strip()


def load_checkpoint(args, parser):
    """The state --resume goes on from, or None without --resume."""
    if not args.resume:
        return None
    if args.mode == "pipeline":
        parser.error("--resume cannot be used with --mode pipeline; run the "
                     "task again")
    try:
        with open(args.resume, "r", encoding="utf-8") as fh:
            state = json.load(fh)
    except (OSError, ValueError) as exc:
        parser.exit(1, "error: cannot load checkpoint: {}\n".format(exc))
    if not isinstance(state, dict) or not state.get("messages"):
        parser.exit(1, "error: {} is not a checkpoint of a run\n".format(
            args.resume))
    saved = "chat" if state.get("type") == "chat" else "single"
    if saved != args.mode:
        parser.error("{} was saved by --mode {}; resume it with that "
                     "mode".format(args.resume, saved))
    return state


def finish_worktree(args, result, worktree_root, main_repo):
    """Commit and merge as asked for. A run whose work did not get where it
    was asked to go does not count as completed. Returns notes to show."""
    if not result.success or not (args.on_complete == "commit"
                                  or args.merge_after_success):
        return []
    notes, ok = worktree.finalize_success(
        worktree_root, result.final_text,
        do_commit=(args.on_complete == "commit"),
        main_repo=main_repo, do_merge=args.merge_after_success)
    if not ok:
        result.status = "finalize_failed"
        if hasattr(result, "phases"):
            result.success = False
    return notes


def load_run_options(args, parser):
    """The opt-in behaviour asked for, checked before the run creates
    anything; {} when none is asked for."""
    for_writer = [flag for flag, on in (
        ("--patch-review", args.patch_review),
        ("--review-checks", args.review_checks),
        ("--date-review", args.date_review),
        ("--keep-draft", args.keep_draft)) if on]
    asked = for_writer + [flag for flag, on in (
        ("--short-summary", args.short_summary),
        ("--guide", args.guide),
        ("--explore", args.explore)) if on]
    if not asked:
        return {}
    if args.mode != "single":
        parser.error("{} cannot be used with --mode {}".format(
            ", ".join(asked), args.mode))
    if for_writer:
        try:
            spec = get_spec(args.agent)
        except KeyError:
            spec = None     # an unknown agent is reported further down
        if spec is not None and not reviews_drafts(spec):
            parser.error(
                "{} belong to the draft review of a writing agent (for "
                "example --agent writer); agent {!r} has no such "
                "review".format(", ".join(for_writer), spec.name))
    options = {"short_summary": args.short_summary,
               "patch_review": args.patch_review,
               "guide": None, "checks": (),
               "date_review": args.date_review,
               "explore": args.explore}
    if args.date_review and (args.patch_review or args.review_checks):
        parser.error("--date-review takes the place of the review that "
                     "--patch-review and --review-checks change; use one or "
                     "the other")
    if args.explore:
        try:
            spec_with_options(get_spec(args.agent), explore=args.explore)
        except KeyError:
            pass            # an unknown agent is reported further down
        except ValueError as exc:
            parser.error("cannot use --explore {}: {}".format(
                args.explore, exc))
    if args.guide:
        try:
            options["guide"] = load_guide(args.guide)
        except (OSError, ValueError) as exc:
            parser.error("cannot use --guide: {}".format(exc))
    checks = []
    for value in args.review_checks or []:
        if value == "facts":
            items = FACT_CHECKS
        else:
            try:
                items = load_checks(value)
            except (OSError, ValueError) as exc:
                parser.error("cannot use --review-checks {}: {}".format(
                    value, exc))
        checks.extend(item for item in items if item not in checks)
    options["checks"] = tuple(checks)
    return options


def option_labels(args, options):
    labels = []
    if options.get("short_summary"):
        labels.append("short-summary")
    if options.get("guide"):
        labels.append("guide")
    if options.get("patch_review"):
        labels.append("patch-review")
    if options.get("checks"):
        labels.append("review-checks")
    if options.get("date_review"):
        labels.append("date-review")
    if options.get("explore"):
        labels.append("explore={}".format(options["explore"]))
    if args.keep_draft:
        labels.append("keep-draft")
    return labels


def inherit_drafts(checkpoint, draft_dir):
    """A resumed run usually gets a run folder of its own. Bring along the
    first drafts kept by the run it continues, so they stay the ones kept."""
    earlier = os.path.join(os.path.dirname(os.path.abspath(checkpoint)), "draft")
    if not os.path.isdir(earlier) \
            or os.path.realpath(earlier) == os.path.realpath(draft_dir):
        return
    for folder, _, names in os.walk(earlier):
        for name in names:
            source = os.path.join(folder, name)
            target = os.path.join(draft_dir, os.path.relpath(source, earlier))
            if os.path.exists(target):
                continue
            try:
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.copyfile(source, target)
            except OSError as exc:
                print("[warn] earlier draft {} not carried over: {}".format(
                    name, exc), file=sys.stderr)


def load_workspace(path, sandbox):
    data = load_toml(path)
    repos = data.get("repos") or {}
    registered = []
    for name, spec in repos.items():
        access = str(spec.get("access", "ro")).lower()
        sandbox.register_repo(name, spec["path"], access,
                              guide=spec.get("guide"))
        registered.append("{}({})".format(name, access))
    return registered


class EventLogger:
    def __init__(self, path):
        self.path = path
        self._fh = None

    def __call__(self, event):
        if self.path is None:
            return
        try:
            if self._fh is None:
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
                self._fh = open(self.path, "a", encoding="utf-8")
            self._fh.write(json.dumps(event, ensure_ascii=False) + "\n")
            self._fh.flush()
        except OSError:
            pass

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def build_extra_body(args):
    body = {}
    if args.variant:
        body["reasoning"] = {"effort": args.variant}
    if args.think and args.provider == "ollama":
        body["think"] = {"off": False, "on": True}.get(args.think, args.think)
    return body or None


def resolve_policy_mode(args):
    if args.policy:
        return args.policy
    try:
        return "interactive" if sys.stdin.isatty() else "deny"
    except Exception:
        return "deny"


def print_summary(result, phases=None, compactions=0):
    print("")
    print("=" * 64)
    print("STATUS : {}".format(str(result.status).upper()))
    if phases:
        for p in phases:
            print("  [{:>11}] {:<16} turns={} tools={} {}".format(
                p.role, p.model_label[:16], p.turns_used, p.tool_events, p.status))
    print("TURNS  : {}   TOOL CALLS: {}   COMPACTIONS: {}".format(
        result.turns_used, result.tool_events, compactions))
    print("TIME   : {:.1f}s".format(result.elapsed_seconds))
    usage = getattr(result, "usage", None) or {}
    if usage:
        print("TOKENS : prompt={} completion={} total={}".format(
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
            int(usage.get("total_tokens", 0))))
    verdict = getattr(result, "verdict", None)
    if verdict:
        print("REVIEW : {}".format(verdict))
    print("-" * 64)
    print(result.final_text or "(no final text)")
    print("=" * 64)


class SimpleResult:
    def __init__(self, status, final_text, turns, usage, elapsed):
        self.status = status
        self.final_text = final_text
        self.turns_used = turns
        self.tool_events = 0
        self.usage = usage or {}
        self.elapsed_seconds = elapsed
        self.compactions = 0
        self.verdict = None

    @property
    def success(self):
        return self.status == "completed"


def install_stop_handlers():
    """Treat a stop request (Ctrl+Break on Windows, SIGTERM elsewhere) like
    Ctrl+C, so the run checkpoints and records how it ended."""
    def stop(signum, frame):
        raise KeyboardInterrupt

    for name in ("SIGBREAK", "SIGTERM"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                signal.signal(sig, stop)
            except (OSError, ValueError):
                pass


def _artifacts(run_dir):
    names = ("checkpoint.json", "events.jsonl", "transcript.json", "final.json",
             "draft")
    try:
        present = set(os.listdir(run_dir))
    except OSError:
        return []
    return [n for n in names if n in present]


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    install_stop_handlers()
    task_text = None if args.mode == "chat" else load_task_text(args, parser)
    run_options = load_run_options(args, parser)
    resume_state = load_checkpoint(args, parser)
    if (args.on_complete == "commit" or args.merge_after_success) \
            and not args.worktree:
        parser.error("--on-complete commit and --merge-after-success need "
                     "--worktree")

    run_dir = None
    run_id = None
    if not args.dry_run:
        if args.run_id:
            if not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", args.run_id):
                print("error: --run-id allows [A-Za-z0-9._-] up to 80 chars",
                      file=sys.stderr)
                return 1
            run_id = args.run_id
        else:
            run_id = time.strftime("%Y%m%d-%H%M%S") + "-{}".format(os.getpid())
        run_dir = os.path.join(args.runs_dir, run_id)
        os.makedirs(run_dir, exist_ok=True)
    logger = EventLogger(None if run_dir is None else os.path.join(run_dir, "events.jsonl"))

    try:
        sandbox = Sandbox(args.workdir)
    except SandboxViolation as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 1

    main_repo_root = None
    worktree_branch = None
    if args.worktree:
        try:
            wt_path, worktree_branch, created = worktree.ensure_worktree(
                args.workdir, args.worktree, args.worktree_base)
        except RuntimeError as exc:
            print("error: worktree: {}".format(exc), file=sys.stderr)
            return 1
        print("[harness] {} worktree '{}' at {}\n           branch: {}".format(
            "created" if created else "reusing", args.worktree, wt_path, worktree_branch))
        main_repo_root = os.path.realpath(args.workdir)
        try:
            sandbox = Sandbox(wt_path)
        except SandboxViolation as exc:
            print("error: {}".format(exc), file=sys.stderr)
            return 1

    if args.workspace:
        try:
            registered = load_workspace(args.workspace, sandbox)
            print("[harness] workspace repos: {}".format(", ".join(registered)))
        except (OSError, KeyError, ValueError, RuntimeError) as exc:
            print("error: workspace: {}".format(exc), file=sys.stderr)
            return 1

    try:
        profile = load_profile(sandbox.root, args.profile)
    except (OSError, ValueError, RuntimeError) as exc:
        print("error: profile: {}".format(exc), file=sys.stderr)
        return 1
    if profile is not None and args.no_test_gate:
        profile.enforce_tests = False

    ctx = ToolContext(sandbox,
                      max_output_chars=args.max_output_chars,
                      default_command_timeout=args.cmd_timeout)
    ctx.policy = CommandPolicy(mode=resolve_policy_mode(args),
                               workdir=sandbox.root,
                               allow=args.allow_command)
    ctx.profile = profile
    withheld = withheld_variables()
    if withheld and args.mode != "chat":
        print("[harness] commands do not see: {} (HARNESS_PASS_ENV=NAME,... "
              "to pass one on)".format(", ".join(withheld)))
    if profile:
        print("[harness] profile: {} (test gate {})".format(
            os.path.basename(profile.path),
            "on" if (profile.test_commands and profile.enforce_tests) else "off"))

    spec = None
    if args.mode in ("single", "chat"):
        try:
            spec = get_spec("chat" if args.mode == "chat" else args.agent)
        except KeyError as exc:
            print("error: {}".format(exc), file=sys.stderr)
            return 1
    if profile is not None and profile.enforce_tests \
            and ctx.policy.mode == "deny" and (
                spec is None or isinstance(spec.completion,
                                           TaskCompletePolicy)):
        for command in profile.test_commands:
            verdict = ctx.policy.check(command)
            if not verdict.allowed or (verdict.needs_approval
                                       and not ctx.policy.approve(command)):
                print("error: test_commands: {!r} would be refused ({}), so "
                      "the task could never be completed. {}--no-test-gate "
                      "switches the check off.".format(
                          command, verdict.reason,
                          "Approve it with --allow-command, or: "
                          if verdict.allowed else ""), file=sys.stderr)
                return 1
    if run_options:
        if run_options["short_summary"] and spec.allowed_tools is not None \
                and "task_complete" not in spec.allowed_tools:
            print("[harness] --short-summary has no effect: agent {} does "
                  "not call task_complete".format(spec.name))
            run_options["short_summary"] = False
        draft_dir = (os.path.join(run_dir, "draft")
                     if args.keep_draft and run_dir else None)
        spec = spec_with_options(spec, draft_dir=draft_dir, **run_options)
        if run_options["short_summary"]:
            ctx.tool_overrides["task_complete"] = TASK_COMPLETE_SHORT
        if draft_dir and args.resume:
            inherit_drafts(args.resume, draft_dir)
    primary_model = (args.model
                     or (spec.model_policy.primary if spec else "") or "")
    if not primary_model:
        parser.error("--model is required for this mode/agent")
    fallbacks = [m.strip() for m in args.fallback_models.split(",") if m.strip()]

    overrides = {
        "api_key": args.api_key,
        "base_url": args.base_url,
        "request_timeout": args.request_timeout,
        "max_retries": args.retries,
    }
    try:
        provider = build_provider(args.provider, **overrides)
    except ProviderError as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 1

    router = ModelRouter(provider, [primary_model] + fallbacks,
                         log=lambda m: print(m, file=sys.stderr))

    context_pol = spec.context if spec is not None else ContextPolicy()
    eff_max_turns = args.max_turns or (spec.max_turns if spec else 40)
    eff_compact_chars = args.compact_chars or context_pol.compact_chars
    eff_keep_messages = args.keep_messages or context_pol.keep_messages
    eff_num_ctx = args.num_ctx or (spec.model_policy.num_ctx if spec else None)
    eff_temperature = args.temperature
    if eff_temperature is None and spec is not None:
        eff_temperature = spec.model_policy.temperature

    if run_options.get("guide"):
        if any(entry["guide"] for entry in sandbox.repos.values()):
            print("[warn] --guide is used together with a workspace guide; "
                  "the model is then told about two guides. Use one of them.",
                  file=sys.stderr)
        if eff_num_ctx:
            budget = ContextMeter(eff_num_ctx, args.max_tokens).compact_tokens
            size = estimate_tokens(run_options["guide"])
            if size > budget // 4:
                print("[warn] --guide is about {} tokens, more than a quarter "
                      "of the ~{} tokens num_ctx {} leaves before compaction. "
                      "Shorten it, or attach it as a workspace guide so only "
                      "its outline sits in the prompt.".format(
                          size, budget, eff_num_ctx), file=sys.stderr)

    output_dir = args.output_dir or (spec.output_dir if spec else None)
    if output_dir:
        try:
            if not args.dry_run:
                os.makedirs(sandbox.resolve(output_dir), exist_ok=True)
            sandbox.restrict_writes(output_dir)
        except (SandboxViolation, OSError) as exc:
            print("error: --output-dir: {}".format(exc), file=sys.stderr)
            return 1

    run_id = None
    index_path = os.path.join(args.runs_dir, "index.jsonl")
    if run_dir is not None:
        run_id = os.path.basename(run_dir)
    run_type = {"single": "coding_agent", "pipeline": "pipeline",
                "chat": "chat"}[args.mode]
    agent_label = spec.name if spec else ("pipeline" if args.mode == "pipeline" else "-")

    checkpoint_path = []
    if not args.no_checkpoint and run_dir is not None:
        checkpoint_path.append(os.path.join(run_dir, "checkpoint.json"))
        # The checkpoint a run goes on from is kept in step with its own, so
        # giving the same --resume again goes on from the latest state.
        if args.resume and os.path.abspath(args.resume) \
                != os.path.abspath(checkpoint_path[0]):
            checkpoint_path.append(args.resume)

    common = dict(max_turns=eff_max_turns,
                  total_timeout=args.timeout or None,
                  quiet=args.quiet,
                  temperature=eff_temperature,
                  max_tokens=args.max_tokens,
                  num_ctx=eff_num_ctx,
                  text_tool_calls=not args.no_text_tool_calls,
                  extra_body=build_extra_body(args),
                  enable_compaction=(context_pol.enable_compaction
                                     and not args.no_compaction),
                  compact_chars=eff_compact_chars,
                  keep_messages=eff_keep_messages,
                  run_meta={"mode": args.mode,
                            "agent": agent_label,
                            "workdir": sandbox.root,
                            "worktree": worktree_branch,
                            "policy": ctx.policy.mode})
    # Code exploration: the explorer agent has its tools by definition, any
    # other agent only with --explore. For a spec without them this changes
    # nothing and the loop is the plain one.
    loop_class = AgentLoop
    if args.mode == "single":
        from harness import explorer
        loop_class = explorer.setup(
            ctx, spec, provider=router, model=primary_model,
            loop_options=common, run_dir=run_dir, event_sink=logger,
            index_dir=args.index_dir, turns=args.explorer_turns,
            tokens=args.explorer_tokens)
    if args.dry_run:
        from harness.tools import get_tool_specs
        print("workdir       : {}".format(sandbox.root))
        print("provider      : {} ({})".format(provider.name, provider.cfg.base_url))
        print("model chain   : {} -> {}".format(primary_model, ", ".join(fallbacks) or "-"))
        print("mode          : {} (agent: {})".format(args.mode, agent_label))
        print("policy        : {}".format(ctx.policy.mode))
        print("checkpoint    : {}".format(
            "(disabled)" if args.no_checkpoint else
            "checkpoint.json in the run folder"))
        if eff_num_ctx:
            meter = ContextMeter(eff_num_ctx, args.max_tokens)
            print("context       : num_ctx {} -> compact at {}".format(
                eff_num_ctx,
                "{} chars".format(eff_compact_chars) if eff_compact_chars
                else "~{} tokens, tool results cut at ~{} tokens".format(
                    meter.compact_tokens, meter.result_tokens)))
        if output_dir:
            print("writes        : only inside {}/".format(output_dir))
        if args.mode in ("single", "chat"):
            print("spec          : {} - {}".format(spec.name, spec.description))
            allowed = "all" if spec.allowed_tools is None else (
                ", ".join(spec.allowed_tools) or "(none)")
            print("allowed tools : {}".format(allowed))
            ctx.extra_tools = optional_tools(spec.allowed_tools)
        if run_options:
            print("options       : {}".format(
                ", ".join(option_labels(args, run_options)) or "-"))
        print("tools:")
        for tool_spec in get_tool_specs(ctx):
            print("  - {:<13} {}".format(tool_spec["name"], tool_spec["description"]))
        return 0

    if run_dir:
        try:
            emit_started(index_path, run_id=run_id, type_=run_type,
                         agent=agent_label, model=primary_model,
                         provider=provider.name, project=sandbox.root,
                         worktree=worktree_branch)
        except (OSError, TimeoutError) as exc:
            print("[warn] run-index write failed: {}".format(exc), file=sys.stderr)

    try:
        if args.mode == "chat":
            from harness.chat import run_chat
            started_at = time.time()
            info = run_chat(router, model=primary_model,
                            system_prompt=spec.system_prompt,
                            checkpoint_path=checkpoint_path,
                            extra_body=build_extra_body(args),
                            temperature=eff_temperature,
                            max_tokens=args.max_tokens,
                            num_ctx=eff_num_ctx,
                            resume_state=resume_state,
                            first_message=(args.task or None),
                            non_interactive=not sys.stdin.isatty(),
                            event_sink=logger)
            last_reply = ""
            for msg in reversed(info["messages"]):
                if msg.get("role") == "assistant" and \
                        (msg.get("content") or "").strip():
                    last_reply = msg["content"].strip()
                    break
            result = SimpleResult(info["status"],
                                  last_reply or "conversation ended ({} turns)".format(
                                      info["turns"]),
                                  info["turns"], info["usage"],
                                  time.time() - started_at)
            phases = None
            if run_dir:
                _dump_json(os.path.join(run_dir, "transcript.json"),
                           info["messages"])
        elif args.mode == "pipeline":
            role_models = {}
            for role in ("planner", "implementer", "reviewer"):
                role_models[role] = (getattr(args, role + "_model") or primary_model)
            result = run_pipeline(router, role_models, ctx, task_text,
                                  review_rounds=args.review_rounds,
                                  checkpoint_dir=run_dir, event_sink=logger,
                                  inbox_path=os.path.join(run_dir, "inbox.jsonl"),
                                  **common)
            phases = result.phases
            _dump_json(os.path.join(run_dir, "transcript.json"),
                       result.transcript)
        else:
            loop = loop_class(router, primary_model, ctx,
                             system_prompt=spec.system_prompt or None,
                             allowed_tools=(list(spec.allowed_tools)
                                            if spec.allowed_tools is not None
                                            else None),
                             completion_policy=spec.completion,
                             checkpoint_path=checkpoint_path,
                             inbox_path=(os.path.join(run_dir, "inbox.jsonl")
                                         if run_dir and not args.no_checkpoint
                                         else None),
                             event_sink=logger, **common)
            result = loop.run(task_text, resume_state=resume_state)
            phases = None
            _dump_json(os.path.join(run_dir, "transcript.json"),
                       loop.messages)
        finish_notes = finish_worktree(args, result, sandbox.root,
                                       main_repo_root)
    except KeyboardInterrupt:
        print("\ninterrupted by user (checkpoint saved)", file=sys.stderr)
        logger.close()
        if run_id:
            _record_cut_short(run_dir, index_path, run_id, "interrupted",
                              "(interrupted before finishing)")
        return 130
    except Exception as exc:
        if run_id:
            _record_cut_short(run_dir, index_path, run_id, "failed",
                              "(stopped by an error: {!r})".format(exc))
        raise
    finally:
        logger.close()

    if run_id:
        if args.mode == "pipeline":
            for i, phase in enumerate(result.phases, 1):
                try:
                    emit_finished(index_path,
                                  run_id="{}#{}-{}".format(run_id, i, phase.role),
                                  result_status=phase.status,
                                  tokens=phase.usage or None,
                                  duration=phase.elapsed_seconds,
                                  type_="phase", agent=phase.role,
                                  model=phase.model_label,
                                  project=sandbox.root, parent=run_id)
                except (OSError, TimeoutError):
                    pass
        try:
            emit_finished(index_path, run_id=run_id,
                          result_status=result.status,
                          tokens=result.usage or None,
                          duration=result.elapsed_seconds,
                          artifacts=_artifacts(run_dir),
                          error=("; ".join(finish_notes)
                                 if result.status == "finalize_failed"
                                 else None))
        except (OSError, TimeoutError) as exc:
            print("[warn] run-index write failed: {}".format(exc), file=sys.stderr)

    final = {
        "status": result.status,
        "success": result.success,
        "turns": result.turns_used,
        "tool_events": result.tool_events,
        "elapsed_seconds": round(result.elapsed_seconds, 1),
        "usage": result.usage,
        "verdict": getattr(result, "verdict", None),
        "finish_notes": finish_notes,
        "final_text": result.final_text,
    }
    if run_options:
        # Which opt-ins shaped this run; absent when none did.
        final["options"] = option_labels(args, run_options)
    _dump_json(os.path.join(run_dir, "final.json"), final) if run_dir else None

    print_summary(result, phases=phases,
                  compactions=getattr(result, "compactions", 0))
    for note in finish_notes:
        print("[finalize] {}".format(note))
    if run_dir:
        print("[harness] artifacts: {}".format(run_dir))

    if not result.success:
        return {"max_turns": 2, "tool_loop_stalled": 5, "analysis_only": 6,
                "interrupted": 130}.get(
            result.status, 3 if result.status == "timeout" else 4)
    return 0


def _record_cut_short(run_dir, index_path, run_id, status, text):
    _dump_json(os.path.join(run_dir, "final.json"),
               {"status": status, "success": False, "final_text": text})
    try:
        emit_finished(index_path, run_id=run_id, result_status=status,
                      artifacts=_artifacts(run_dir))
    except (OSError, TimeoutError):
        pass


def _dump_json(path, data):
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2, default=str)
    except OSError:
        pass


if __name__ == "__main__":
    sys.exit(main())
