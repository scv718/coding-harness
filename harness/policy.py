"""Best-effort command permission policy for run_command."""
import os
import re
import sys


class PolicyDecision:
    def __init__(self, allowed=True, needs_approval=False, reason="", label=""):
        self.allowed = allowed
        self.needs_approval = needs_approval
        self.reason = reason
        self.label = label


DENY_PATTERNS = [
    ("disk/volume tooling", r"\bformat(\.com)?\s+[a-z]:|\b(format-volume|diskpart|bcdedit)\b"),
    ("cipher wipe", r"\bcipher\s+/w\b"),
    ("power control", r"\b(shutdown|restart-computer|stop-computer|logoff)(\.exe)?\b"),
    ("registry modification", r"\breg(\.exe)?\s+(add|delete|import|restore|load|unload|save|compare|copy)\b"),
    ("service/task/user control", r"\b(sc(\.exe)?\s+(delete|config|stop)|set-service|schtasks(\.exe)?\s+(create|delete|change))\b"),
    ("user/group management", r"\bnet(\.exe)?\s+(user|localgroup)\s+\S+\s+/"),
    ("disk/volume tooling", r"\b(mkfs(\.\w+)?|wipefs)\b|\bdd\b[^|\n]*\bof=/dev/"),
    ("power control", r"(?:^|[;&|(]\s*)(?:sudo\s+)?(?:reboot|poweroff|halt)\b"),
]

# "git branch" and "git tag" with nothing or only listing options behind them.
LISTING = (r"(?:\s+(?:--show-current|--list|-l|-a|--all|-r|--remotes|-v|-vv|"
           r"--merged|--no-merged|--sort=\S+|--format=\S+))*\s*(?:$|[;&|\n])")

DESTRUCTIVE_PATTERNS = [
    ("recursive delete", r"\b(remove-item|ri)\b[^|\n]*-(recurse|force)\b|(?<!\bgit )\b(rm|rmdir|rd|del|erase)\b|\bgit rm\b(?![^;&|]* --cached\b)"),
    ("bulk delete", r"\bfind\b[^|;&\n]*\s-delete\b|\brsync\b[^|;&\n]*\s--del(?:ete\S*)?(?=\s|$)|\brobocopy\b[^|;&\n]*\s/(mir|purge)\b|\bshred\b"),
    ("file truncation", r"\bclear-content\b"),
    ("history rewrite", r"\bgit\s+(reset\s+--hard|clean\s+-[fdx]+|filter-branch|push\s+.*(--force|-f))\b"),
    ("checkout discard", r"\bgit\s+(checkout\s+([^;&|\n]*\s)?(--|\.|-f|--force)(\s|$)|restore\b|stash\s+(drop|clear)\b)"),
    ("recursive permission change", r"\b(chmod|chown)\b[^|\n]*\s-\w*r"),
]

APPROVAL_PATTERNS = [
    ("git history mutation", r"\bgit\s+(reset|rebase|cherry-pick|tag(?!" + LISTING + r")|branch(?!" + LISTING + r"))\b"),
    ("git commit by agent", r"\bgit\s+commit\b"),
    ("git push", r"\bgit\s+push\b"),
    ("package install", r"\b(pip3?|python3?(\.\d+)?\s+-m\s+pip|conda|npm|yarn|pnpm|bun|gem|cargo|dotnet|composer)\b[^|;&\n]*\b(install|add|sync|publish)\b|\bmvnw?(\.cmd)?\b[^|;&\n]*\bdeploy\b"),
    ("remote script execution", r"\|( ?iex|invoke-expression|sh|bash|pwsh|powershell)\b|\binvoke-expression\b|\biex\b"),
    ("privileged command", r"(?:^|[;&|(]\s*)(?:sudo|doas)\b"),
]

IS_WINDOWS = os.name == "nt"

# Windows drive/UNC paths, with either slash; "https://..." is not a drive.
ABS_PATH_RE = re.compile(r'(?<![a-z0-9])[a-z]:[\\/][^\s"\'|;&<>]*|\\\\[^\s"\'|;&<>]+', re.IGNORECASE)
# Windows paths from the root of the current drive (\Users\Public).
ROOTED_PATH_RE = re.compile(r'(?:^|(?<=[\s="\'(<>|;&]))\\[^\\\s"\'|;&<>]+\\[^\s"\'|;&<>]*')
# POSIX absolute or home-relative paths at the start of a shell word.
POSIX_PATH_RE = re.compile(r'(?:^|(?<=[\s="\'(<>|;&]))~?/[^\s"\'|;&<>()]*')
# Any shell word with a ".." in it; resolved against the working directory.
PARENT_PATH_RE = re.compile(
    r'(?<![^\s"\'|;&<>()=,])[^\s"\'|;&<>()=,]*\.\.[^\s"\'|;&<>()=,]*')
REDIRECT_RE = re.compile(r'>>?\s*["\']?([^\s"\'|;&<>]+)')
HARMLESS_PATHS = {"/dev/null", "/dev/stdout", "/dev/stderr", "/dev/zero"}

# Programs whose quoted arguments are text to them, never a command: the
# "rm" in pytest -k "rm or add" deletes nothing.
TEXT_ARGS_RE = re.compile(
    r"(?:^|(?<=[;&|(\n]))\s*(?:(?:npx|uv\s+run|poetry\s+run|"
    r"(?:python3?(?:\.\d+)?|py)(?:\.exe)?(?:\s+-\d\S*)?\s+-m)\s+)*"
    r"(?:pytest|py\.test|unittest|jest|vitest|mocha|go\s+test|cargo\s+test|"
    r"dotnet\s+test|mvnw?(?:\.cmd)?|gradlew?(?:\.bat)?|git\s+(?:commit|tag|log|grep)|"
    r"grep|rg|findstr)(?=\s)")
# One more word of such a command: plain, or quoted without anything a shell
# would run inside it. cmd.exe knows no single quotes.
_PLAIN_CHAR = r"""[^\s"'`$;&|<>()]"""
_TEXT_WORD = r'''(?:"[^"`$%]*")''' if os.name == "nt" \
    else r'''(?:"[^"`$\\]*"|'[^']*')'''
ARG_WORD_RE = re.compile(
    r"\s+(?:" + _PLAIN_CHAR + "|" + _TEXT_WORD + r")+(?=[\s;&|)]|$)")
TEXT_WORD_RE = re.compile(_TEXT_WORD)

# git's own options come before the subcommand and hide it from the patterns:
# "git -C dir --no-pager reset --hard" is judged as "git reset --hard".
_ARG = r"""(?:"[^"]*"|'[^']*'|\S+)"""
GIT_RE = re.compile(r"""\bgit(?:\.exe)?["']?(?=\s)""")
GIT_OPTION_RE = re.compile(
    r"\s+(?:-c\s+" + _ARG +
    r"|--(?:git-dir|work-tree|namespace|exec-path|config-env)(?:=|\s+)" + _ARG +
    r"|--?[a-z][\w-]*(?:=\S+)?)")

# Commands that put files somewhere. A copy writes to its last path; the
# others change every path they name (a move also empties its source).
COPY_RE = re.compile(r"^(?:cp|copy|xcopy|copy-item|cpi|rsync|scp|install|ln)$")
WRITE_RE = re.compile(
    r"^(?:mv|move|move-item|mi|robocopy|rename-item|rni|ren|remove-item|ri|"
    r"tee|tee-object|set-content|add-content|out-file|new-item|ni|mkdir|md|"
    r"touch|truncate)$")
COPY_TARGET_RE = re.compile(
    r"(?:^|\s)(?:-t|--target-directory|-destination)(?:=|\s)", re.IGNORECASE)
CHANGE_DIR_RE = re.compile(r"^(?:cd|chdir|pushd|set-location|sl)$")
# What may stand in front of the command that does the work.
WRAPPER_RE = re.compile(r"^(?:sudo|doas|cmd|powershell|pwsh|sh|bash|env|"
                        r"xargs|time|nohup|call|/[a-z]|-[\w-]+)$")
SEGMENT_RE = re.compile(r"[;&|\n()]+")
WORD_RE = re.compile(r"""(?:"[^"]*"|'[^']*'|[^\s"'])+""")
# %NAME%, $NAME, ${NAME} and PowerShell's $env:NAME
VARIABLE_RE = re.compile(
    r"%(\w+)%|\$\{(?:env:)?(\w+)\}|\$(?:env:)?(\w+)", re.IGNORECASE)


def _plain_git(low):
    out, pos = [], 0
    for match in GIT_RE.finditer(low):
        if match.start() < pos:
            continue
        out.append(low[pos:match.start()] + "git")
        pos = match.end()
        option = GIT_OPTION_RE.match(low, pos)
        while option:
            pos = option.end()
            option = GIT_OPTION_RE.match(low, pos)
    return "".join(out) + low[pos:]


def _without_text_args(low):
    """The command with the quoted arguments of test runners, searches and
    commit messages emptied, so that words in them are not read as commands."""
    out, pos = [], 0
    for match in TEXT_ARGS_RE.finditer(low):
        if match.start() < pos:
            continue
        out.append(low[pos:match.end()])
        pos = match.end()
        word = ARG_WORD_RE.match(low, pos)
        while word:
            out.append(TEXT_WORD_RE.sub('""', word.group(0)))
            pos = word.end()
            word = ARG_WORD_RE.match(low, pos)
    return "".join(out) + low[pos:]


# Anything that makes a line more than one plain command.
_COMPOUND_RE = re.compile(r"[;&|<>\n`]|\$\(")


def _words(command):
    return re.sub(r"\s+", " ", str(command)).strip().lower()


def _fill_in_paths(text):
    """Replace variables that hold one absolute path, so %USERPROFILE%\\x is
    checked as the path it is."""
    def value(match):
        path = os.environ.get(next(g for g in match.groups() if g), "")
        return (path if os.path.isabs(path) and os.pathsep not in path
                else match.group(0))
    return VARIABLE_RE.sub(value, text)


class CommandPolicy:
    def __init__(self, mode="interactive", workdir=None, allow=()):
        """`allow`: commands the operator approves beforehand. One covers
        itself and itself with more arguments, not a line that goes on with
        another command, and nothing that is denied outright."""
        self.mode = mode
        self.allowed = [_words(command) for command in allow or ()
                        if _words(command)]
        self.workdir_norm = os.path.normcase(os.path.realpath(workdir)) if workdir else None
        self._approved_cache = set()

    def check(self, command):
        cmd = str(command or "")
        low = _without_text_args(
            _plain_git(re.sub(r"\s+", " ", cmd.lower()).strip()))
        cmd = _fill_in_paths(cmd)
        for label, pattern in DENY_PATTERNS:
            if re.search(pattern, low):
                return PolicyDecision(False, reason=label)
        outside_paths = self._outside_paths(cmd)
        for label, pattern in DESTRUCTIVE_PATTERNS:
            if re.search(pattern, low):
                if outside_paths:
                    return PolicyDecision(False, reason="{} targeting path(s) outside the working directory: {}".format(label, ", ".join(outside_paths[:3])))
                return PolicyDecision(needs_approval=True, label=label,
                                      reason=label)
        if any(self._outside_paths(target) for target in REDIRECT_RE.findall(cmd)):
            return PolicyDecision(False, reason="redirection writes outside the working directory")
        written = self._written_outside(cmd)
        if written:
            return PolicyDecision(False, reason="writes outside the working directory: {}".format(", ".join(written[:3])))
        for label, pattern in APPROVAL_PATTERNS:
            if re.search(pattern, low):
                return PolicyDecision(needs_approval=True, label=label,
                                      reason=label)
        return PolicyDecision(True)

    def _written_outside(self, cmd):
        """Paths outside the working directory that a copying, moving or
        writing command in this line would write to."""
        if not self.workdir_norm:
            return []
        here, away = self.workdir_norm, []
        for segment in SEGMENT_RE.split(cmd):
            words = WORD_RE.findall(segment)
            while words:
                if " " in words[0].strip("\"' "):
                    # A whole command in quotes: powershell -c "copy a b"
                    words = WORD_RE.findall(words[0].strip("\"'")) + words[1:]
                elif WRAPPER_RE.match(words[0].strip("\"'").lower()):
                    words = words[1:]
                else:
                    break
            if not words:
                continue
            name = re.split(r"[\\/]", words[0].strip("\"'").lower())[-1]
            name = name[:-4] if name.endswith(".exe") else name
            args = [word.strip("\"'") for word in words[1:]]
            if CHANGE_DIR_RE.match(name):
                target = [a for a in args if a.lower() != "/d"][:1]
                if target:
                    here = os.path.join(here, os.path.expanduser(target[0]))
                    away = ([] if _inside(here, self.workdir_norm)
                            else target)
                continue
            copies = COPY_RE.match(name)
            if away and (copies or WRITE_RE.match(name)
                         or REDIRECT_RE.search(segment)):
                return away
            if copies and not COPY_TARGET_RE.search(segment):
                args = [a for a in args if not a.startswith("-") and not (
                    IS_WINDOWS and re.match(r"^/[\w-]+(:\S*)?$", a))][-1:]
            elif not copies and not WRITE_RE.match(name):
                continue
            outside = [path for arg in args
                       for path in self._outside_paths(arg, here)]
            if outside:
                return outside
        return []

    def _outside_paths(self, text, here=None):
        """Paths named in the command that resolve outside the working
        directory; relative ones start from here (default: the workdir)."""
        if not self.workdir_norm:
            return []
        here = here or self.workdir_norm
        found = []
        for path in ABS_PATH_RE.findall(text):
            # A drive path means nothing off Windows; never count it as inside.
            if not IS_WINDOWS or not _inside(path, self.workdir_norm):
                found.append(path)
        for path in PARENT_PATH_RE.findall(text):
            if not _inside(os.path.join(here, path), self.workdir_norm):
                found.append(path)
        if IS_WINDOWS:
            for path in ROOTED_PATH_RE.findall(text):
                if not _inside(os.path.join(here, path), self.workdir_norm):
                    found.append(path)
        else:
            for path in POSIX_PATH_RE.findall(text):
                if path not in HARMLESS_PATHS and not _inside(
                        os.path.expanduser(path), self.workdir_norm):
                    found.append(path)
        return list(dict.fromkeys(found))

    def approve(self, command):
        if self.mode == "yolo":
            return True
        key = _words(command)
        if key in self._approved_cache or key in self.allowed:
            return True
        if not _COMPOUND_RE.search(key) and any(
                key.startswith(allowed + " ") for allowed in self.allowed):
            return True
        if self.mode != "interactive":
            return False
        try:
            sys.stdout.write("\n[harness] approval required for:\n  {}\napprove? [y/N] ".format(command.strip()))
            sys.stdout.flush()
            answer = input().strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = ""
        if answer in ("y", "yes"):
            self._approved_cache.add(key)
            return True
        return False


def _inside(candidate, workdir_norm):
    norm = os.path.normcase(os.path.realpath(candidate))
    return norm == workdir_norm or norm.startswith(workdir_norm + os.sep)
