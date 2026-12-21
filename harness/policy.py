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
    ("disk/volume tooling", r"\b(format(\.com)?\s+[a-z]:|format-volume|diskpart|bcdedit)\b"),
    ("cipher wipe", r"\bcipher\s+/w\b"),
    ("power control", r"\b(shutdown|restart-computer|stop-computer|logoff)(\.exe)?\b"),
    ("registry modification", r"\breg(\.exe)?\s+(add|delete|import|restore|load|unload|save|compare|copy)\b"),
    ("service/task/user control", r"\b(sc(\.exe)?\s+(delete|config|stop)|set-service|schtasks(\.exe)?\s+(create|delete|change))\b"),
    ("user/group management", r"\bnet(\.exe)?\s+(user|localgroup)\s+\S+\s+/"),
    ("disk/volume tooling", r"\b(mkfs(\.\w+)?|wipefs)\b|\bdd\b[^|\n]*\bof=/dev/"),
    ("power control", r"(?:^|[;&|(]\s*)(?:sudo\s+)?(?:reboot|poweroff|halt)\b"),
]

DESTRUCTIVE_PATTERNS = [
    ("recursive delete", r"\b(remove-item|ri)\b[^|\n]*-(recurse|force)\b|\b(rm|rmdir|rd|del|erase)\b"),
    ("file truncation", r"\bclear-content\b"),
    ("history rewrite", r"\bgit\s+(reset\s+--hard|clean\s+-[fdx]|filter-branch|push\s+.*(--force|-f))\b"),
    ("checkout discard", r"\bgit\s+(checkout\s+--|restore)\b"),
    ("recursive permission change", r"\b(chmod|chown)\b[^|\n]*\s-\w*r"),
]

APPROVAL_PATTERNS = [
    ("git history mutation", r"\bgit\s+(reset|rebase|cherry-pick|tag|branch)\b"),
    ("git commit by agent", r"\bgit\s+commit\b"),
    ("git push", r"\bgit\s+push\b"),
    ("package install", r"\b(pip3?|python3?(\.\d+)?\s+-m\s+pip|conda|npm|yarn|pnpm|bun|gem|cargo|dotnet|composer|mvn)\b[^|\n]*\b(install|add|sync|publish)\b"),
    ("remote script execution", r"\|( ?iex|invoke-expression|sh|bash|pwsh|powershell)\b|\binvoke-expression\b|\biex\b"),
    ("privileged command", r"(?:^|[;&|(]\s*)(?:sudo|doas)\b"),
]

IS_WINDOWS = os.name == "nt"

# Windows drive/UNC paths, with either slash; "https://..." is not a drive.
ABS_PATH_RE = re.compile(r'(?<![a-z0-9])[a-z]:[\\/][^\s"\'|;&<>]*|\\\\[^\s"\'|;&<>]+', re.IGNORECASE)
# POSIX absolute or home-relative paths at the start of a shell word.
POSIX_PATH_RE = re.compile(r'(?:^|(?<=[\s="\'(<>|;&]))~?/[^\s"\'|;&<>()]*')
# Any shell word with a ".." in it; resolved against the working directory.
PARENT_PATH_RE = re.compile(r'[^\s"\'|;&<>()=,]*\.\.[^\s"\'|;&<>()=,]*')
REDIRECT_RE = re.compile(r'>>?\s*["\']?([^\s"\'|;&<>]+)')
HARMLESS_PATHS = {"/dev/null", "/dev/stdout", "/dev/stderr", "/dev/zero"}


class CommandPolicy:
    def __init__(self, mode="interactive", workdir=None):
        self.mode = mode
        self.workdir_norm = os.path.normcase(os.path.realpath(workdir)) if workdir else None
        self._approved_cache = set()

    def check(self, command):
        cmd = str(command or "")
        low = re.sub(r"\s+", " ", cmd.lower()).strip()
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
        for label, pattern in APPROVAL_PATTERNS:
            if re.search(pattern, low):
                return PolicyDecision(needs_approval=True, label=label,
                                      reason=label)
        return PolicyDecision(True)

    def _outside_paths(self, text):
        """Paths named in the command that resolve outside the working directory."""
        if not self.workdir_norm:
            return []
        found = []
        for path in ABS_PATH_RE.findall(text):
            # A drive path means nothing off Windows; never count it as inside.
            if not IS_WINDOWS or not _inside(path, self.workdir_norm):
                found.append(path)
        for path in PARENT_PATH_RE.findall(text):
            if not _inside(os.path.join(self.workdir_norm, path), self.workdir_norm):
                found.append(path)
        if not IS_WINDOWS:
            for path in POSIX_PATH_RE.findall(text):
                if path not in HARMLESS_PATHS and not _inside(
                        os.path.expanduser(path), self.workdir_norm):
                    found.append(path)
        return list(dict.fromkeys(found))

    def approve(self, command):
        if self.mode == "yolo":
            return True
        key = re.sub(r"\s+", " ", str(command)).strip().lower()
        if key in self._approved_cache:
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
