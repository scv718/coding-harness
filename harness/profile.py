"""Project profile loader (.project-agent.toml) for per-project behaviour."""
import os

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        tomllib = None


def load_toml(path):
    if tomllib is None:
        raise RuntimeError(
            "reading {} needs Python 3.11+ (or `pip install tomli` on "
            "3.10)".format(path))
    with open(path, "rb") as fh:
        return tomllib.load(fh)


class Profile:
    def __init__(self, path, data):
        self.path = path
        self.test_commands = [str(c) for c in data.get("test_commands", [])
                              if str(c).strip()]
        if os.name == "nt" and any("\n" in c.strip()
                                   for c in self.test_commands):
            raise ValueError("test_commands has an entry of several lines; "
                             "cmd.exe would run only its first line. Make "
                             "each line an entry of its own")
        self.rules_files = [str(f) for f in data.get("rules_files", [])]
        self.env = {str(k): str(v) for k, v in data.get("env", {}).items()}
        self.enforce_tests = bool(data.get("enforce_tests", True))
        self.fallback_encodings = [str(e) for e in
                                   data.get("fallback_encodings", [])]

    def prompt_section(self, default_workdir):
        base = getattr(self, "workdir", None) or default_workdir
        parts = []
        if self.test_commands:
            parts.append("Verification commands (run these before task_complete):")
            parts.extend("- {}".format(c) for c in self.test_commands)
        inside = [os.path.normcase(os.path.realpath(folder)) + os.sep
                  for folder in (base, default_workdir)]
        for rel in self.rules_files[:8]:
            full = os.path.realpath(os.path.join(base, rel))
            # The profile comes with the project, so it does not get to put
            # files from elsewhere on this machine into the prompt.
            if not os.path.normcase(full).startswith(tuple(inside)):
                parts.append("Rule file {}: not read, it is outside the "
                             "project".format(rel))
                continue
            try:
                with open(full, "r", encoding="utf-8-sig") as fh:
                    text = fh.read(4000)
            except (OSError, UnicodeError) as exc:
                parts.append("Rule file {}: unreadable ({})".format(rel, exc))
                continue
            note = "" if len(text) < 4000 else "\n[truncated at 4000 chars]"
            parts.append("--- rules from {} ---{}\n{}".format(rel, note, text))
        if len(parts) == 0:
            return ""
        return "\n\nPROJECT PROFILE:\n" + "\n".join(parts)


def load_profile(workdir, explicit_path=None):
    path = explicit_path or os.path.join(workdir, ".project-agent.toml")
    if not os.path.isfile(path):
        if explicit_path:
            raise FileNotFoundError("profile not found: {}".format(explicit_path))
        return None
    data = load_toml(path)
    profile = Profile(path, data if isinstance(data, dict) else {})
    profile.workdir = os.path.dirname(os.path.realpath(path))
    return profile
