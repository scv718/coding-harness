"""Where the git program is."""
import os

_found = {}


def git_path():
    """Full path of the git on PATH, or "git" when there is none.

    Windows looks in the current folder before PATH, so a git.exe or git.bat
    that came with a project would run in place of git. Folders on PATH that
    are relative ("." and the like) are passed over for the same reason."""
    path = os.environ.get("PATH", "")
    if path not in _found:
        name = "git.exe" if os.name == "nt" else "git"
        _found[path] = "git"
        for folder in path.split(os.pathsep):
            folder = folder.strip('"')
            full = os.path.join(folder, name)
            if os.path.isabs(folder) and os.path.isfile(full) \
                    and os.access(full, os.X_OK):
                _found[path] = full
                break
    return _found[path]
