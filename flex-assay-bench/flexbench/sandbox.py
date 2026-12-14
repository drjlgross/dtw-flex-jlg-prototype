"""Run protocol code that an agent may have written: no network, and no file writes outside one private folder.

Analyzing or simulating a protocol runs its Python. A protocol an agent wrote could otherwise post to the robot,
write a go token or read keys from the environment. wrap() puts the child process in the operating system's
sandbox (sandbox-exec on macOS, bwrap on Linux); child_env() gives it a short environment with no keys and its
home, temp and Opentrons config folders inside the private folder.

  wrap(cmd, workdir)      the command inside the sandbox, or None when this computer has none
  child_env(workdir)      the environment for the child
  available()             the sandbox this computer has: "sandbox-exec", "bwrap" or None
"""
from __future__ import annotations

import os
import pathlib
import shutil
import sys

KEEP = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "PYTHONPATH", "SYSTEMROOT")


def available() -> str | None:
    if sys.platform == "darwin" and pathlib.Path("/usr/bin/sandbox-exec").exists():
        return "sandbox-exec"
    if sys.platform.startswith("linux") and shutil.which("bwrap"):
        return "bwrap"
    return None


def _profile(workdir: str) -> str:
    q = workdir.replace("\\", "\\\\").replace('"', '\\"')
    return ("(version 1)(allow default)(deny network*)(deny file-write*)"
            f'(allow file-write* (subpath "{q}") (literal "/dev/null") (literal "/dev/zero") '
            '(literal "/dev/dtracehelper") (regex #"^/dev/tty") (regex #"^/dev/fd/"))')


def wrap(cmd: list, workdir) -> list | None:
    """cmd run with no network and writes only inside workdir (resolved), or None with no sandbox here."""
    w = os.path.realpath(str(workdir))
    kind = available()
    if kind == "sandbox-exec":
        return ["/usr/bin/sandbox-exec", "-p", _profile(w), *map(str, cmd)]
    if kind == "bwrap":
        return [shutil.which("bwrap"), "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--bind", w, w,
                "--unshare-net", "--die-with-parent", "--chdir", w, *map(str, cmd)]
    return None


def child_env(workdir) -> dict:
    """A short environment: no API keys or tokens; home, temp and the Opentrons config folder in workdir."""
    w = os.path.realpath(str(workdir))
    env = {k: os.environ[k] for k in KEEP if k in os.environ}
    env.update(HOME=w, TMPDIR=w, OT_API_CONFIG_DIR=w, PYTHONDONTWRITEBYTECODE="1")
    return env
