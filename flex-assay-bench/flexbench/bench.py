"""Run every policy on the same held-out cases and collect scores.

Every policy (the deterministic baseline, the naive and oracle references, and
any model behind an external command) answers the same packets with the same
budget: one extra experiment. The baseline's thresholds were set on seeds 1
and 2; the held-out seeds below were not used to tune anything.

For paid model runs, run() makes up to `jobs` model calls at once, asks each
case `repeats` times, appends every finished row to a JSON-lines file as soon
as it lands (resume picks an interrupted run up where it stopped and asks again
a row that answered an older packet; retry_invalid also asks again the calls
that got no answer from the model) and starts no new call once the finished
calls cost `max_cost_usd`. A run with a rows file holds run.lock beside it, so
a second run on the same folder stops before any call. estimate() sizes a run
in requests, tokens and dollars without sending anything.
"""
from __future__ import annotations

import collections
import errno
import hashlib
import importlib
import json
import math
import os
import pathlib
import re
import shlex
import shutil
import statistics
import sys
import textwrap
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

try:
    import fcntl
except ImportError:         # Windows: the pid in run.lock decides, and a killed run's lock is deleted by hand
    fcntl = None

from . import __version__, cases, policies, score
from .decision_prompt import key_ok
from .design import Config, build

HELD_OUT_SEEDS = (101, 102, 103, 104)
CASE_ASSAYS = ("ip1", "camp_gs", "camp_gi", "barr")

BUILTIN = {
    "baseline": {"label": "Deterministic baseline", "version": f"flexbench {__version__} rules",
                 "role": "contender"},
    "naive": {"label": "Naive (always genuine)", "version": f"flexbench {__version__}", "role": "floor"},
    "oracle": {"label": "Oracle (reads the hidden cause)", "version": f"flexbench {__version__}",
               "role": "ceiling"},
}
# models named in the plan; they run only through an external command (see adapters/)
PLANNED_MODELS = {"opus-5.5": "Claude Opus 5.5", "astra-6.2": "Astra 6.2"}

METRICS = ("fault_call", "localization", "next_choice", "recovery", "overall")
# what a row read back from a rows file needs before resume or summarize can use it
ROW_KEYS = ("case_id", "assay", "kind", "is_fault", "policy", "version", "latency_s", "cost_usd", "decision")


def make_cases(assays=CASE_ASSAYS, seeds=HELD_OUT_SEEDS, fmt: str = "96") -> list[dict]:
    out = []
    for a in assays:
        plan = build(Config(assay=a, fmt=fmt, pipette="p1000" if fmt == "96" else "p50"))
        for s in seeds:
            for k in cases.KINDS:
                out.append(cases.make_case(plan, k, s))
    return out


def _row(c: dict, name: str, version: str, d: dict, latency_s, cost_usd, repeat: int = 0,
         extra: dict | None = None) -> dict:
    s = score.score(c, d)
    h = c["hidden"]
    return {"case_id": c["packet"]["case_id"], "assay": c["packet"]["assay"], "kind": h["kind"],
            "is_fault": h["is_fault"], "policy": name, "repeat": repeat, "version": version,
            "latency_s": latency_s, "cost_usd": cost_usd, **(extra or {}), "decision": d, **s}


def packet_sha(p: dict) -> str:
    """A short sha256 of the packet a model command is sent (policies.model_packet). Every model row
    keeps it as packet_sha256, so a resume can tell an answer to an older packet."""
    return hashlib.sha256(json.dumps(policies.model_packet(p), sort_keys=True).encode()).hexdigest()[:16]


def _name(v) -> str | None:
    """A model name as text: a string as it is, a number as text (1e999 put Infinity into
    summary.json); None for null, true, false, a list or an object, which name no model."""
    if isinstance(v, str):
        return v
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return str(v)
    return None


def _model_row(c: dict, name: str, d: dict, repeat: int) -> dict:
    """A model's row: version is the model the decision says answered; tokens when it reports them;
    packet_sha256 names the packet it answered (packet_sha)."""
    extra = {"packet_sha256": packet_sha(c["packet"])}
    served = _name(d.get("model", "unknown"))
    if "model" in d:
        extra["model_served"] = served
    for k in ("input_tokens", "output_tokens"):
        if k in d:
            extra[k] = d[k]
    return _row(c, name, served, d, d.get("latency_s"), d.get("cost_usd"), repeat, extra)


def _number(x) -> bool:
    """A real int or float a float can hold: not a bool, not NaN, not infinite, not an int too big
    for a float (JSON allows an int of any length, and a model command may print one)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    try:
        return math.isfinite(x)
    except OverflowError:
        return False


def _finite(x):
    """x when a float can hold it, else None: totals of numbers a model command reported can pass a float."""
    return x if _number(x) else None


def _total(xs: list):
    """The sum of numbers a float can each hold; None when the sum is past what a float holds (a sum of
    big ints stays an exact int, and adding a float to it raises OverflowError)."""
    try:
        return _finite(sum(xs))
    except OverflowError:
        return None


def _json_safe(x):
    """x with every NaN or infinite float as None: JSON.parse and jq refuse them."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return x


def _cost(x) -> float:
    """A row's cost as the cap counts it; 0 when the model reported none (or nonsense)."""
    return float(x) if _number(x) and x >= 0 else 0.0


def _to_stderr(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------- model commands

_ENV_SETTING = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
# the repo's model adapters; each names the variable that holds its API key in API_KEY_ENV
KEY_ADAPTERS = ("flexbench.claude_policy", "flexbench.openai_policy")


class ApiKeyError(ValueError):
    """A repo adapter with calls to make would run without a key it can send (check_keys)."""


def _key_problem(cmd: str) -> str | None:
    """Why the API key a repo adapter run by cmd reads cannot be sent; None when it can, or when
    the command is not checked.

    Only a command whose program is python itself (or the Windows launcher py) is checked: one that
    starts with any other word (env, op run, uv run, caffeinate) is not, as a wrapper may set the key
    for it out of the bench's sight. A dry run
    sends nothing, so it needs no key. The key is trimmed as the adapter trims it, then held to the
    rule both adapters apply before sending (decision_prompt.key_ok). The adapter module is
    imported as estimate() imports it. The text names the variable, never the value."""
    try:
        argv = shlex.split(cmd)
    except ValueError:
        return None
    if not argv or not _program_word(argv[0], first=True):
        return None
    mod_name, args = _module_args(cmd)
    # argparse also takes a start of an option, such as --dry
    if mod_name not in KEY_ADAPTERS or any(len(a) > 2 and "--dry-run".startswith(a) for a in args):
        return None
    var = getattr(importlib.import_module(mod_name), "API_KEY_ENV", None)
    if not isinstance(var, str):
        return None
    key = os.environ.get(var, "").strip()
    if not key:
        return (f"{var} is not set, so every answer would be invalid at $0; set it in the environment "
                "(or add --dry-run to the command to send nothing)")
    if not key_ok(key):
        return (f"{var} holds characters an HTTP header cannot carry (a line break, a space, a tab or another "
                "control character inside it, or a non-ASCII character such as a curly quote), so nothing "
                "would be sent and every answer would be invalid at $0; set it again")
    return None


def check_keys(models: dict[str, str] | None) -> None:
    """Raise ApiKeyError for a model whose command runs flexbench.claude_policy or
    flexbench.openai_policy itself, without --dry-run, while its API key variable is not set or
    holds characters an HTTP header cannot carry (_key_problem). run() asks this before a new run
    for every model and, on resume, once the rows are read back, only for the models with calls
    left. The message names the variable, never a value."""
    for name, cmd in (models or {}).items():
        problem = _key_problem(cmd)
        if problem:
            raise ApiKeyError(f"model {name!r}: {problem}")


def check_commands(models: dict[str, str] | None, programs: bool = True, keys: bool = True) -> None:
    """Raise ValueError, before any call, for a model command that cannot start or a taken name.

    programs: also check that each command's program exists. A command that cannot start
    writes an invalid row for every case, and resume counts a written row as done. Messages
    never repeat a NAME=value setting: it may hold an API key.
    keys: also check_keys() (ApiKeyError, a ValueError): a command running
    flexbench.claude_policy or flexbench.openai_policy itself, without --dry-run, needs its API
    key variable set to a key an HTTP header can carry; without one every answer is invalid at
    $0."""
    for name, cmd in (models or {}).items():
        if name in BUILTIN:
            raise ValueError(f"model name {name!r} is a built-in policy; pick another name")
        try:
            argv = shlex.split(cmd)
        except ValueError as e:
            raise ValueError(f"model {name!r}: its command does not split into words ({e})") from None
        if not argv:
            raise ValueError(f"model {name!r}: empty command")
        if _ENV_SETTING.match(argv[0]):
            raise ValueError(f"model {name!r}: the command starts with a NAME=value setting; "
                             "set it in the environment instead")
        if programs and shutil.which(argv[0]) is None:
            raise ValueError(f"model {name!r}: no program {argv[0]!r} (not on PATH, or not executable)")
        if keys:
            check_keys({name: cmd})


# ----------------------------------------------------------------------------- run lock

LOCK_NAME = "run.lock"
_THIS_THREAD = threading.local()


class RunLocked(RuntimeError):
    """The folder's run.lock is held by a bench run that is still going (or cannot be locked)."""


def _held() -> dict:
    """Run locks this thread holds: lock path -> [how many times it took it, its fd (None without fcntl)]."""
    if not hasattr(_THIS_THREAD, "held"):
        _THIS_THREAD.held = {}
    return _THIS_THREAD.held


def _lock_pid(text: str) -> int | None:
    """The pid a lock file starts with; None when it starts with none, or with more digits than a pid
    can have (int() refuses a string of over 4300 digits)."""
    words = text.split()
    ok = words and words[0].isascii() and words[0].isdigit() and len(words[0]) <= 20
    return int(words[0]) if ok else None


def _writable(folder: pathlib.Path) -> bool:
    """Whether this user may make files in this folder."""
    return os.access(folder, os.W_OK | os.X_OK)


def _read_only_fs(folder: pathlib.Path) -> bool:
    """Whether the folder is on a file system mounted read-only (False where the system cannot say)."""
    try:
        return bool(os.statvfs(folder).f_flag & os.ST_RDONLY)
    except (AttributeError, OSError):
        return False


def _is_dir(p: pathlib.Path) -> bool:
    """p.is_dir(), and False where this user may not look (a folder on the way it may not open)."""
    try:
        return p.is_dir()
    except OSError:
        return False


def _not_a_folder(p: pathlib.Path) -> bool:
    """Whether something that is not a folder stands where one goes: a file, a device, or a link to
    nowhere or to itself. A folder another run made since the last look is not one, nor is a link to a
    folder this user may not open (taking the lock then says what failed)."""
    if not os.path.lexists(p) or _is_dir(p):
        return False
    try:
        os.stat(p)
    except PermissionError:
        return False
    except OSError:
        return True             # a link to nowhere, or a loop
    return True


def _pid_alive(pid: int) -> bool:
    """Whether a process with this pid is running (another user's counts as running). The lock without
    fcntl (Windows) decides by it; with fcntl it only tells a run that has just taken over a stale lock,
    and not yet written its pid, from a run that is going."""
    if pid <= 0:
        return False
    if os.name == "nt":     # os.kill would stop the process there: a killed run's lock is deleted by hand
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OverflowError, ValueError):     # more than a pid can be: no process has it
        return False
    return True


def _same_file(fd: int, path: pathlib.Path) -> bool:
    """Whether fd is still the file at path (a run that ends removes run.lock while it holds it)."""
    try:
        a, b = os.fstat(fd), os.stat(path)
    except FileNotFoundError:
        return False
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)


class RunLock:
    """One bench run per folder: run.lock beside the rows file (OUT/bench/run.lock).

    A second run on the same folder would rename the first run's live rows.jsonl and overwrite its
    scores.jsonl and summary.json, so acquire() raises RunLocked while another run holds the lock.
    The lock is flock(LOCK_EX | LOCK_NB) on the file: the system lets go of it when its process ends,
    even by kill -9, so who holds it is never guessed from a pid. The file holds the holder's pid for
    the message; a run that finds the lock held with no running pid in the file looks again a few
    times first (a run taking over a stale lock writes its pid just after). A run that ends removes
    the file, so a file found unlocked was left by a killed run: it is taken over, said in one line.
    A folder this user may not write, a run.lock it may not open or remove, or any other error taking
    it (an --out that is not a folder, a full disk) stops a run in one line too.
    Without fcntl (Windows) the file is created with O_CREAT | O_EXCL
    and the pid in it decides; there a killed run's run.lock is deleted by hand. The thread that holds
    the lock can take it again (cmd_bench holds it through save(), and bench.run takes it too); the
    outermost release() removes the file while it still holds the lock. Use it in a with block or
    release it in a finally, so Ctrl-C releases it too."""

    def __init__(self, rows_path, notice=None):
        self.path = pathlib.Path(rows_path).with_name(LOCK_NAME)
        self.notice = notice or _to_stderr
        try:
            self._key = str(self.path.resolve())
        except (OSError, RuntimeError):     # a link loop, a working folder since deleted: _take says so
            self._key = str(self.path)

    def __enter__(self) -> RunLock:
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()

    def acquire(self) -> RunLock:
        held = _held()
        if self._key in held:
            held[self._key][0] += 1
        else:
            held[self._key] = [1, self._take()]
        return self

    def release(self) -> None:
        held = _held()
        entry = held.get(self._key)
        if entry is None:
            return                      # this thread does not hold it
        if entry[0] > 1:
            entry[0] -= 1
            return
        del held[self._key]
        fd = entry[1]
        try:
            if fd is not None:
                if _same_file(fd, self.path):
                    self.path.unlink()  # while still holding it, so another run's lock is never removed
            elif _lock_pid(self.path.read_text(encoding="ascii", errors="replace")) == os.getpid():
                self.path.unlink()
        except OSError:
            pass                        # gone already: nothing to remove
        finally:
            if fd is not None:
                os.close(fd)            # lets go of the flock

    def _read(self) -> str:
        """The lock file's text. A run that has just taken the lock writes its pid a moment later."""
        for _ in range(20):
            text = self.path.read_text(encoding="ascii", errors="replace")
            if text.strip():
                break
            time.sleep(0.05)
        return text

    def _locked(self, pid: int | None) -> RunLocked:
        who = f"pid {pid}" if pid is not None else "its pid not written yet"
        return RunLocked(f"{self.path} is held by a bench run that is still going ({who}); 2 runs in one "
                         "folder overwrite each other's rows and scores. Give this run its own --out")

    def _cannot_remove(self, e: OSError) -> RunLocked:
        return RunLocked(f"cannot remove {self.path}, which a run that is not running left ({e.strerror}): "
                         "remove it by hand (unlock it first if it is locked), or give this run its own --out")

    def _take(self) -> int | None:
        """Take the lock: flock (returns the open fd, which holds it) or, without fcntl, the pid file
        (returns None). A folder this user may not write stops the run in one line before any file is
        touched (a run.lock a killed run left there would be taken over, and then no row could be
        written), and so do a run.lock this user may not open and any other error (an --out that
        names a file, a full disk)."""
        ways = (self.path.parent, *self.path.parent.parents)
        k = next((i for i, p in enumerate(ways) if _is_dir(p)), None)
        if k is None:
            raise RunLocked(f"cannot take {self.path}: no folder on the way to it can be reached (a drive or "
                            "share that is not there, or a working folder this user may not open); give this "
                            "run an --out it can write")
        folder = ways[k]
        if k and _not_a_folder(ways[k - 1]):       # a file, or a link to nowhere, where a folder goes
            raise RunLocked(f"cannot take {self.path}: {ways[k - 1]} is not a folder; give this run another --out")
        try:
            if _writable(folder):
                return self._take_flock() if fcntl is not None else self._take_pid_file()
        except PermissionError as e:
            if os.path.lexists(self.path) and _writable(folder):     # the folder is fine: run.lock is not
                raise RunLocked(f"cannot open {self.path} ({e.strerror}): another user's run may hold it; "
                                "if no bench run is going, delete it, or give this run its own --out") from None
            if _writable(folder):
                raise RunLocked(f"cannot take {self.path} ({e.strerror}); give this run another --out") from None
        except OSError as e:
            if e.errno != errno.EROFS:      # an --out that names a file, a full disk: one line, not a traceback
                raise RunLocked(f"cannot take {self.path} ({e.strerror}); give this run another --out") from None
        why = "is on a read-only file system" if _read_only_fs(folder) else "is a folder this user may not write"
        raise RunLocked(f"cannot take {self.path}: {folder} {why}; give this run an --out it can write")

    def _take_flock(self) -> int:
        """flock run.lock and write this run's pid into it; returns the open fd, which holds the lock."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        left = None                     # what the file held when a run that is not running left it
        for attempt in range(5):        # the file can come and go while another run starts or ends
            try:
                fd, made = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o644), True
            except FileExistsError:
                try:
                    fd, made = os.open(self.path, os.O_RDWR), False
                except FileNotFoundError:
                    continue            # removed meanwhile by the run that held it
                except PermissionError:
                    # a file this user may not write (0444, as cp -p or an archive can leave it): flock works on a
                    # read-only fd too, and a file no process holds is removed below and made again
                    try:
                        fd, made = os.open(self.path, os.O_RDONLY), None
                    except FileNotFoundError:
                        continue
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                try:
                    text = self._read()
                except FileNotFoundError:
                    continue            # released meanwhile
                pid = _lock_pid(text)
                if attempt < 4 and (pid is None or not _pid_alive(pid)):
                    time.sleep(0.05)    # a run taking over a stale lock holds it before its pid is in
                    continue
                raise self._locked(pid) from None
            except OSError as e:
                os.close(fd)
                raise RunLocked(f"cannot lock {self.path} ({e.strerror}); give this run an --out on a "
                                "local disk") from None
            try:
                if not _same_file(fd, self.path):
                    os.close(fd)        # the run that held it removed it as it ended: lock the new file
                    continue
                if not made:            # a run that ends removes the file: this one was left by a killed run
                    left = os.read(fd, 4096)
                if made is None:        # read-only: removed while locked, then made again
                    try:
                        self.path.unlink()
                    except PermissionError as e:    # a locked file; another user's, in a sticky folder
                        raise self._cannot_remove(e) from None
                    os.close(fd)
                    continue
                os.lseek(fd, 0, os.SEEK_SET)
                os.ftruncate(fd, 0)
                os.write(fd, f"{os.getpid()}\n".encode("ascii"))
                if left is not None:
                    pid = _lock_pid(left.decode("ascii", "replace"))
                    self.notice(f"{self.path.name}: took over the lock of a run that is not running "
                                f"({f'pid {pid}' if pid is not None else 'no pid'}; killed?)")
            except BaseException:
                os.close(fd)
                raise
            return fd
        raise RunLocked(f"could not take {self.path}: it kept changing (another bench run starting?)")

    def _remove_if_same(self, text: str) -> bool:
        """Remove a lock nobody runs under, unless another run replaced it since it was read."""
        try:
            if self.path.read_text(encoding="ascii", errors="replace") != text:
                return False
        except FileNotFoundError:
            return False
        try:
            self.path.unlink()
        except FileNotFoundError:
            return False
        except PermissionError as e:
            raise self._cannot_remove(e) from None
        return True

    def _take_pid_file(self) -> None:
        """Without fcntl: create the file with O_EXCL; a file whose pid is not running is taken over."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stale = None                    # what a lock left by a killed run held, once removed here
        for _ in range(5):              # the file can come and go while another run starts or ends
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                try:
                    text = self._read()
                except FileNotFoundError:
                    continue            # released meanwhile
                pid = _lock_pid(text)
                if pid is not None and _pid_alive(pid):
                    raise RunLocked(
                        f"{self.path} is held by a bench run that is still going (pid {pid}); 2 runs in one "
                        f"folder overwrite each other's rows and scores. Give this run its own --out (if no "
                        f"bench run is going, delete {self.path})") from None
                if self._remove_if_same(text):
                    stale = f"pid {pid}" if pid is not None else "no pid"
                continue
            with os.fdopen(fd, "w", encoding="ascii") as f:
                f.write(f"{os.getpid()}\n")
            if stale:
                self.notice(f"{self.path.name}: took over the lock of a run that is not running ({stale}; "
                            "killed?)")
            return None
        raise RunLocked(f"could not take {self.path}: it kept changing (another bench run starting?)")


# ----------------------------------------------------------------------------- rows file

class Rows(list):
    """What run() returns: the rows, a plain list to every caller, plus
    skipped: model calls the cost cap kept from starting, as {"case_id", "policy", "repeat"}
    resumed: how many model rows were read back from rows_path and used as they were
    retried: how many model calls were asked again, because their row got no answer (retry_invalid)
        or answered an older packet (its packet_sha256 differs)
    stale: how many model rows read back answered an older packet (asked again, or kept below)
    kept: model calls to ask again that the cost cap kept from starting, as {"case_id", "policy",
        "repeat", "why"}: their old rows are back in rows_path and count, as before the run
    replaced_file: the file the rows to ask again were moved to (rows.replaced-YYYYMMDD-HHMMSS.jsonl;
        it keeps a copy of a kept row too), or None
    replaced_cost_usd: what the rows asked again had cost (the cost cap counts it; None past a float)"""

    def __init__(self, rows=(), skipped=(), resumed: int = 0, retried: int = 0, replaced_file=None,
                 replaced_cost_usd: float = 0.0, stale: int = 0, kept=()):
        super().__init__(rows)
        self.skipped = list(skipped)
        self.resumed = resumed
        self.retried = retried
        self.replaced_file = replaced_file
        self.replaced_cost_usd = replaced_cost_usd
        self.stale = stale
        self.kept = list(kept)


def _usable(r) -> bool:
    if not isinstance(r, dict) or not all(k in r for k in ROW_KEYS):
        return False
    if not (isinstance(r["case_id"], str) and isinstance(r["policy"], str) and isinstance(r["decision"], dict)):
        return False
    rep = r.get("repeat", 0)
    if not isinstance(rep, int) or isinstance(rep, bool) or rep < 0:
        return False
    return all(_number(r.get(m)) for m in METRICS)


def load_rows(path) -> tuple[list[dict], int]:
    """The rows in a rows file, and how many lines are not a usable row (for example a last
    line cut off when a run was killed). A row without "repeat" is repeat 0."""
    rows, bad = [], 0
    with open(path, encoding="utf-8", errors="replace", newline="\n") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if not _usable(r):
                bad += 1
                continue
            r.setdefault("repeat", 0)
            rows.append(r)
    return rows, bad


def _free_name(path: pathlib.Path, tag: str) -> pathlib.Path:
    """rows.TAG.jsonl beside path, or rows.TAG-1.jsonl, rows.TAG-2.jsonl, ... when that is taken."""
    new, i = path.with_name(f"{path.stem}.{tag}{path.suffix}"), 1
    while new.exists():
        new, i = path.with_name(f"{path.stem}.{tag}-{i}{path.suffix}"), i + 1
    return new


def _keep_aside(path: pathlib.Path, notice) -> None:
    """A new run never overwrites model rows (they cost money): a file holding any is renamed. Rows a
    stopped run had moved aside to ask again go back into it first (_put_back), so it is kept whole."""
    _put_back(path, notice)
    if not path.exists() or path.stat().st_size == 0:
        return
    rows, bad = load_rows(path)
    paid = sum(r["policy"] not in BUILTIN for r in rows)
    if not paid and not bad:
        return              # built-in rows only: cheap to make again, so the file starts over
    new = _free_name(path, time.strftime("%Y%m%d-%H%M%S"))
    path.rename(new)
    notice(f"{path.name} held {paid} model rows from an earlier run: kept it as {new.name} "
           f"(resume continues a run instead of starting a new one)")


def _read_back(path: pathlib.Path, cases_: list[dict], models: dict, repeats: int, notice) -> dict:
    """Rows already in the file that belong to this run, by (case_id, policy, repeat)."""
    if not path.exists():
        notice(f"resume: no {path.name} yet; starting a new run")
        return {}
    rows, bad = load_rows(path)
    ids = {c["packet"]["case_id"] for c in cases_}
    stored, dup, other = {}, 0, 0
    for r in rows:
        key = (r["case_id"], r["policy"], r["repeat"])
        if r["policy"] in BUILTIN:
            ours = r["repeat"] == 0
        else:
            ours = r["policy"] in models and r["repeat"] < repeats
        if not ours or r["case_id"] not in ids:
            other += 1
        elif key in stored:
            dup += 1        # the first answer counts; a second copy is never used
        else:
            stored[key] = r
    n_model = sum(1 for k in stored if k[1] not in BUILTIN)
    msg = f"resume: read back {len(stored)} rows from {path.name} ({n_model} model rows)"
    if bad:
        msg += f"; {bad} unreadable lines skipped"
    if dup:
        msg += f"; {dup} repeated rows ignored"
    if other:
        msg += f"; {other} rows of other cases, policies or repeats left in the file, not used"
    notice(msg)
    return stored


# what marks a call no_answer, as the notices and the --retry-invalid help say it
NO_ANSWER_CAUSES = ("a dry run, no key, an API or network error, a timeout, a command that could not start, "
                    "printed nothing, or exited with an error without printing a decision")


def _no_answer(r: dict) -> bool:
    """A row whose call got no answer from the model: an invalid call marked no_answer, by the model
    adapter (a dry run, no key, an HTTP or network error, a timeout, bad input) or by
    policies.external (no answer in time, a command that could not start, printed nothing, or exited
    with an error without printing a decision). A model's own invalid answer (not JSON, the wrong
    shape, a refusal, cut off at the output cap, also output that is not a decision from a command
    that exited 0) has no mark."""
    d = r.get("decision")
    return isinstance(d, dict) and d.get("no_answer") is True and d.get("call") not in ("genuine", "handling_error")


def _line_row(raw: bytes):
    """The JSON value on one raw line of a rows file, or None."""
    try:
        return json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        return None


def _move_aside(path: pathlib.Path, keys: set) -> pathlib.Path:
    """Move every row of these (case_id, policy, repeat) keys out of the rows file into
    rows.replaced-YYYYMMDD-HHMMSS.jsonl beside it; every other line stays as it was. rows.pending
    names the side file first (_pending_mark), then the side file is written and the rows file
    replaced in one step, so no row is ever lost."""
    keep, moved = [], []
    with open(path, "rb") as f:
        for raw in f:
            r = _line_row(raw)
            if _usable(r) and (r["case_id"], r["policy"], r.get("repeat", 0)) in keys:
                moved.append(raw if raw.endswith(b"\n") else raw + b"\n")
            else:
                keep.append(raw)
    side, tmp = _free_name(path, "replaced-" + time.strftime("%Y%m%d-%H%M%S")), path.with_name(path.name + ".tmp")
    mark = _pending_mark(path)
    named = mark.read_bytes() if mark.is_file() else b""   # empty: each run puts back and removes it first
    if named and not named.endswith(b"\n"):
        named += b"\n"
    for target, data in ((mark, named + side.name.encode("utf-8") + b"\n"), (side, b"".join(moved)),
                         (tmp, b"".join(keep))):
        with open(target, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    os.replace(tmp, path)
    return side


def _pending_mark(path: pathlib.Path) -> pathlib.Path:
    """rows.pending beside the rows file. A run that moves rows aside names the side file in it first
    and removes it when the run ends; while it is there, rows of that side file may have no new row
    yet (the run was stopped: Ctrl-C, kill -9, a crash)."""
    return path.with_name(f"{path.stem}.pending")


def pending_text(path) -> str | None:
    """What rows.pending beside this rows file holds, or None without one. Read once: a run removes it
    when it ends."""
    try:
        return _pending_mark(pathlib.Path(path)).read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return None


def _blank(path: pathlib.Path) -> bool:
    """Whether a rows file is gone or holds only white space, after any byte-order mark (deleted, or
    emptied by hand: PowerShell's > writes a mark)."""
    try:
        with open(path, "rb") as f:
            head = f.read(3)
            utf16 = head[:2] in (b"\xff\xfe", b"\xfe\xff")
            chunk = head[3:] if head == b"\xef\xbb\xbf" else head[2:] if utf16 else head
            while True:
                if (chunk.replace(b"\x00", b"") if utf16 else chunk).strip():
                    return False
                chunk = f.read(1 << 16)
                if not chunk:
                    return True
    except FileNotFoundError:
        return True


def _pending_lines(path: pathlib.Path, rows=None, text=None) -> tuple[list, set, list]:
    """What _put_back puts back: the lines of the side files rows.pending names whose (case_id, policy,
    repeat) has no row in the rows file. Every copy of a key comes back in its order (readers count the
    first, as before the move); the first side file that holds a key wins. Also the keys and the names.
    A rows file that is gone or blank (empty, or white space only) was deleted or emptied by hand (a
    move replaces it in one step and never moves the built-in rows): nothing comes back, and the side
    file stays as the record. rows and
    text: the rows file's rows and rows.pending as a reader read them (pending_rows); read here without."""
    if text is None:
        text = pending_text(path)
    if text is None or _blank(path):
        return [], set(), []
    if rows is None:
        rows = load_rows(path)[0]
    have = {(r["case_id"], r["policy"], r.get("repeat", 0)) for r in rows if _usable(r)}
    lines, keys, names = [], set(), []
    for name in text.split("\n"):
        side = path.parent / name
        if not name or side.parent != path.parent or not side.is_file():
            continue
        found = set()
        try:
            with open(side, "rb") as f:
                for raw in f:
                    r = _line_row(raw)
                    if _usable(r):
                        k = (r["case_id"], r["policy"], r.get("repeat", 0))
                        if k not in have and k not in keys:
                            lines.append(raw if raw.endswith(b"\n") else raw + b"\n")
                            found.add(k)
        except FileNotFoundError:
            continue                # removed by hand meanwhile
        keys |= found
        names.append(name)
    return lines, keys, names


def _calls(n: int) -> str:
    return f"{n} model call" + ("" if n == 1 else "s")


def _put_back(path: pathlib.Path, notice) -> None:
    """Put back into the rows file, as if they had never moved, the rows a stopped run had moved aside
    to ask again and not replaced (_pending_lines), then remove rows.pending. A resume does this before
    it reads the rows file, a new run before it sets the file aside; done twice, nothing comes back twice."""
    text = pending_text(path)
    if text is None:
        return
    lines, keys, names = _pending_lines(path, text=text)
    if lines:
        cut = _ends_mid_line(path)
        with open(path, "ab") as f:
            if cut:
                f.write(b"\n")        # a line cut off by a kill stays its own unreadable line
            f.writelines(lines)
            f.flush()
            os.fsync(f.fileno())
        notice(f"put back the old rows of {_calls(len(keys))} that a stopped run had moved aside to ask again "
               f"and not replaced ({', '.join(names)}): {path.name} holds them as before that run")
    _pending_mark(path).unlink(missing_ok=True)


def pending_rows(path, rows=None, text=None) -> tuple[list[dict], list[str]]:
    """The old rows of calls a run moved aside to ask again and has no new row for yet (a run still
    going, or one that was stopped: the next run puts them back), and the side files they are in;
    ([], []) without rows.pending. bench_report counts them, as the next run will. rows and text: the
    rows file's rows and pending_text() as the caller read them, so both are one moment."""
    lines, _, names = _pending_lines(pathlib.Path(path), rows, text)
    return [r for r in map(_line_row, lines) if isinstance(r, dict)], names


def _ends_mid_line(path: pathlib.Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    with open(path, "rb") as f:
        f.seek(-1, os.SEEK_END)
        return f.read(1) != b"\n"


class _RowLog:
    """Appends each row to the rows file as one JSON line, flushed at once (model rows also synced)."""

    def __init__(self, path: pathlib.Path | None, resume: bool):
        self.f = None
        if path is None:
            return
        cut = resume and _ends_mid_line(path)
        self.f = open(path, "a" if resume else "w", encoding="utf-8")
        if cut:
            self.f.write("\n")     # a line cut off by a kill stays its own unreadable line
            self.f.flush()

    def write(self, row: dict, sync: bool = False) -> None:
        if self.f is None:
            return
        self.f.write(json.dumps(row, default=str) + "\n")
        self.f.flush()
        if sync:
            os.fsync(self.f.fileno())

    def close(self) -> None:
        if self.f is not None:
            self.f.close()


def _progress(k: int, n: int, row: dict, spent: float) -> str:
    lat, cost = row["latency_s"], row["cost_usd"]
    lat_s = f"{lat:.1f} s" if _number(lat) else "no latency"
    cost_s = f"${cost:.4f}" if _number(cost) else "no cost"
    call = str(row["decision"].get("call"))[:20]
    return (f"  [{k}/{n}] {row['policy']} {row['case_id']} repeat {row['repeat']}: {call}, {lat_s}, "
            f"{cost_s} (spent ${spent:.4f})")


# ----------------------------------------------------------------------------- run

def run(cases_: list[dict], models: dict[str, str] | None = None, timeout: float = 600.0, jobs: int = 1,
        repeats: int = 1, rows_path=None, resume: bool = False, max_cost_usd: float | None = None,
        log=None, retry_invalid: bool = False) -> Rows:
    """Every built-in policy and every model on every case. Returns Rows (a list).

    models: name -> shell command that reads a packet on stdin and prints a decision.
    Built-in policies run here, one after another, as repeat 0. Each model call is a task
    (case, model, repeat r for r in range(repeats)); up to `jobs` run at once, each through
    policies.external (timeout seconds each). Rows come back in case order, then model, then
    repeat, whatever `jobs` is; a row gets "repeat", and a model row "model_served",
    "input_tokens" and "output_tokens" when its decision reports them.

    rows_path: every finished row is appended there as one JSON line and flushed at once; a model
    row keeps packet_sha256, a hash of the packet it answered (packet_sha). A model whose program
    does not exist, or a repo adapter run without --dry-run and without a key it can send, then
    stops the run before any call (check_commands; with resume the key check waits until the rows
    are read back and covers only the models with calls left, so a finished model needs no key).
    The run holds run.lock beside the rows file from before it touches that file to its end
    (RunLock): when a run that is still going holds it, RunLocked is raised before any call.
    resume: read rows_path first; tasks already there, by (case_id, policy, repeat), are not
    asked again and no row is written twice, unless a model row answered an older packet (its
    packet_sha256 differs from the packet sent now; a row without one stands): that call is asked
    again, its row moved aside as for retry_invalid. Without resume a rows file holding model rows
    is renamed (rows.YYYYMMDD-HHMMSS.jsonl), never overwritten. Calls still running when the run
    is stopped (Ctrl-C) are not written; resume asks them again, except calls the run was asking
    again: the next run puts their old rows back (see retry_invalid).
    retry_invalid (needs resume): model rows whose call got no answer from the model (marked
    no_answer: a dry run, no key, an HTTP or network error, a timeout, a command that could not
    start, printed nothing, or exited with an error without printing a decision) are asked again.
    Their rows first move from rows_path to rows.replaced-YYYYMMDD-HHMMSS.jsonl, so the rows file
    never holds 2 rows for one task and every reader counts the same row. A model's own invalid
    answer (not JSON, the wrong shape, a refusal, cut off at the output cap) stands: asking again
    would give that model extra tries. A run stopped after it moved rows aside (Ctrl-C, kill -9, a
    crash) loses none: the next run on the folder, resumed or new, first puts back the rows it had
    not replaced, as if they had never moved (rows.pending, _put_back).
    max_cost_usd: before each model call, if the finished model rows (resumed ones and rows
    moved aside to be asked again included) cost this much, no more calls start. The rest are
    listed in .skipped and logged, except calls to ask again: those get their old rows back in
    rows_path (.kept), so a cap never changes a score without a call. Calls already running
    finish, so with jobs > 1 the spend can pass the cap by up to jobs calls.
    log: called with one line per finished model call and with notices; None prints only
    the notices (resume, retries, run lock, cost cap, missing costs) to stderr.
    """
    cases_, models = list(cases_), dict(models or {})      # both are read more than once
    jobs, repeats = int(jobs), int(repeats)
    if jobs < 1 or repeats < 1:
        raise ValueError("jobs and repeats must be at least 1")
    if max_cost_usd is not None:
        max_cost_usd = float(max_cost_usd)
        if not (max_cost_usd >= 0 and math.isfinite(max_cost_usd)):
            raise ValueError("max_cost_usd must be a dollar amount of 0 or more")
    if resume and rows_path is None:
        raise ValueError("resume needs rows_path")
    if retry_invalid and not resume:
        raise ValueError("retry_invalid needs resume")
    # a missing program or API key stops a run that keeps a rows file; without one it scores invalid, as
    # before. A resume checks keys in _run once the rows are read back: only a model with calls left needs one
    check_commands(models, programs=rows_path is not None, keys=rows_path is not None and not resume)
    notice = log or _to_stderr
    if rows_path is None:
        return _run(cases_, models, timeout, jobs, repeats, None, False, False, max_cost_usd, log, notice)
    path = pathlib.Path(rows_path)
    with RunLock(path, notice):     # taken (or refused) before the rows file is read, renamed or written
        return _run(cases_, models, timeout, jobs, repeats, path, resume, retry_invalid, max_cost_usd, log, notice)


def _run(cases_: list[dict], models: dict[str, str], timeout: float, jobs: int, repeats: int,
         path: pathlib.Path | None, resume: bool, retry_invalid: bool, max_cost_usd: float | None, log,
         notice) -> Rows:
    """run() after its checks, holding the run lock when there is a rows file."""
    ids = [c["packet"]["case_id"] for c in cases_]
    stored: dict = {}
    retry: dict = {}               # (case_id, policy, repeat) -> a stored model row to ask again
    stale: set = set()             # the keys in retry whose row answered an older packet
    side = None
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if resume:
            _put_back(path, notice)         # rows a stopped run had moved aside and not replaced come back first
            stored = _read_back(path, cases_, models, repeats, notice)
            sha = {c["packet"]["case_id"]: packet_sha(c["packet"]) for c in cases_}
            mine = {k: r for k, r in stored.items() if k[1] not in BUILTIN}
            # an answer to an older packet is asked again; a row without packet_sha256 (an older file) stands
            stale = {k for k, r in mine.items() if r.get("packet_sha256") not in (None, sha[k[0]])}
            silent = {k for k, r in mine.items() if k not in stale and _no_answer(r)}
            retry = {k: r for k, r in mine.items() if k in stale or (retry_invalid and k in silent)}
            # API keys only for the models with calls left (none once the cap is reached), before any row
            # moves or any call starts
            if max_cost_usd is None or sum(_cost(r.get("cost_usd")) for r in mine.values()) < max_cost_usd:
                check_keys({name: cmd for name, cmd in models.items()
                            if any((i, name, r) not in stored or (i, name, r) in retry
                                   for i in ids for r in range(repeats))})
            if retry:
                side = _move_aside(path, set(retry))
                for k in retry:
                    del stored[k]
            if stale:
                notice(f"resume: asking {len(stale)} model calls again: their rows answered an older packet "
                       f"(packet_sha256 differs from the packet sent now); rows moved to {side.name}")
            if retry_invalid and silent:
                notice(f"retry-invalid: asking {len(silent)} model calls again: they got no answer from the "
                       f"model ({NO_ANSWER_CAUSES}); their rows moved to {side.name}")
            elif retry_invalid:
                notice(f"retry-invalid: no model row in {path.name} lacks an answer; nothing to ask again")
            elif silent:
                notice(f"resume: {len(silent)} model rows in {path.name} got no answer from the model "
                       f"({NO_ANSWER_CAUSES}); --retry-invalid asks them again")
        else:
            _keep_aside(path, notice)
    replaced_cost = sum(_cost(r.get("cost_usd")) for r in retry.values())

    tasks = [(ci, name, r) for ci in range(len(cases_)) for name in models for r in range(repeats)]
    order = {t: i for i, t in enumerate(tasks)}
    model_rows: dict = {}          # task -> row
    pending: collections.deque = collections.deque()
    in_flight: dict = {}           # future -> task
    skipped: list = []
    kept: list = []                # tasks to ask again that the cost cap kept from starting: old rows back
    no_cost: set = set()
    state = {"spent": replaced_cost, "done": 0}      # rows moved aside were paid for too

    def count(row: dict) -> None:
        state["spent"] += _cost(row.get("cost_usd"))
        c = row.get("cost_usd")
        if max_cost_usd is not None and not (_number(c) and c >= 0) and row["policy"] not in no_cost:
            no_cost.add(row["policy"])
            notice(f"note: {row['policy']} reported no cost_usd; the cost cap cannot count its calls")

    for t in tasks:
        row = stored.get((ids[t[0]], t[1], t[2]))
        if row is None:
            pending.append(t)
        else:
            model_rows[t] = row
            count(row)
    resumed, n_new = len(model_rows), len(pending)
    out = _RowLog(path, resume)
    pool = ThreadPoolExecutor(max_workers=jobs, thread_name_prefix="flexbench-model") if pending else None
    if pool and log:
        log(f"model calls: {n_new} to make" + (f" ({len(retry)} asked again)" if retry else "")
            + f", up to {jobs} at once" + (f"; {resumed} already in {path.name}" if resumed else ""))

    def launch() -> None:
        while pending and len(in_flight) < jobs:
            if max_cost_usd is not None and state["spent"] >= max_cost_usd:
                for t in pending:
                    old = retry.get((ids[t[0]], t[1], t[2]))
                    if old is None:
                        skipped.append(t)
                    else:       # never asked again: its old row goes back and counts (its cost is in spent)
                        out.write(old, sync=True)
                        model_rows[t] = old
                        kept.append(t)
                pending.clear()
                return
            t = pending.popleft()
            fut = pool.submit(policies.external, models[t[1]], cases_[t[0]]["packet"], timeout)
            in_flight[fut] = t

    def collect(block: bool) -> None:
        if not in_flight:
            return
        done, _ = wait(list(in_flight), timeout=None if block else 0, return_when=FIRST_COMPLETED)
        for fut in sorted(done, key=lambda f: order[in_flight[f]]):
            t = in_flight.pop(fut)
            row = _model_row(cases_[t[0]], t[1], fut.result(), t[2])
            out.write(row, sync=True)
            model_rows[t] = row
            count(row)
            state["done"] += 1
            if log:
                log(_progress(state["done"], n_new, row, state["spent"]))

    builtin_rows: dict = {}
    try:
        if pool:
            launch()        # model calls start first and run while the built-in policies are scored
        for ci, c in enumerate(cases_):
            p, h = c["packet"], c["hidden"]
            for name, spec in BUILTIN.items():
                row = stored.get((ids[ci], name, 0))
                if row is None:
                    t0 = time.perf_counter()
                    d = policies.oracle(p, h) if name == "oracle" else getattr(policies, name)(p)
                    row = _row(c, name, spec["version"], d, round(time.perf_counter() - t0, 4), 0.0)
                    out.write(row)
                builtin_rows[(ci, name)] = row
            if pool:
                collect(False)
                launch()
        if pool:
            while True:
                launch()
                if not in_flight:
                    break
                collect(True)
    except BaseException:
        if pool:
            pool.shutdown(wait=False, cancel_futures=True)    # answers still on their way are dropped
        raise
    finally:
        out.close()
    if pool:
        pool.shutdown()
    if side is not None:
        _pending_mark(path).unlink(missing_ok=True)    # every row moved aside has a new row or is back
    if skipped:
        notice(f"skipped {len(skipped)} model calls: cost cap ${max_cost_usd:g} reached "
               f"(finished model calls cost ${state['spent']:.4f})")
    if kept:
        notice(f"cost cap ${max_cost_usd:g} reached: {len(kept)} of the {len(retry)} model calls to ask again "
               f"were not asked; their old rows are back in {path.name} and count, as before this run")
    if pool and log:
        log(f"model calls: {state['done']} made, {resumed} read back, {len(skipped)} skipped"
            + (f", {len(kept)} not asked again (old rows kept)" if kept else ""))

    rows = []
    for ci in range(len(cases_)):
        rows.extend(builtin_rows[(ci, name)] for name in BUILTIN)
        rows.extend(model_rows[(ci, name, r)] for name in models for r in range(repeats)
                    if (ci, name, r) in model_rows)
    back = {(ids[ci], name, r) for ci, name, r in kept}
    asked_again_cost = _total([_cost(r.get("cost_usd")) for k, r in retry.items() if k not in back])
    return Rows(rows, skipped=[{"case_id": ids[ci], "policy": name, "repeat": r} for ci, name, r in skipped],
                resumed=resumed, retried=len(retry) - len(kept), replaced_file=side.name if side else None,
                replaced_cost_usd=None if asked_again_cost is None else round(asked_again_cost, 6),
                stale=len(stale),
                kept=[{"case_id": ids[ci], "policy": name, "repeat": r,
                       "why": "older packet" if (ids[ci], name, r) in stale else "no answer"} for ci, name, r in kept])


# ----------------------------------------------------------------------------- summary

def _p90(xs: list) -> float | None:
    """90th percentile by nearest rank; None under 10 values, where it would only be the slowest one."""
    if len(xs) < 10:
        return None
    return sorted(xs)[(9 * len(xs) + 9) // 10 - 1]


def _sd_across_repeats(rs: list[dict]) -> float | None:
    """Sample SD of the per-repeat mean overall, taken over the cases every repeat answered."""
    by: dict = {}
    for r in rs:
        by.setdefault(r.get("repeat", 0), {})[r["case_id"]] = r["overall"]
    if len(by) < 2:
        return None
    common = sorted(set.intersection(*(set(v) for v in by.values())))
    if not common:
        return None
    return round(statistics.stdev([statistics.mean(v[c] for c in common) for v in by.values()]), 4)


def _run_fields(rs: list[dict]) -> dict:
    """Repeats, latency tail, cost per answer, tokens and the versions that answered."""
    lat = [r["latency_s"] for r in rs if _number(r.get("latency_s"))]
    cost = [r["cost_usd"] for r in rs if _number(r.get("cost_usd"))]
    tin = [r["input_tokens"] for r in rs if _number(r.get("input_tokens"))]
    tout = [r["output_tokens"] for r in rs if _number(r.get("output_tokens"))]
    reps = {r.get("repeat", 0) for r in rs}
    p90 = _p90(lat)
    cost_total = _total(cost) if cost else None
    f = {"repeats": len(reps),
         "latency_p90_s": None if p90 is None else round(p90, 4),
         # one answer (one case, one repeat); rows without a cost are left out
         "cost_usd_per_case": None if cost_total is None else round(cost_total / len(cost), 6),
         "input_tokens_total": _total(tin) if tin else None,
         "output_tokens_total": _total(tout) if tout else None,
         "versions_served": sorted({n for n in (_name(r["model_served"]) if r.get("model_served") is not None
                                                else _name(r.get("version")) for r in rs) if n})}
    if len(reps) > 1:
        f["overall_sd_across_repeats"] = _sd_across_repeats(rs)
    return f


def summarize(rows: list[dict]) -> dict:
    out: dict = {"policies": {}, "by_kind": {}, "by_assay": {}, "n_cases": len({r["case_id"] for r in rows})}
    pols = list(dict.fromkeys(r["policy"] for r in rows))
    for pol in pols:
        rs = [r for r in rows if r["policy"] == pol]
        # numbers a float can hold only: an external model may report latency_s or cost_usd as anything
        lat = [r["latency_s"] for r in rs if _number(r["latency_s"])]
        cost = [r["cost_usd"] for r in rs if _number(r["cost_usd"])]
        cost_total = _total(cost) if cost else None
        out["policies"][pol] = {
            "n": len(rs), "version": _name(rs[0]["version"]),
            **{m: round(statistics.mean(r[m] for r in rs), 3) for m in METRICS},
            "invalid": sum(1 for r in rs if r["decision"].get("call") not in ("genuine", "handling_error")),
            "latency_median_s": _finite(round(statistics.median(lat), 4)) if lat else None,
            "cost_usd_total": None if cost_total is None else round(cost_total, 4),
            **_run_fields(rs),
        }
        for key, field in (("by_kind", "kind"), ("by_assay", "assay")):
            for v in dict.fromkeys(r[field] for r in rs):
                sub = [r for r in rs if r[field] == v]
                out[key].setdefault(v, {})[pol] = round(statistics.mean(r["overall"] for r in sub), 3)
    return out


def _write_whole(path: pathlib.Path, text: str) -> None:
    """Write a file through a temporary file and os.replace, so a reader (bench_report as a run ends)
    sees the old file or the new one, never a cut one. Where the system refuses to replace a file a
    reader holds open (Windows), it is written in place after a few tries, as before."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")   # one per writer
    try:
        tmp.write_text(text, encoding="utf-8")
        for _ in range(10):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                time.sleep(0.05)
        path.write_text(text, encoding="utf-8")
    finally:
        tmp.unlink(missing_ok=True)     # gone already after a replace; never left after a failed write


def save(out_dir: pathlib.Path, cases_: list[dict], rows: list[dict], summary: dict | None = None) -> None:
    """Packets (what every policy sees) and answers (hidden) go to separate folders; the
    summary, when given, to summary.json. scores.jsonl and summary.json are replaced whole."""
    (out_dir / "packets").mkdir(parents=True, exist_ok=True)
    (out_dir / "answers").mkdir(parents=True, exist_ok=True)
    for c in cases_:
        cid = c["packet"]["case_id"]
        (out_dir / "packets" / f"{cid}.json").write_text(json.dumps(c["packet"], indent=1))
        (out_dir / "answers" / f"{cid}.json").write_text(json.dumps(c["hidden"], indent=1, default=str))
    _write_whole(out_dir / "scores.jsonl", "".join(json.dumps(r, default=str) + "\n" for r in rows))
    if summary is not None:
        _write_whole(out_dir / "summary.json", json.dumps(_json_safe(summary), indent=1, default=str))


# ----------------------------------------------------------------------------- cost estimate

OUTPUT_TOKEN_SCENARIOS = (2000, 5000, 10000)
CHARS_PER_TOKEN = 3.0
NO_PRICE = "no price"
ESTIMATE_ASSUMPTION = (
    "Input tokens = characters of json.dumps(request body) / 3.0 for each request (an assumption, "
    "not a token count). Every input token at the full input price (no prompt caching). Output "
    "tokens per request (thinking included) as in each column.")
_MAX_OUT_KEYS = ("max_tokens", "max_output_tokens", "max_completion_tokens")
# the same caps as command options (claude_policy --max-tokens, openai_policy --max-output-tokens)
_MAX_OUT_FLAGS = ("--max-tokens", "--max-output-tokens", "--max-completion-tokens")


# python's short options that take no value may run together with -m: "-Em mod" and "-Emmod" run mod
# as "-E -m mod" does. -W and -X take a value (the rest of the word, or the next word); -c ends the options.
_PY_FLAGS = "bBdEhiIOPqRsStuvVx"
_M_OPTION = re.compile(f"-[{_PY_FLAGS}]*m(.*)", re.S)
_C_OPTION = re.compile(f"-[{_PY_FLAGS}]*c.*", re.S)
_VALUE_NEXT = re.compile(f"-[{_PY_FLAGS}]*[WX]")
# a python program: python, python3, python3.12, python3.13t, pythonw, python.exe and the Windows
# launcher py; not PYTHONPATH=src, python-dotenv or the docker image python:3.12
_PY_PROGRAM = re.compile(r"(python[0-9.]*[tw]?|py)(\.exe)?", re.I)


def _program_word(tok: str, first: bool = False) -> bool:
    """Whether a word of a command is a python program (_PY_PROGRAM, by its last path part). A later
    word is not one when it is a NAME=value setting or a docker volume such as /opt/python:/opt/python;
    the first word is the program wherever it lives (/opt/a=b/bin/python)."""
    if not first and ("=" in tok or ":" in tok[2:]):
        return False
    return bool(_PY_PROGRAM.fullmatch(os.path.basename(tok)))


def _dotted(name: str) -> bool:
    """Whether a word can be a module name (flexbench.claude_policy), unlike 2g, 0 or -i."""
    return all(part.isidentifier() for part in name.split("."))


def _module_args(cmd: str) -> tuple[str | None, list[str]]:
    """The module after -m in a model command and the words after it; (None, []) without one. A
    command that starts with a python program is read as python reads it (the key check reads only
    those). In one that starts with a wrapper, the first python program word's own options are read,
    so a wrapper's flags before it (caffeinate -m, docker run -m 2g) are not its -m, and a program
    word right after it is the program (uv run --python python3.12 python ...); without a module
    there, a word -m MOD or -mMOD before that word gives it (uv run -m MOD --model python3). A best
    guess, for --estimate: a wrapper option between a python-named value and the program (uv run
    --python python3.12 --with x python -m MOD) hides the module, and so its price."""
    try:
        argv = shlex.split(cmd)
    except ValueError:
        return None, []
    progs = [i for i, tok in enumerate(argv) if _program_word(tok, first=i == 0)]
    i = progs[0] if progs else None
    while i is not None:
        j = i + 1
        while j < len(argv) and argv[j].startswith("-") and argv[j] not in ("-", "--"):
            w = argv[j]
            m = _M_OPTION.fullmatch(w)
            if m:
                if m.group(1):
                    return m.group(1), argv[j + 1:]
                return (argv[j + 1], argv[j + 2:]) if j + 1 < len(argv) else (None, [])
            if _C_OPTION.fullmatch(w):
                return None, []         # -c CODE: no module
            j += 2 if (_VALUE_NEXT.fullmatch(w) or w == "--check-hash-based-pycs") else 1
        i = j if i and j in progs else None     # that word was a wrapper's value: the program follows
    if progs and progs[0] == 0:
        return None, []                 # python runs a script (or reads stdin): no module
    end = progs[0] if progs else len(argv)
    for i, tok in enumerate(argv[:end]):
        if tok == "-m" and i + 1 < end:
            mod, rest = argv[i + 1], argv[i + 2:]
        # (caffeinate -mi python script.py: the program comes right after, so -mi is the wrapper's)
        elif tok.startswith("-m") and not tok.startswith("--") and len(tok) > 2 and not (progs and i + 1 == end):
            mod, rest = tok[2:], argv[i + 1:]
        else:
            continue
        if not progs or _dotted(mod):   # before a python program, docker run -m 2g and numactl -m 0 are not
            return mod, rest
    return None, []


def adapter_of(cmd: str) -> tuple[str | None, str | None]:
    """(the module after -m, the value of --model after it) in a model command; None where absent."""
    mod, rest = _module_args(cmd)
    model = None
    for i, tok in enumerate(rest):
        if tok == "--model" and i + 1 < len(rest):
            model = rest[i + 1]
        elif tok.startswith("--model="):
            model = tok.split("=", 1)[1]
    return mod, model


def _own_output_cap(cmd: str) -> int | None:
    """The output cap a command sets itself ("--max-tokens 32000" or "--max-tokens=32000");
    None when it sets none. build_request runs with the adapter's default, so this one wins."""
    try:
        argv = shlex.split(cmd)
    except ValueError:
        return None
    cap = None
    for i, tok in enumerate(argv):
        name, eq, val = tok.partition("=")
        if name in _MAX_OUT_FLAGS:
            val = val if eq else (argv[i + 1] if i + 1 < len(argv) else "")
            try:
                n = int(val)        # read as the adapter's argparse type=int reads it
            except ValueError:
                continue
            if n > 0:
                cap = n
    return cap


def _estimate_one(cases_: list[dict], cmd: str, repeats: int) -> dict:
    n = len(cases_) * repeats
    e = {"module": None, "model": None, "requests": n, "input_tokens": None, "input_tokens_per_request": None,
         "max_output_tokens": None, "price_per_mtok": None, "usd_input": None, "usd": NO_PRICE,
         "usd_at_max_output": None, "why": None, "assumption": ESTIMATE_ASSUMPTION}
    mod_name, model_arg = adapter_of(cmd)
    if not mod_name:
        e["why"] = "no '-m module' in the command"
        return e
    e["module"] = mod_name
    try:
        mod = importlib.import_module(mod_name)
    except (Exception, SystemExit) as ex:  # noqa: BLE001  an unknown adapter gets no price, not a crash
        e["why"] = f"cannot import {mod_name} ({type(ex).__name__})"
        return e
    model = model_arg or getattr(mod, "DEFAULT_MODEL", None)
    e["model"] = model if isinstance(model, str) else None
    build_request = getattr(mod, "build_request", None)
    if not callable(build_request):
        e["why"] = f"{mod_name} has no build_request"
        return e
    sizes, first = [], None
    try:
        for c in cases_:
            body = build_request(policies.model_packet(c["packet"]))   # what the command is sent
            first = body if first is None else first
            sizes.append(len(json.dumps(body)) / CHARS_PER_TOKEN)
    except Exception as ex:  # noqa: BLE001  the message could carry anything; the type is enough
        e["why"] = f"{mod_name}.build_request failed ({type(ex).__name__})"
        return e
    tokens = sum(sizes) * repeats
    e["input_tokens"] = round(tokens)
    e["input_tokens_per_request"] = round(sum(sizes) / len(sizes)) if sizes else 0
    if isinstance(first, dict):
        cap = next((first[k] for k in _MAX_OUT_KEYS if _number(first.get(k))), None)
        e["max_output_tokens"] = int(cap) if cap else None
    e["max_output_tokens"] = _own_output_cap(cmd) or e["max_output_tokens"]
    prices = getattr(mod, "PRICES_PER_MTOK", None)
    p = prices.get(e["model"]) if isinstance(prices, dict) and e["model"] else None
    if not (isinstance(p, dict) and _number(p.get("input")) and _number(p.get("output"))):
        e["why"] = f"no price for {e['model']!r} in {mod_name}.PRICES_PER_MTOK"
        return e
    e["price_per_mtok"] = {k: p[k] for k in ("input", "output", "cached_input") if _number(p.get(k))}
    usd_in = tokens * p["input"] / 1e6
    e["usd_input"] = round(usd_in, 4)
    e["usd"] = {k: round(usd_in + n * k * p["output"] / 1e6, 4) for k in OUTPUT_TOKEN_SCENARIOS}
    if e["max_output_tokens"]:
        e["usd_at_max_output"] = round(usd_in + n * e["max_output_tokens"] * p["output"] / 1e6, 4)
    return e


def estimate(cases_: list[dict], models: dict[str, str], repeats: int = 1) -> dict[str, dict]:
    """What a model run would cost, per model, without sending anything or starting a command.

    The adapter is the module after "-m" in the command (flexbench.claude_policy,
    flexbench.openai_policy, ...), imported here. Its build_request(packet) sizes every request
    (characters of json.dumps(body) / 3.0 tokens, see ESTIMATE_ASSUMPTION); its DEFAULT_MODEL
    (or the command's --model) and PRICES_PER_MTOK ("input", "output" in USD per million tokens)
    price it. Per model: requests, input_tokens, input_tokens_per_request, usd_input and usd, the
    dollars for each output size in OUTPUT_TOKEN_SCENARIOS, plus usd_at_max_output when the
    request caps its output. Without an adapter or a price, usd is "no price" and why says why.
    """
    cases_ = list(cases_)
    return {name: _estimate_one(cases_, cmd, int(repeats)) for name, cmd in (models or {}).items()}


def _usd(x: float) -> str:
    return f"${x:,.2f}" if x >= 1 else f"${x:.4f}"


def format_estimate(est: dict[str, dict]) -> str:
    """The estimate as a plain-text table, the assumption first."""
    head = ["policy", "adapter", "model", "requests", "input tok/request", "input $"] + \
           [f"$ at {k:,} out" for k in OUTPUT_TOKEN_SCENARIOS] + ["$ at max out"]
    n_left = 5                  # policy .. input tok/request; a "no price" note follows them
    priced, unpriced = [], []
    for name, e in est.items():
        left = [name, e["module"] or "-", e["model"] or "-", f"{e['requests']:,}",
                "-" if e["input_tokens_per_request"] is None else f"{e['input_tokens_per_request']:,}"]
        if isinstance(e["usd"], dict):
            mx = "-" if e["usd_at_max_output"] is None else \
                f"{_usd(e['usd_at_max_output'])} ({e['max_output_tokens']:,} out)"
            priced.append(left + [_usd(e["usd_input"])] + [_usd(e["usd"][k]) for k in OUTPUT_TOKEN_SCENARIOS]
                          + [mx])
        else:
            unpriced.append(left + [f"{NO_PRICE}: {e['why']}"])
    width = [len(h) for h in head]
    for r in priced + [u[:n_left] for u in unpriced]:
        for i, c in enumerate(r):
            width[i] = max(width[i], len(c))

    def line(cells: list[str], aligned: int) -> str:
        parts = [c if i >= aligned else c.rjust(width[i]) if i >= 3 else c.ljust(width[i])
                 for i, c in enumerate(cells)]
        return "  ".join(parts).rstrip()

    out = ["Cost estimate: nothing sent, no model command started.",
           textwrap.fill("Assumption: " + ESTIMATE_ASSUMPTION, 100), "", line(head, len(head))]
    out += [line(r, len(head)) for r in priced] + [line(r, n_left) for r in unpriced]
    return "\n".join(out)
