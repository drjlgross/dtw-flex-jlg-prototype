"""Shared records of the one-step follow-up: schemas, fixture labels, hashes, write-once files, the journal.

What it is: the I/O layer every follow-up module shares. Write-once records: open("x"), fsync, never rewritten.
Regenerable files: path.part, fsync, os.replace. The journal step-NN/dispatch.jsonl: one fsynced JSON line per
event, never rewritten. Every fsync is _sync: on macOS also F_FULLFSYNC, as fsync alone leaves the data in the
drive's cache there. A FIXTURE marker anywhere in a record makes its evidence "fixture".
What it is not: no planning, robot traffic or commands. Importing it has no side effects (bench is imported
inside step_lock only).

Interface (nothing else here is public):
  SCHEMAS, FIXTURE_NOTE, FAKE_MARK, PURPOSES, JOURNAL, EVENTS, TIP_MODES, REAL_TIP_MODES
  Refusal(code, msg) with .code and .msg; refused(e) prints "REFUSED [code]: msg" and returns 2; now()
  sha256_file(path) (Refusal missing); sha256_obj(obj); read_json(path) (Refusal missing, bad_json: also a
    duplicate key, NaN or Infinity)
  write_once(path, obj) -> sha256 (Refusal exists); write_replace(path, obj) -> sha256. A dict or list is
    written as JSON with indent 1 plus a newline, str and bytes as they are; parent folders are made.
  step_dir(root, n); load_campaign(root) (Refusal bad_campaign); reads_of(intake) (Refusal intake_incomplete)
  fixture_markers(obj) -> ["path=value", ...]; evidence_of(*objs) -> "fixture" | "measured"; labeled(line, ev)
    -> one line (its own line breaks become " / ")
  step_lock(sdir) -> bench.RunLock on sdir/run.lock (callers map bench.RunLocked to Refusal locked)
  new_campaign(root, campaign) -> the line that starts a new campaign folder from this one's main records;
    unbuildable(root, campaign) -> why the decision builds no follow-up and the way on, or None
  run_params(doc) -> a pulled run log's runtime parameters; main_values(params) -> the main run's App values as the
    sheet and upload print them, or None
  journal_append(sdir, event, **fields) -> row (seq = line number; ValueError for an unknown event);
    journal_read(sdir) -> (rows, n_unreadable): a line is a row only as journal_append writes it (a JSON object,
    schema SCHEMAS["journal"], seq an int equal to its line number, counting every line, at a non-empty str, a
    known event); journal_state(rows) -> {frozen, upload, open, runs, known_runs, spent, spent_by, pulled, started,
    run}: started are the reconciled rows of started runs; run is the reconciled row pull and
    the report read (the started real run that spent the decision, else the newest started run, else the newest run)
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import pathlib
import re
import shlex
import sys

try:
    import fcntl
except ImportError:                 # Windows: no fcntl, and no F_FULLFSYNC to ask for
    fcntl = None

SCHEMAS = {n: f"flexbench.followup_{n}/1" for n in ("campaign", "fixture", "decision", "resolved", "journal", "report")}
SCHEMAS["engine"] = "flexbench.followup_engine_check/1"
FIXTURE_NOTE = "FIXTURE synthetic counts from the flexbench simulator; not measured"
FAKE_MARK = "fake-flex: offline demo or test, not a robot"
PURPOSES = ("demo", "experiment")
JOURNAL = "dispatch.jsonl"
EVENTS = ("upload_sent", "upload_returned", "start_sent", "start_returned", "reconciled", "pulled")
TIP_MODES = ("fresh", "operator", "run_log", "plan")
REAL_TIP_MODES = ("fresh", "operator")
_NS = "Nothing was sent to the robot."
_IDS = ("physical_plate_ids", "run_ids")
_DARWIN = sys.platform == "darwin"


class Refusal(Exception):
    def __init__(self, code: str, msg: str):
        super().__init__(f"[{code}] {msg}")
        self.code, self.msg = code, msg


def refused(e: Refusal) -> int:
    print(f"REFUSED [{e.code}]: {e.msg}", flush=True)
    return 2


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _read(path: pathlib.Path) -> bytes:
    try:
        return path.read_bytes()
    except (FileNotFoundError, NotADirectoryError):
        raise Refusal("missing", f"{path} is missing. {_NS}") from None
    except OSError as e:            # a folder, no permission: not a file this tool can read
        raise Refusal("missing", f"{path} cannot be read as a file ({e.strerror or e}). {_NS}") from None


def sha256_file(path) -> str:
    return hashlib.sha256(_read(pathlib.Path(path))).hexdigest()


def sha256_obj(obj) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _unique(pairs: list) -> dict:
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"the key {k!r} appears twice in one object")
        out[k] = v
    return out


def _constant(name: str):
    raise ValueError(f"{name} is not a JSON number")


def _loads(data: bytes):
    """json.loads as the records are written (allow_nan=False): a duplicate key, NaN or Infinity is a ValueError."""
    return json.loads(data, object_pairs_hook=_unique, parse_constant=_constant)


def read_json(path) -> dict:
    path = pathlib.Path(path)
    try:
        obj = _loads(_read(path))
    except (ValueError, RecursionError) as e:   # a decode error, bad UTF-8, a duplicate key, NaN or Infinity
        raise Refusal("bad_json", f"{path} is not one clean JSON object ({e}). {_NS}") from None
    if not isinstance(obj, dict):
        raise Refusal("bad_json", f"{path} holds a JSON {type(obj).__name__}, not an object. {_NS}")
    return obj


def _bytes(obj) -> bytes:
    if isinstance(obj, bytes):
        return obj
    return (obj if isinstance(obj, str) else json.dumps(obj, indent=1, allow_nan=False) + "\n").encode("utf-8")


def _sync(fd: int) -> None:
    """os.fsync, then on macOS F_FULLFSYNC, which also flushes the drive's cache (an OSError from it is ignored)."""
    os.fsync(fd)
    if _DARWIN:
        try:
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
        except OSError:
            pass


def _fsync_dir(folder: pathlib.Path) -> None:
    try:                            # makes a new directory entry durable; some systems cannot open a folder
        fd = os.open(folder, os.O_RDONLY)
        try:
            _sync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def write_once(path, obj) -> str:
    path, data = pathlib.Path(path), _bytes(obj)    # serialized first: a record that cannot be leaves no file
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        f = open(path, "xb")
    except FileExistsError:
        raise Refusal("exists", f"{path} exists already; write-once records are never rewritten. {_NS}") from None
    try:
        with f:
            f.write(data)
            f.flush()
            _sync(f.fileno())
    except BaseException:
        path.unlink(missing_ok=True)                # a torn record would block every retry as "exists"
        raise
    _fsync_dir(path.parent)
    return hashlib.sha256(data).hexdigest()


def write_replace(path, obj) -> str:
    path, data = pathlib.Path(path), _bytes(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as f:
        f.write(data)
        f.flush()
        _sync(f.fileno())
    os.replace(part, path)
    _fsync_dir(path.parent)
    return hashlib.sha256(data).hexdigest()


def step_dir(root, n: int) -> pathlib.Path:
    return pathlib.Path(root) / f"step-{n:02d}"


def load_campaign(root) -> dict:
    path = pathlib.Path(root) / "campaign.json"
    c = read_json(path)
    if c.get("schema") != SCHEMAS["campaign"] or c.get("purpose") not in PURPOSES:
        raise Refusal("bad_campaign", f"{path} has schema {c.get('schema')!r} and purpose {c.get('purpose')!r}; a "
                                      f"campaign is {SCHEMAS['campaign']} for a demo or an experiment. {_NS}")
    return c


def fixture_markers(obj) -> list[str]:
    """Every place a record says fixture, as "path=value": a "file" or "filename" whose base name starts with
    FIXTURE_, a physical_plate_ids or run_ids value starting with FIXTURE-, "evidence": "fixture", or a "label"
    starting with FIXTURE, in dicts and lists at any depth."""
    out: list[str] = []

    def walk(x, path: str, key, up) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, f"{path}.{k}" if path else str(k), k, key)
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                walk(v, f"{path}[{i}]", key, up)
        elif isinstance(x, str) and (
                (key in ("file", "filename") and x.replace("\\", "/").rsplit("/", 1)[-1].startswith("FIXTURE_"))
                or ((key in _IDS or up in _IDS) and x.startswith("FIXTURE-"))
                or (key == "evidence" and x == "fixture") or (key == "label" and x.startswith("FIXTURE"))):
            out.append(f"{path}={x[:80]}")

    walk(obj, "", None, None)
    return out


def evidence_of(*objs) -> str:
    return "fixture" if any(fixture_markers(o) for o in objs) else "measured"


def labeled(line: str, evidence: str) -> str:
    """One output line, "[FIXTURE] " first for fixture evidence. Free text in it (a policy's rationale, an engine
    error, a robot's detail) may hold line breaks: they become " / ", so the label starts every physical line."""
    line = " / ".join(filter(None, line.splitlines()))
    return "[FIXTURE] " + line if evidence == "fixture" else line


def reads_of(intake: dict) -> dict:
    if intake.get("complete") is not True:
        raise Refusal("intake_incomplete", f"the reader intake is not complete ({intake.get('planned_well_counts')});"
                                           f" only a complete intake is used. {_NS}")
    return {w["plan_key"]: dict(w["observations"][0]["counts"]) for w in intake.get("wells") or []
            if w.get("status") == "recorded" and w.get("plan_key")}


def _lock_notice(msg: str) -> None:
    """bench.RunLock's takeover line, said for a follow-up step: the command that held run.lock is gone, not a run."""
    m = re.search(r"\((pid \d+|no pid); killed\?\)", msg)
    print(f"run.lock: took over the lock of a followup command that is no longer running ({m.group(1)}; killed?); "
          "the robot run is not affected" if m else msg, file=sys.stderr, flush=True)


def step_lock(sdir):
    from . import bench             # bench pulls in cases, policies and score: kept out of this module's import

    return bench.RunLock(pathlib.Path(sdir) / JOURNAL, notice=_lock_notice)


def new_campaign(root, campaign: dict) -> str:
    """How to start a new campaign folder from this one's main records: init (with its main run log, if any), then
    decide, prepare and check there."""
    main, d = campaign.get("main") or {}, pathlib.Path(root)

    def path(key: str) -> str | None:
        x = main.get(key)
        f = x.get("file") if isinstance(x, dict) else x
        return shlex.quote(str(d / f)) if isinstance(f, str) and f else None

    log = path("run_log")
    return (f"start a new campaign folder: python -m flexbench.followup init --dir <new folder> --plan "
            f"{path('plan') or '<main plan>'} --intake {path('intake') or '<main intake>'} --purpose "
            f"{campaign.get('purpose')}" + (f" --main-log {log}" if log else "")
            + ", then decide, prepare and check with --dir <new folder>")


def run_params(doc: dict) -> dict:
    """A pulled run log's runtime parameters: {variableName: value, or the default when no value is given}."""
    return {p.get("variableName"): p.get("value", p.get("default"))
            for p in (doc.get("data") or {}).get("runTimeParameters") or [] if isinstance(p, dict)}


def main_values(params: dict) -> str | None:
    """The main run's App values as the deck sheet and upload print them; None without a mount."""
    if "mount" not in params:
        return None
    return (f"Pipette mount {params['mount']}, Skip pauses off, Raise heights {float(params.get('lift_mm') or 0.0):g} "
            "mm (from the main run log)")


def unbuildable(root, campaign: dict) -> str | None:
    """Why this campaign's decision builds no follow-up (step-01/decision.json buildable false) and the way on; None
    when it builds one or no readable decision.json is there."""
    try:
        rec = read_json(pathlib.Path(root) / "step-01" / "decision.json")
    except Refusal:
        return None
    why = rec.get("refusal") if isinstance(rec.get("refusal"), dict) else {}
    msg = str(why.get("msg") or "").removesuffix(f" {_NS}").rstrip(".")
    return None if rec.get("buildable") is not False else (
        f"this campaign's decision builds no follow-up ({why.get('code')}: {msg}); a new campaign with the same policy "
        f"decides the same, so for another decision {new_campaign(root, campaign)}, with decide --policy naive there")


def _journal_row(raw: bytes, n: int) -> dict | None:
    """Line n (1-based) as a row only if journal_append could have written it there; else None."""
    try:
        row = _loads(raw)
    except (ValueError, RecursionError):
        return None
    ok = (isinstance(row, dict) and row.get("schema") == SCHEMAS["journal"] and type(row.get("seq")) is int
          and row["seq"] == n and isinstance(row.get("at"), str) and row["at"] != "" and row.get("event") in EVENTS)
    return row if ok else None


def journal_read(sdir) -> tuple[list[dict], int]:
    """(rows, unreadable lines). Every line counts, a blank one too, the way journal_append numbers seq; a torn
    write, a hand-typed row and a deleted or reordered row (seq off its line) are unreadable."""
    try:
        data = (pathlib.Path(sdir) / JOURNAL).read_bytes()
    except FileNotFoundError:
        return [], 0
    lines = data.split(b"\n")
    if lines[-1] == b"":            # the end of the last line, not a line
        lines.pop()
    rows = [r for r in (_journal_row(raw, n) for n, raw in enumerate(lines, start=1)) if r is not None]
    return rows, len(lines) - len(rows)


def journal_append(sdir, event: str, **fields) -> dict:
    """One event as one fsynced JSON line, written by one os.write on an O_APPEND fd. The caller holds step_lock."""
    if event not in EVENTS or {"schema", "seq", "at", "event"} & set(fields):
        raise ValueError(f"journal event {event!r} with fields {sorted(fields)}: the events are {', '.join(EVENTS)}, "
                         "and fields may not set schema, seq, at or event")
    sdir = pathlib.Path(sdir)
    sdir.mkdir(parents=True, exist_ok=True)
    rows, bad = journal_read(sdir)
    row = {"schema": SCHEMAS["journal"], "seq": len(rows) + bad + 1, "at": now(), "event": event, **fields}
    line = (json.dumps(row, allow_nan=False) + "\n").encode("utf-8")
    path = sdir / JOURNAL
    created = not path.exists()
    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o644)
    try:
        size = os.fstat(fd).st_size
        if size:
            os.lseek(fd, size - 1, os.SEEK_SET)
            if os.read(fd, 1) != b"\n":
                line = b"\n" + line             # ends a torn last line first, so this row is a line of its own
        os.write(fd, line)                      # O_APPEND: at the end, wherever the read left the offset
        _sync(fd)
    finally:
        os.close(fd)
    if created:
        _fsync_dir(sdir)
    return row


def journal_state(rows: list[dict]) -> dict:
    by = {e: [r for r in rows if r.get("event") == e] for e in EVENTS}
    closed = {r.get("dispatch_id") for r in by["reconciled"]}
    uploads = [r for r in by["upload_returned"] if r.get("rc") == 0 and r.get("verified") is True]
    opened = [r for r in by["start_sent"] if r.get("dispatch_id") not in closed]
    runs = [r for r in by["reconciled"] if r.get("run_id")]
    started = [r for r in runs if r.get("started_at")]
    spent_by = next((r for r in started if r.get("mode") == "real"), None)
    return {"frozen": bool(by["upload_sent"]), "upload": uploads[-1] if uploads else None,
            "open": opened[-1] if opened else None, "runs": runs, "known_runs": {r["run_id"] for r in runs},
            "spent": spent_by is not None, "spent_by": spent_by, "pulled": by["pulled"], "started": started,
            "run": spent_by or (started[-1] if started else runs[-1] if runs else None)}
