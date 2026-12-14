"""Agent tools for the Opentrons Flex: read the robot, rehearse a protocol in the twin, then (gated) upload, start
and stop.

By Di Hu. Used by flexbench.mcp_server (any MCP client) and by benchmark harnesses, as plain Python:

    tb = Toolbox("out/agent/session-1")              # target: a FakeFlex this Toolbox starts on 127.0.0.1
    tb.specs()                                       # [{name, description, inputSchema}], MCP tool specs
    tb.call("protocol_analyze", {"protocol": "dye_96_p1000.py"})
    # -> {"ok", "result", "error": None or {"code", "message"}, "label", "rc"}

label says where a result comes from: SIMULATED (offline: nothing was sent to any robot), FAKE ROBOT
(fakeflex.FakeFlex) or ROBOT. rc is 0 (done), 1 (failed) or 2 (refused by a gate: nothing was sent).

Target. By default a FakeFlex on 127.0.0.1 that the Toolbox starts itself (or the one passed as fake). Any other host
is refused when the Toolbox is made, before any connection, unless allow_host=True, which only the operator's own
--allow-host flag at server start sets. Every robot read goes through flexbench.robot's read-only Client (it refuses
anything but GET before the network); every write is flexbench.robot's own upload, start or stop, with its gates
(start: Labware Position Check offsets copied from an earlier run of the same protocol, a completed robot analysis
with result ok, one attempt, never retried).

Tools, read only: flex_status, flex_runs, flex_run_commands, protocols_list, protocol_describe, protocol_simulate
(opentrons_simulate), protocol_analyze (opentrons analyze), twin_rehearse (simulator, predicted plate, twin replay
JSON), layout_search (flexbench.layout_search where the tree has it), run_record_get. They send only GET requests and
write only into the records folder.
Tools, gated:
- flex_upload: only a protocol whose exact sha256 passed protocol_analyze and then twin_rehearse in this Toolbox; the
  checked copy of those bytes is what is sent.
- flex_start: needs the operator's go token (flexbench.go) for that sha256, this robot's serial and that mode, valid
  and unused; the token is spent once a run is sent (put back when nothing was sent).
- flex_stop: always allowed.
Apart from flex_start's one play of the run it creates, no tool plays or resumes a run, recovers a failed command, or
writes labware offsets or calibration: those stay with the operator, in the App or at the touchscreen.

Records (records_dir): calls.jsonl, one line per call (seq, time, tool, arguments, ok, rc, error code, label,
milliseconds, and every HTTP request the call made: method, path, query, status, milliseconds, bytes sent, error);
results/ (a result too big to keep inline); session.json (target and the identity read from the robot); checked/
(the bytes that passed the checks); analyses/;
twin/; runs/ (pulled run logs); records/ (run records, flexbench.runrecord). Passed checks are kept in memory only:
a new Toolbox checks again.
"""
from __future__ import annotations

import collections
import contextlib
import datetime as dt
import hashlib
import importlib
import io
import ipaddress
import json
import pathlib
import re
import shutil
import tempfile
import threading
import time
import uuid

from . import go, robot, sandbox
from . import runrecord as rr
from .fakeflex import FakeFlex
from .followup_io import FAKE_MARK, write_replace
from .followup_run import run_robot

ROOT = pathlib.Path(__file__).resolve().parent.parent
LABELS = rr.LABELS
HEX64 = re.compile(r"[0-9a-f]{64}")
RUN_ID = re.compile(r"[A-Za-z0-9._-]{1,100}")
INLINE_MAX = 20000          # characters of a result kept inline in calls.jsonl; a bigger one goes to results/
REHEARSAL_CRITERION = ("the engine's strokes match the twin's stroke for stroke, the step groups match, every step key "
                       "pairs, no blocking plan check fails and no source well runs dry")
REHEARSABLE = frozenset({"home", "loadLabware", "loadPipette", "loadLiquid", "comment", "configureForVolume",
                         "pickUpTip", "aspirate", "dispense", "moveToAddressableAreaForDropTip", "dropTipInPlace",
                         "waitForResume"})
FAKE_INSTRUMENTS = [
    {"mount": "left", "instrumentType": "pipette", "instrumentName": "p1000_multi_flex", "instrumentModel": "fake",
     "serialNumber": "FAKE-P1000", "subsystem": "pipette_left", "ok": True},
    {"mount": "right", "instrumentType": "pipette", "instrumentName": "p50_multi_flex", "instrumentModel": "fake",
     "serialNumber": "FAKE-P0050", "subsystem": "pipette_right", "ok": True},
    {"mount": "extension", "instrumentType": "gripper", "instrumentName": "gripperV1", "instrumentModel": "fake",
     "serialNumber": "FAKE-G0001", "subsystem": "gripper", "ok": True}]

_PROTOCOL = {"type": "string", "description": "a protocol file: its name in a protocol folder (dye_96_p1000.py), a "
                                              "path inside one, or the sha256 of a protocol this session checked"}
_MODE = {"type": "string", "enum": list(robot.MODES), "description": "practice (water, stand-in plates) or real"}
_RUN = {"type": "string", "description": "run id (default: the robot's current run)"}
TOOLS = [
    ("flex_status", "Read only. The robot (name, serial, software), its instruments, the door, the E-stop and the "
                    "current run: status line and last step. Looking at a run is how to follow it. No tool resumes a "
                    "paused run or recovers a failed one: the operator does that at the touchscreen or in the App.",
     {}, []),
    ("flex_runs", "Read only. The newest runs: id, status, protocol, labware offsets (a run with offsets is a Labware "
                  "Position Check the operator did; flex_start copies its offsets), current or not.",
     {"last": {"type": "integer", "minimum": 1, "maximum": 50, "description": "how many (default 10)"}}, []),
    ("flex_run_commands", "Read only. Commands of a run: type, status, main parameters, and the error type, code and "
                          "detail of a failed command.",
     {"run_id": _RUN, "start": {"type": "integer", "minimum": 0, "description": "first command index (default: the "
                                                                               "last count commands)"},
      "count": {"type": "integer", "minimum": 1, "maximum": 500, "description": "how many (default 100)"}}, []),
    ("protocols_list", "Offline. Protocol files in the protocol folders: sha256, the plan each comes from, and what "
                       "this session checked or uploaded.", {}, []),
    ("protocol_describe", "Offline. One protocol: metadata, deck (labware per slot), tips, liquids to load, steps "
                          "(groups and pauses) and run-time parameters.", {"protocol": _PROTOCOL}, ["protocol"]),
    ("protocol_simulate", "Offline. opentrons_simulate (the maker's simulator) on the protocol: passed, or the "
                          "error.", {"protocol": _PROTOCOL}, ["protocol"]),
    ("protocol_analyze", "Offline. opentrons analyze (the engine the Flex runs) on the protocol. A pass checks in the "
                         "exact bytes: needed before twin_rehearse, and both before flex_upload.",
     {"protocol": _PROTOCOL, "runtime_parameters": {"type": "object", "description": "run-time parameter values "
                                                                                    "(default: the protocol's)"}},
     ["protocol"]),
    ("twin_rehearse", "Offline, SIMULATED. Rehearses the analyzed protocol in the twin: the engine's strokes against "
                      "the plan's simulator stroke for stroke, the plan's checks, source volumes, the predicted plate "
                      "(uL per well) and a twin replay JSON. A pass is needed before flex_upload.",
     {"protocol": _PROTOCOL,
      "plan_file": {"type": "string", "description": "the plan JSON the protocol was rendered from (default: the "
                                                     "flexbench plan of the same file name)"},
      "days": {"type": "array", "items": {"type": "integer", "minimum": 1}, "description": "plan days (multi-day "
                                                                                          "plans)"}}, ["protocol"]),
    ("layout_search", "Offline. Deck layout search across the protocol mix (flexbench.layout_search), where this "
                      "tree has it; arguments go to its search().", None, []),
    ("run_record_get", "Read only. Pulls a run's whole log and returns its run record (flexbench.runrecord): header, "
                       "steps keyed like the twin's, whether it counts and why not, joined with this session's twin "
                       "rehearsal of the same protocol.",
     {"run_id": _RUN, "full": {"type": "boolean", "description": "return the whole record (default: a summary)"}},
     []),
    ("flex_upload", "Gated, no motion. Adds the protocol to the robot and waits for the robot's own analysis. Only a "
                    "protocol whose exact bytes passed protocol_analyze and twin_rehearse in this session. Next, the "
                    "operator does Labware Position Check in the App.", {"protocol": _PROTOCOL, "mode": _MODE},
     ["protocol", "mode"]),
    ("flex_start", "Gated, MOVES THE ROBOT. Creates a run of the uploaded protocol with the labware offsets of an "
                   "earlier run of it on which the operator did Labware Position Check (offsets_from_run, see "
                   "flex_runs), then plays it. Needs the operator's go token for this protocol's sha256, this "
                   "robot's serial and this mode (made with python -m flexbench.go issue; no tool can make one); "
                   "the token is spent.",
     {"protocol": _PROTOCOL, "mode": _MODE,
      "offsets_from_run": {"type": "string", "description": "the run with the operator's Labware Position Check"},
      "token": {"type": "string", "description": "go token id (default: the newest valid one that fits)"}},
     ["protocol", "mode", "offsets_from_run"]),
    ("flex_stop", "Always allowed. Stops a run for good (default: the current run): a moving robot halts, then homes "
                  "its gantry. A stopped run cannot be resumed.", {"run_id": _RUN}, []),
]
OFFLINE = ("protocols_list", "protocol_describe", "protocol_simulate", "protocol_analyze", "twin_rehearse",
           "layout_search")


class Refused(Exception):
    """A gate said no; nothing was sent to the robot (rc 2)."""

    def __init__(self, code: str, message: str, result=None):
        super().__init__(message)
        self.code, self.message, self.result = code, message, result


class ToolError(Exception):
    """The tool ran and failed (rc 1)."""

    def __init__(self, code: str, message: str, result=None):
        super().__init__(message)
        self.code, self.message, self.result = code, message, result


class HostRefused(ValueError):
    """A target other than the fake robot without allow_host."""


def unmodeled(analysis: dict, source: str) -> list[str]:
    """What in this analysis the twin does not model, so a rehearsal cannot vouch for it: command types outside
    REHEARSABLE (gripper moves, moves to a well, blow-outs, waits, modules), strokes off the well centre, and code
    that runs only on the robot (is_simulating), which no analysis sees."""
    cmds = analysis.get("commands") or []
    extra = collections.Counter(c.get("commandType") for c in cmds if c.get("commandType") not in REHEARSABLE)
    out = [f"{n} {t} command{'s' if n > 1 else ''}" for t, n in sorted(extra.items(), key=lambda x: str(x[0]))]
    off = 0
    for c in cmds:
        if c.get("commandType") in ("pickUpTip", "aspirate", "dispense"):
            o = (((c.get("params") or {}).get("wellLocation") or {}).get("offset") or {})
            off += any(abs(float(o.get(k) or 0.0)) > 1e-9 for k in ("x", "y"))
    if off:
        out.append(f"{off} strokes off the well centre (an x or y offset)")
    if "is_simulating" in source:
        out.append("code that runs only on the robot (is_simulating), which no analysis sees")
    return out


def _iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).isoformat(timespec="milliseconds")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_loopback(host: str) -> bool:
    """True for 127.0.0.0/8, ::1 and localhost, with or without a port or http://."""
    h = re.sub(r"^\w+://", "", str(host)).split("/")[0]
    h = h[1:h.index("]")] if h.startswith("[") and "]" in h else (h.rsplit(":", 1)[0] if h.count(":") == 1 else h)
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


# ------------------------------------------------------------------ HTTP traffic of a call
_TAP_LOCK = threading.Lock()
_TAPS: dict[int, list] = {}
_REAL_REQUEST = robot.Client.request


def _tapped(self, method, path, query=None, body=None, ctype=None, timeout=None):
    log = _TAPS.get(threading.get_ident())
    if log is None:
        return _REAL_REQUEST(self, method, path, query, body, ctype, timeout)
    entry = {"method": method, "path": path, "query": dict(query) if query else None, "status": None,
             "sent_bytes": len(body or b""), "ms": None, "error": None}
    if method == "POST" and path.endswith("/actions") and body:
        try:
            entry["action"] = (json.loads(body).get("data") or {}).get("actionType")
        except (ValueError, AttributeError):
            entry["action"] = None
    t0 = time.monotonic()
    try:
        out = _REAL_REQUEST(self, method, path, query, body, ctype, timeout)
        entry["status"] = self.last_status
        if method == "POST" and isinstance(out, dict) and isinstance(out.get("data"), dict):
            entry["data_id"] = out["data"].get("id")      # the id the robot gave: never read from printed text
        return out
    except robot.RobotError as e:
        entry.update(status=e.status, error=f"{e.error_id} {e.detail}".strip())
        raise
    except Exception as e:      # refused locally (read-only client), no answer, a broken answer
        entry["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        entry["ms"] = round((time.monotonic() - t0) * 1000.0, 1)
        log.append(entry)


@contextlib.contextmanager
def _tap():
    """Record every robot.Client request this thread makes inside the block (an inner block's requests are also
    the outer block's)."""
    log: list = []
    tid = threading.get_ident()
    with _TAP_LOCK:
        outer = _TAPS.get(tid)
        if not _TAPS:
            robot.Client.request = _tapped
        _TAPS[tid] = log
    try:
        yield log
    finally:
        with _TAP_LOCK:
            if outer is None:
                _TAPS.pop(tid, None)
            else:
                outer.extend(log)
                _TAPS[tid] = outer
            if not _TAPS:
                robot.Client.request = _REAL_REQUEST


# ------------------------------------------------------------------ argument check (the JSON Schema subset used)
_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list}


def _bad(schema: dict, value, where: str) -> str | None:
    t = schema.get("type")
    if t and (not isinstance(value, _TYPES[t]) or (t in ("integer", "number") and isinstance(value, bool))):
        return f"{where} must be {t}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{where} must be one of {schema['enum']}"
    if "minimum" in schema and value < schema["minimum"]:
        return f"{where} must be at least {schema['minimum']}"
    if "maximum" in schema and value > schema["maximum"]:
        return f"{where} must be at most {schema['maximum']}"
    if t == "array" and "items" in schema:
        return next((p for i, v in enumerate(value) if (p := _bad(schema["items"], v, f"{where}[{i}]"))), None)
    if t == "object" and "properties" in schema:
        for k in schema.get("required") or []:
            if k not in value:
                return f"{where}.{k} is required"
        for k, v in value.items():
            if k not in schema["properties"]:
                if schema.get("additionalProperties", True) is False:
                    return f"{where}.{k} is not an argument of this tool"
                continue
            p = _bad(schema["properties"][k], v, f"{where}.{k}")
            if p:
                return p
    return None


# ------------------------------------------------------------------ the toolbox
class Toolbox:
    def __init__(self, records_dir, host: str | None = None, port: int = robot.PORT, allow_host: bool = False,
                 go_dir=None, fake: FakeFlex | None = None, clock=time.time, *, analyzer=None,
                 protocol_roots=(), timeout: float = 10.0):
        if host is not None and fake is not None:
            raise ValueError("give host or fake, not both")
        if host is not None and not allow_host:
            where = "a loopback port (it may forward to a robot)" if is_loopback(host) else "not this computer"
            raise HostRefused(f"target {host} is {where}: only the fake robot is allowed without allow_host=True, "
                              "which only the operator's --allow-host flag at server start sets. Nothing was sent.")
        self.records = pathlib.Path(records_dir).expanduser().resolve()
        self.records.mkdir(parents=True, exist_ok=True)
        self.clock, self.timeout = clock, timeout
        self.go_dir = pathlib.Path(go_dir).expanduser() if go_dir else go.DEFAULT_DIR.expanduser()
        self.analyzer = analyzer
        self.roots = [p.resolve() for p in [ROOT / "protocols", self.records / "protocols",
                                            *[pathlib.Path(r).expanduser() for r in protocol_roots]]]
        self._serving = None
        if host is None:
            if fake is None:
                fake = FakeFlex(analysis_for=self._analysis_for, instruments=FAKE_INSTRUMENTS, advance_per_poll=25,
                                stand_in_operator=True)
            elif fake.analysis_for is None:
                fake.analysis_for = self._analysis_for
            if not fake.host:
                self._serving = fake.serve()
                self._serving.__enter__()
            host = fake.host
        self.fake, self.host, self.port = fake, host, port
        self._label = "FAKE ROBOT" if fake is not None else None
        self.session = f"s-{uuid.uuid4().hex[:12]}"
        self._lock = threading.Lock()
        self._calls = self.records / "calls.jsonl"
        self._seq = 0
        if self._calls.exists():                 # a records folder used before: numbering goes on
            with self._calls.open(encoding="utf-8") as f:
                self._seq = sum(1 for _ in f)
        self._checks: dict[str, dict] = {}       # sha256 -> {source, staged, name, analyze, rehearse}
        self._paths: dict[str, list] = {}        # protocol file -> the sha256 of each version checked from it
        self._analyses: dict[str, dict] = {}     # sha256 -> engine analysis
        self._bytes: dict[str, bytes] = {}       # sha256 -> the checked bytes, kept in memory (never read again)
        self._uploaded: dict[str, dict] = {}     # sha256 -> {protocol_id, mode}
        self._started: list[str] = []
        self._identity: dict | None = None
        self._save_session()

    # -------------------------------------------------- life
    def close(self) -> None:
        if self._serving is not None:
            self._serving.__exit__(None, None, None)
            self._serving = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def record_path(self) -> pathlib.Path:
        return self._calls

    def _save_session(self) -> None:
        write_replace(self.records / "session.json", {
            "schema": "flexbench.agent_session/1", "session": self.session, "started_at": _iso(self.clock()),
            "target": {"host": self.host, "fake": self.fake is not None, "allow_host": self.fake is None},
            "go_dir": str(self.go_dir), "protocol_roots": [str(r) for r in self.roots],
            "driver": rr.software("driver"), "identity": self._identity})

    # -------------------------------------------------- the MCP face
    def specs(self) -> list[dict]:
        out = []
        for name, desc, props, required in TOOLS:
            schema = {"type": "object", "additionalProperties": True} if props is None else \
                {"type": "object", "properties": props, "required": required, "additionalProperties": False}
            out.append({"name": name, "description": desc, "inputSchema": schema})
        return out

    def call(self, name: str, args: dict | None = None) -> dict:
        """Run one tool; never raises for a tool's own failure. Every call is appended to calls.jsonl."""
        with self._lock:
            return self._call(name, args)

    def _call(self, name: str, args) -> dict:
        t0, at = time.monotonic(), self.clock()
        spec = next((s for s in self.specs() if s["name"] == name), None)
        out = {"ok": False, "result": None, "error": None, "label": None, "rc": 1}
        with _tap() as traffic:
            if spec is None or name in OFFLINE:
                out["label"] = "SIMULATED"
            else:       # the first robot call reads who the robot is (GET only); a stop never waits for that
                if self._identity is None and name != "flex_stop":
                    with contextlib.suppress(robot.RobotError, OSError, ValueError):
                        self._ident(self._reader())
                out["label"] = self._label or "ROBOT"
            if spec is None:
                out["error"] = {"code": "unknown_tool", "message": f"no tool {name!r}"}
            elif not isinstance(args, (dict, type(None))):
                out["error"] = {"code": "bad_args", "message": "arguments must be a JSON object"}
            elif (why := _bad(spec["inputSchema"], dict(args or {}), "arguments")) is not None:
                out["error"] = {"code": "bad_args", "message": why}
            else:
                try:
                    out.update(ok=True, rc=0, result=getattr(self, "_t_" + name)(**dict(args or {})))
                except Refused as e:
                    out.update(rc=2, result=e.result, error={"code": e.code, "message": e.message})
                except ToolError as e:
                    out.update(result=e.result, error={"code": e.code, "message": e.message})
                except robot.RobotError as e:
                    out["error"] = {"code": "robot_error", "message": str(e)}
                except (OSError, ValueError) as e:
                    out["error"] = {"code": "no_answer" if isinstance(e, OSError) else "bad_answer",
                                    "message": f"{type(e).__name__}: {e}"}
                except Exception as e:      # a tool bug: reported, the session goes on
                    out["error"] = {"code": "internal", "message": f"{type(e).__name__}: {e}"}
        self._log(name, args, out, at, t0, traffic)
        return out

    def _log(self, name, args, out, at, t0, traffic) -> None:
        self._seq += 1
        line = {"schema": "flexbench.agent_call/1", "seq": self._seq, "session": self.session, "at": _iso(at),
                "tool": name, "args": args, "ok": out["ok"], "rc": out["rc"],
                "code": (out["error"] or {}).get("code"), "label": out["label"],
                "ms": round((time.monotonic() - t0) * 1000.0, 1), "traffic": traffic}
        text = json.dumps(out["result"], default=str)
        if len(text) > INLINE_MAX:
            path = self.records / "results" / f"{self._seq:05d}-{name}.json"
            line["result_file"] = {"path": str(path), "sha256": write_replace(path, text + "\n")}
        else:
            line["result"] = json.loads(text)
        with self._calls.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, default=str) + "\n")

    # -------------------------------------------------- helpers
    def _reader(self) -> robot.Client:
        return robot.Client(self.host, self.port, self.timeout, read_only=True)

    def _ident(self, c: robot.Client) -> dict:
        if self._identity is None:
            h = c.get("/health")
            inst = c.get("/instruments").get("data") or []
            self._identity = {"health": h, "instruments": inst, "read_at": _iso(self.clock())}
            self._label = "FAKE ROBOT" if h.get("name") == FAKE_MARK else (self._label or "ROBOT")
            self._save_session()
        return self._identity

    def _analysis_for(self, data: bytes, name: str):
        """The fake robot's analysis of an uploaded file: this session's own engine analysis of the same bytes."""
        return self._analyses.get(_sha(data))

    def _resolve(self, protocol: str) -> tuple[pathlib.Path, str]:
        """(file, sha256) of a protocol named by a checked sha256, or by a file in a protocol folder."""
        s = str(protocol).strip()
        if HEX64.fullmatch(s):
            if s not in self._checks:
                raise Refused("not_checked", f"no protocol with sha256 {s[:12]} was checked in this session")
            return pathlib.Path(self._checks[s]["staged"]), s
        cand = pathlib.Path(s).expanduser()
        for path in ([cand] if cand.is_absolute() else [r / cand for r in self.roots]):
            try:
                rp = path.resolve()
            except OSError:
                continue
            if rp.is_file() and rp.suffix in (".py", ".json") and any(rp.is_relative_to(r) for r in self.roots):
                return rp, _sha(rp.read_bytes())
        raise Refused("no_protocol", f"{s} is not a .py or .json file in a protocol folder "
                                     f"({', '.join(str(r) for r in self.roots)})")

    def _stage(self, path: pathlib.Path, sha: str) -> pathlib.Path:
        """The checked copy of these exact bytes (what is analyzed, rehearsed and uploaded)."""
        seen = self._paths.setdefault(str(path), [])
        if sha not in seen:
            seen.append(sha)
        entry = self._checks.get(sha)
        if entry:
            return pathlib.Path(entry["staged"])
        staged = self.records / "checked" / sha[:16] / path.name
        data = path.read_bytes()
        if _sha(data) != sha:
            raise Refused("changed", f"{path} changed while it was being checked; check it again")
        self._bytes[sha] = data
        if not staged.exists() or _sha(staged.read_bytes()) != sha:
            write_replace(staged, data)
        self._checks[sha] = {"source": str(path), "staged": str(staged), "name": path.name, "analyze": None,
                             "rehearse": None}
        return staged

    @contextlib.contextmanager
    def _private(self, sha: str):
        """The checked bytes in a fresh private folder (mode 700, outside the records folder), removed after the
        block: what is analyzed, rehearsed and uploaded, so no other writer can swap the file in between."""
        d = pathlib.Path(tempfile.mkdtemp(prefix="flexbench-"))
        try:
            f = d / self._checks[sha]["name"]
            f.write_bytes(self._bytes[sha])
            yield f
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def _code_dir(self, d: pathlib.Path):
        """The sandbox folder protocol code runs in (flexbench.sandbox), or None to run it outside one, which only
        the fake robot allows."""
        if sandbox.available():
            return d
        if self.fake is None:
            raise Refused("no_sandbox", "this computer has no sandbox (sandbox-exec or bwrap) to run protocol code "
                                        "in, and the target is a real robot: these tools run protocol code only "
                                        "inside one. Nothing was run.")
        return None

    def _robot_analysis_matches(self, pid: str, sha: str) -> str | None:
        """None if the robot's own analysis of protocol pid has the same commands (types in order, pauses and
        comments aside) as this session's analysis of the checked bytes; else what differs."""
        c = self._reader()
        summ = (c.get(f"/protocols/{pid}").get("data") or {}).get("analysisSummaries") or []
        if not summ:
            return "the robot has no analysis of it"
        theirs = (c.get(f"/protocols/{pid}/analyses/{summ[-1]['id']}").get("data") or {}).get("commands") or []
        skip = ("waitForResume", "comment")
        a = [x.get("commandType") for x in theirs if x.get("commandType") not in skip]
        b = [x.get("commandType") for x in self._analyses[sha].get("commands") or [] if x.get("commandType") not in skip]
        return None if a == b else f"{len(a)} commands on the robot, {len(b)} in the checked analysis"

    def _gate_checked(self, path: pathlib.Path, sha: str) -> dict:
        """The checks a send needs: analyze and rehearse passed for these exact bytes, the checked copy intact."""
        entry = self._checks.get(sha)
        if not entry or not entry["analyze"] or not entry["rehearse"]:
            same_file = [s for s in self._paths.get(str(path), []) if s != sha and self._checks[s]["analyze"]]
            if same_file:
                raise Refused("changed", f"{path.name} changed since it was checked (sha256 now {sha[:12]}, checked "
                                         f"{same_file[-1][:12]}): run protocol_analyze and twin_rehearse on it again. "
                                         "Nothing was sent.")
            if entry and entry["analyze"]:
                raise Refused("not_rehearsed", f"{path.name} passed protocol_analyze but not twin_rehearse in this "
                                               "session. Nothing was sent.")
            raise Refused("not_checked", f"{path.name} (sha256 {sha[:12]}) has not passed protocol_analyze and "
                                         "twin_rehearse in this session. Nothing was sent.")
        staged = pathlib.Path(entry["staged"])
        if not staged.is_file() or _sha(staged.read_bytes()) != sha:
            raise Refused("changed", f"the checked copy {staged} changed on disk; check the protocol again. Nothing "
                                     "was sent.")
        return entry

    def _robot_cli(self, *argv) -> tuple[int | None, list[str], str | None]:
        """flexbench.robot's own command (followup_run.run_robot), quiet: (rc, printed lines, error)."""
        with contextlib.redirect_stdout(io.StringIO()):
            return run_robot(list(argv))

    def _net(self) -> list[str]:
        return ["--host", self.host, "--port", str(self.port), "--timeout", str(self.timeout)]

    def _run_id(self, c: robot.Client, run_id: str | None) -> str:
        rid = run_id or robot.current_run_id(c)
        if not rid:
            raise ToolError("no_run", "the robot has no current run; name one (flex_runs lists them)")
        if not RUN_ID.fullmatch(rid):
            raise Refused("bad_run_id", f"{rid!r} is not a run id")
        return rid

    # -------------------------------------------------- read-only robot tools
    def _t_flex_status(self) -> dict:
        c = self._reader()
        ident = self._ident(c)
        h = c.get("/health")
        door = self._route_status(c, "/robot/door/status", "door")
        estop = self._route_status(c, "/robot/control/estopStatus", "E-stop")
        rid = robot.current_run_id(c)
        cur = None
        if rid:
            run = c.get(f"/runs/{rid}").get("data") or {}
            _, total = robot.fetch_commands(c, rid, 0, 1)
            recent, _ = robot.fetch_commands(c, rid, max(0, total - 5), total)
            cur = {"id": rid, "status": run.get("status"), "status_line": robot.status_line(run, recent),
                   "protocol_id": run.get("protocolId"), "last_step": robot.last_step(c, rid), "commands": total,
                   "errors": run.get("errors") or []}
        return {"robot": {k: h.get(k) for k in ("name", "robot_serial", "robot_model", "api_version",
                                                 "system_version", "fw_version")},
                "instruments": [{k: i.get(k) for k in ("mount", "instrumentType", "instrumentName",
                                                       "instrumentModel", "serialNumber", "ok")}
                                for i in ident["instruments"]],
                "door": door, "estop": estop, "current_run": cur}

    @staticmethod
    def _route_status(c: robot.Client, path: str, what: str) -> str | None:
        """data.status of a read-only status route; a robot without the route answers 404."""
        try:
            return (c.get(path).get("data") or {}).get("status")
        except robot.RobotError as e:
            if e.status != 404:
                raise
            return f"unknown (no {what} route)"

    def _t_flex_runs(self, last: int = 10) -> dict:
        c = self._reader()
        runs = c.get("/runs", pageLength=last).get("data") or []
        names: dict = {}
        return {"runs": [{"id": r.get("id"), "status": r.get("status"), "current": r.get("current"),
                          "created": r.get("createdAt"), "protocol_id": r.get("protocolId"),
                          "protocol": robot.protocol_name(c, r.get("protocolId"), names),
                          "labware_offsets": len(r.get("labwareOffsets") or [])} for r in reversed(runs)]}

    def _t_flex_run_commands(self, run_id: str | None = None, start: int | None = None, count: int = 100) -> dict:
        c = self._reader()
        rid = self._run_id(c, run_id)
        run = c.get(f"/runs/{rid}").get("data") or {}
        _, total = robot.fetch_commands(c, rid, 0, 1)
        recent, _ = robot.fetch_commands(c, rid, max(0, total - 5), total)
        first = start if start is not None else max(0, total - count)
        cmds, total = robot.fetch_commands(c, rid, first, first + count)
        keep = ("message", "wellName", "volume", "flowRate", "pushOut", "labwareId", "pipetteName", "loadName")
        return {"run_id": rid, "status": run.get("status"), "status_line": robot.status_line(run, recent),
                "total": total, "start": first,
                "commands": [{"index": first + i, "id": x.get("id"), "commandType": x.get("commandType"),
                              "status": x.get("status"), "intent": x.get("intent"),
                              "params": {k: v for k, v in (x.get("params") or {}).items() if k in keep},
                              "error": {k: (x.get("error") or {}).get(k) for k in ("errorType", "errorCode", "detail")}
                              if x.get("error") else None,
                              "startedAt": x.get("startedAt"), "completedAt": x.get("completedAt")}
                             for i, x in enumerate(cmds)]}

    # -------------------------------------------------- offline tools
    def _plan_spec(self, name: str):
        from .protocols import SPECS, file_name
        return next(((a, f, p, d, part, extra) for a, f, p, d, part, extra in SPECS
                     if file_name(a, f, p, part) == name), None)

    def _t_protocols_list(self) -> dict:
        out = []
        for root in self.roots:
            for path in sorted(root.glob("*.py")) if root.is_dir() else []:
                sha = _sha(path.read_bytes())
                spec = self._plan_spec(path.name)
                entry = self._checks.get(sha) or {}
                out.append({"name": path.name, "path": str(path), "sha256": sha,
                            "plan": None if spec is None else {"assay": spec[0], "fmt": spec[1], "pipette": spec[2],
                                                               "days": spec[3], **spec[5]},
                            "analyzed": bool(entry.get("analyze")), "rehearsed": bool(entry.get("rehearse")),
                            "uploaded": (self._uploaded.get(sha) or {}).get("protocol_id")})
        return {"protocols": out, "folders": [str(r) for r in self.roots]}

    def _t_protocol_describe(self, protocol: str) -> dict:
        path, sha = self._resolve(protocol)
        src = path.read_text()
        k = rr.read_constants(src)
        ops = k.get("OPS") or []
        return {"name": path.name, "path": str(path), "sha256": sha, "metadata": k.get("metadata"),
                "requirements": k.get("requirements"), "pipette": k.get("PIPETTE"),
                "deck": {slot: {"role": role, "loadName": ln, "label": label}
                         for role, (ln, slot, label) in (k.get("LABWARE") or {}).items()},
                "tips": [{"tips": t, "loadName": ln, "slot": s} for t, ln, s in
                         (r if len(r) == 3 else ("tips", *r) for r in k.get("TIPRACKS") or [])],
                "trash": k.get("TRASH"),
                "liquids": [{"labware": lw, "well": w, "name": n, "volume_uL": v} for lw, w, n, v in
                            k.get("LIQUIDS") or []],
                "steps": [{"id": op.get("id"), "step": op.get("step"), "note": op.get("note"),
                           "tips": op.get("tips"), "transfers": len(op.get("transfers") or [])}
                          if op.get("op") == "group" else {"id": op.get("id"), "pause": op.get("text")}
                          for op in ops],
                "runtime_parameters": re.findall(r'variable_name="(\w+)"', src),
                "uses_liquid_classes": "liquid_class" in src,
                "flexbench_protocol": bool(ops), "plan": self._plan_spec(path.name) is not None}

    def _t_protocol_simulate(self, protocol: str) -> dict:
        from .protocols import simulate
        path, sha = self._resolve(protocol)
        self._stage(path, sha)
        with self._private(sha) as f:
            res = simulate(f, sandbox_dir=self._code_dir(f.parent))
        if res.get("ok") is False:
            raise ToolError("simulate_failed", res["summary"], {"sha256": sha, **res})
        return {"sha256": sha, "name": path.name, "sandbox": sandbox.available(), **res}

    def _t_protocol_analyze(self, protocol: str, runtime_parameters: dict | None = None) -> dict:
        path, sha = self._resolve(protocol)
        staged = self._stage(path, sha)
        if self.analyzer is None:
            from .engine import analyze as analyzer
        else:
            analyzer = self.analyzer
        try:
            with self._private(sha) as f:
                if self.analyzer is None:
                    ana = analyzer(f, runtime_parameters or None, sandbox_dir=self._code_dir(f.parent))
                else:
                    ana = analyzer(f, runtime_parameters or None)
        except Refused:
            raise
        except Exception as e:      # the engine's own failure (RuntimeError, a timeout): the check fails
            raise ToolError("analysis_failed", f"{type(e).__name__}: {str(e)[-1500:]}", {"sha256": sha}) from None
        if ana.get("result") != "ok" or ana.get("errors"):
            raise ToolError("analysis_failed", f"result {ana.get('result')}, errors {ana.get('errors')}",
                            {"sha256": sha})
        afile = self.records / "analyses" / f"{sha}.json"
        write_replace(afile, ana)
        self._analyses[sha] = ana
        entry = self._checks[sha]
        entry["analyze"] = {"at": _iso(self.clock()), "commands": len(ana.get("commands") or []),
                            "runtime_parameters": runtime_parameters or {}, "file": str(afile)}
        entry["rehearse"] = None     # a new analysis needs a new rehearsal
        return {"sha256": sha, "name": path.name, "checked_copy": str(staged), "result": "ok",
                "commands": len(ana.get("commands") or []),
                "command_types": dict(collections.Counter(c.get("commandType") for c in ana.get("commands") or [])),
                "labware": [f"{x.get('loadName')} in {(x.get('location') or {}).get('slotName', '?')}"
                            for x in ana.get("labware") or []],
                "pipettes": [f"{x.get('pipetteName')} on {x.get('mount')}" for x in ana.get("pipettes") or []],
                "runtime_parameters": {x.get("variableName"): x.get("value") for x in
                                       ana.get("runTimeParameters") or []},
                "analysis_file": str(afile), "stand_in": ana.get("flexbench_stand_in"),
                "sandbox": sandbox.available() if self.analyzer is None else None}

    def _t_twin_rehearse(self, protocol: str, plan_file: str | None = None, days: list | None = None) -> dict:
        from . import engine, twin
        from .sim import Sim
        path, sha = self._resolve(protocol)
        entry = self._checks.get(sha)
        if not entry or not entry["analyze"]:
            raise Refused("not_analyzed", f"{path.name} (sha256 {sha[:12]}) has no passing protocol_analyze in this "
                                          "session; analyze it first")
        staged = pathlib.Path(entry["staged"])
        src = self._bytes[sha].decode("utf-8", "replace")
        if "liquid_class" in src:
            return self._rehearse_liquid_class(staged, sha, entry)
        bad = unmodeled(self._analyses[sha], src)
        if bad:
            raise ToolError("rehearsal_failed", "the twin does not model " + "; ".join(bad) + ", so a rehearsal "
                            "cannot vouch for this protocol. Nothing was sent.", {"sha256": sha, "unmodeled": bad})
        plan, days = self._plan(entry["name"], plan_file, days)
        criterion = rr.pass_criterion(REHEARSAL_CRITERION, _iso(self.clock()))   # fixed before the twin runs
        ana = self._analyses[sha]
        lift = float(next((p.get("value") for p in ana.get("runTimeParameters") or []
                           if p.get("variableName") == "lift_mm"), 0.0) or 0.0)
        with self._private(sha) as f:
            eng, eng_groups = engine.engine_strokes(ana, f)
        events = Sim(plan, seed=0, nominal=True, infinite=True).run(days=days).events
        tw, tw_groups = engine.twin_strokes(events, lift=lift)
        diffs = engine.compare(eng, tw)
        out_dir = self.records / "twin" / sha[:16]
        replay = out_dir / "twin.json"
        write_replace(replay, twin.export(plan, f"rehearse-{sha[:12]}", entry["name"], days=days))
        record = rr.from_sim(plan, days=days, protocol_file=staged, raw_dir=out_dir, criterion=criterion,
                             twin_file=replay, lift_mm=lift)
        rr.save(record, out_dir / "twin.runrecord.json")
        joined = rr.join(record, rr.from_engine_analysis(ana, protocol_file=staged))
        blocking = [c["name"] for c in plan.get("checks") or [] if not c["ok"] and c.get("level", "fail") == "fail"]
        under = record["source"]["underflows"]
        ok = not diffs and eng_groups == tw_groups and not blocking and not under and joined["ok"]
        vol = next(p for p in record["outcome"]["predicted"] if p["quantity"] == "well volume")["values"]
        res = {"sha256": sha, "name": entry["name"], "ok": ok, "pass_criterion": criterion,
               "strokes": {"engine": len(eng), "twin": len(tw), "diffs": diffs[:10]},
               "groups_match": eng_groups == tw_groups, "step_keys": {k: joined[k] for k in
                                                                     ("pairs", "twin_only", "robot_only")},
               "blocking_checks": blocking, "underflows": under[:10],
               "predicted_plate": {"labware": plan.get("plate_lw"), "wells": len(vol), "units": "uL",
                                   "min_uL": min(vol.values()) if vol else None,
                                   "max_uL": max(vol.values()) if vol else None},
               "predicted_robot_seconds": round(sum(e["completedAt"] - e["startedAt"] for e in events
                                                    if e["commandType"] != "waitForResume"), 1),
               "twin_replay_file": str(replay), "twin_record_file": str(out_dir / "twin.runrecord.json"),
               "note": "SIMULATED: nominal simulator (every stroke moves its planned volume, no pipetting noise; the "
                       "liquid model is not fitted to real plates) and the timing model"}
        if not ok:
            raise ToolError("rehearsal_failed", "the twin rehearsal did not pass: " + "; ".join(
                x for x in [f"{len(diffs)} stroke differences" if diffs else "",
                            "step groups differ" if eng_groups != tw_groups else "",
                            f"blocking checks {blocking}" if blocking else "",
                            f"{len(under)} source wells run dry" if under else "",
                            "step keys do not pair" if not joined["ok"] else ""] if x), res)
        entry["rehearse"] = {"at": _iso(self.clock()), "record": res["twin_record_file"]}
        return res

    def _plan(self, name: str, plan_file: str | None, days):
        from .design import Config, build
        if plan_file:
            p = pathlib.Path(plan_file).expanduser().resolve()
            if not p.is_file() or not any(p.is_relative_to(r) for r in self.roots + [self.records]):
                raise Refused("no_plan", f"{plan_file} is not a plan JSON in a protocol folder or the records folder")
            return json.loads(p.read_text()), days
        spec = self._plan_spec(name)
        if spec is None:
            raise ToolError("no_plan", f"{name} is not named as a flexbench plan's protocol; give plan_file (the plan "
                                       "JSON it was rendered from)")
        assay, fmt, pip, spec_days, _part, extra = spec
        return build(Config(assay=assay, fmt=fmt, pipette=pip, **extra)), days if days is not None else spec_days

    def _rehearse_liquid_class(self, staged: pathlib.Path, sha: str, entry: dict) -> dict:
        try:
            lh = importlib.import_module("flexbench.lhproto")
        except ImportError:
            raise ToolError("not_available", "this protocol uses liquid classes; the twin for liquid-class protocols "
                                             "(flexbench.lhproto) is not in this tree, so it cannot be rehearsed",
                            {"sha256": sha}) from None
        if not hasattr(lh, "rehearse"):
            raise ToolError("not_available", "this protocol uses liquid classes, and the twin cannot rehearse "
                                             "liquid-class protocols yet, so these tools cannot send it. Nothing was "
                                             "sent.", {"sha256": sha})
        res = json.loads(json.dumps(lh.rehearse(str(staged)), default=str))
        if not res.get("ok"):
            raise ToolError("rehearsal_failed", "the liquid-class rehearsal did not pass", res)
        entry["rehearse"] = {"at": _iso(self.clock()), "by": "flexbench.lhproto"}
        return {"sha256": sha, "label": "SIMULATED", **res}

    def _t_layout_search(self, **args) -> dict:
        try:
            ls = importlib.import_module("flexbench.layout_search")
        except ImportError:
            raise ToolError("not_available", "the deck layout search (flexbench.layout_search) is not in this "
                                             "tree") from None
        if not hasattr(ls, "search"):
            raise ToolError("not_available", "flexbench.layout_search has no search()")
        return json.loads(json.dumps(ls.search(**args), default=str))

    # -------------------------------------------------- run records
    def _t_run_record_get(self, run_id: str | None = None, full: bool = False) -> dict:
        c = self._reader()
        ident = self._ident(c)
        rid = self._run_id(c, run_id or (self._started[-1] if self._started else None))
        path, doc = robot.pull_run(c, rid, self.records / "runs")
        if rid in self._started:
            record = rr.from_toolbox_session(self.records, rid)
        else:
            record = rr.from_robot_log(path, identity=ident)
        out = rr.save(record, self.records / "records" / f"{rid}.runrecord.json")
        joined = None
        sha = next((s for s, u in self._uploaded.items() if u["protocol_id"] == doc["data"].get("protocolId")), None)
        rehearsal = (self._checks.get(sha) or {}).get("rehearse") or {}
        if rehearsal.get("record"):
            joined = rr.join(json.loads(pathlib.Path(rehearsal["record"]).read_text()), record)
        failed = [{"i": s["i"], "key": s["key"], "commandType": s["commandType"], "error": s["error"]}
                  for s in record["steps"] if s["status"] == "failed"]
        res = {"run_id": rid, "record_file": str(out), "record_label": record["label"],
               "evidence": record.get("evidence"), "run_status": record["source"]["run_status"],
               "steps": len(record["steps"]),
               "keyed_steps": sum(1 for s in record["steps"] if s["key"]), "failed_steps": failed,
               "counts": record["counts"], "not_counting_because": record["not_counting_because"],
               "join_with_twin": None if joined is None else {k: joined[k] for k in (
                   "pairs", "ok", "twin_only", "robot_only", "duplicates")} | {"diffs": joined["diffs"][:10]}}
        if full:
            res["record"] = record
        return res

    # -------------------------------------------------- gated tools
    def _t_flex_upload(self, protocol: str, mode: str) -> dict:
        path, sha = self._resolve(protocol)
        entry = self._gate_checked(path, sha)
        with self._private(sha) as f, _tap() as sent:
            rc, lines, err = self._robot_cli("upload", str(f), *self._net(), "--mode", mode, "--wait", "300",
                                             "--every", "0.25")
        pid = next((r.get("data_id") for r in sent if r["method"] == "POST" and r["path"] == "/protocols"
                    and r.get("data_id")), None)
        res = {"sha256": sha, "name": entry["name"], "mode": mode, "protocol_id": pid, "robot_rc": rc,
               "robot_output": [ln for ln in lines if ln.strip()][-12:]}
        if rc != 0 or not pid:
            raise ToolError("upload_failed", err or (lines[-1] if lines else f"robot upload returned {rc}"), res)
        differs = self._robot_analysis_matches(pid, sha)
        if differs:
            raise ToolError("upload_mismatch", f"the robot's analysis of protocol {pid} does not match the checked "
                                               f"file ({differs}); do not start it", res)
        self._uploaded[sha] = {"protocol_id": pid, "mode": mode, "at": _iso(self.clock())}
        res["next"] = ("the operator does Labware Position Check in the App on a run of this protocol and issues a go "
                       "token (python -m flexbench.go issue); then flex_start with offsets_from_run set to that run")
        return res

    def _t_flex_start(self, protocol: str, mode: str, offsets_from_run: str, token: str | None = None) -> dict:
        path, sha = self._resolve(protocol)
        entry = self._gate_checked(path, sha)
        up = self._uploaded.get(sha)
        if not up:
            raise Refused("not_uploaded", f"{entry['name']} was not uploaded in this session (flex_upload first). "
                                          "Nothing was sent.")
        if not RUN_ID.fullmatch(offsets_from_run):
            raise Refused("bad_run_id", f"{offsets_from_run!r} is not a run id. Nothing was sent.")
        if token is not None and not go.ID_RE.fullmatch(token):
            raise Refused("no_token", f"{token!r} is not a go token id. Nothing was sent.")
        serial = str(self._reader().get("/health").get("robot_serial") or "")
        if not serial:
            raise Refused("no_serial", "the robot reported no serial, so no go token can match it. Nothing was sent.")
        tok, why = go.select(self.go_dir, sha, serial, mode, self.clock(), token)
        if why:
            raise Refused(why[0], why[1] + ". Nothing was sent.")
        info = {"at": _iso(self.clock()), "session": self.session, "records": str(self.records)}
        if not go.consume(self.go_dir, tok, info):
            raise Refused("token_used", f"go token {tok['id']} was spent or revoked a moment ago. Nothing was sent.")
        with _tap() as sent:            # this call's requests are the session's too
            rc, lines, err = self._robot_cli("start", *self._net(), "--protocol-id", up["protocol_id"], "--mode", mode,
                                             "--offsets-from-run", offsets_from_run, "--go")
        out = [ln for ln in lines if ln.strip() and not ln.startswith("###")]
        posted = [r for r in sent if r["method"] == "POST"]
        tinfo = {"id": tok["id"], "operator": tok.get("operator"), "issued_at": tok.get("issued_at"),
                 "expires_at": tok.get("expires_at"), "pass_criterion": tok.get("pass_criterion")}
        if not posted:                       # robot.py refused before sending anything: the token stays valid
            go.restore(self.go_dir, tok)
            raise Refused("robot_refused", next((ln for ln in out if ln.startswith("REFUSED")), err or (
                out[-1] if out else f"robot start returned {rc}")) + " The go token stays valid.",
                {"sha256": sha, "robot_rc": rc, "robot_output": out[-12:]})
        rid = next((r.get("data_id") for r in posted if r["path"] == "/runs" and r.get("data_id")), None)
        played = rid is not None and any(r["path"] == f"/runs/{rid}/actions" and r.get("action") == "play" and
                                         r.get("status") in (200, 201) and not r.get("error") for r in posted)
        playing = True if played and rc == 0 else None
        go.mark_used(self.go_dir, tok["id"], {"run_id": rid, "robot_rc": rc, "playing": playing is not None})
        if rid:
            self._started.append(rid)
        res = {"run_id": rid, "playing": playing is not None, "mode": mode, "sha256": sha,
               "protocol_id": up["protocol_id"], "protocol_file": entry["staged"], "offsets_from_run": offsets_from_run,
               "token": tinfo, "robot_rc": rc, "robot_output": out[-12:]}
        if rc != 0 or not playing:
            raise ToolError("start_failed", err or (out[-1] if out else f"robot start returned {rc}") +
                            " The go token is spent.", res)
        return res

    def _t_flex_stop(self, run_id: str | None = None) -> dict:
        rid = self._run_id(self._reader(), run_id)
        state, msg = robot.send_action(robot.Client(self.host, self.port, self.timeout, read_only=False), rid, "stop")
        if state != "ok":
            raise ToolError("stop_" + state, msg, {"run_id": rid})
        return {"run_id": rid, "stopped": True, "action_id": msg,
                "note": "a moving robot halts, then homes its gantry; check the pipette for tips before the next run"}
