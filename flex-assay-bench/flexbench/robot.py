"""Opentrons Flex robot-server HTTP API helper (port 31950), standard library only.

  python -m flexbench robot status --host IP             robot, software, instruments, current run and step
  python -m flexbench robot runs --host IP               recent runs: id, status, created, offsets, protocol
  python -m flexbench robot watch --host IP [--run ID]   follow a run; when it ends save out/runs/<run_id>.json
  python -m flexbench robot pull --host IP --run ID      run summary + full command list -> out/runs/<run_id>.json
  python -m flexbench robot upload FILE --host IP --mode practice|real
  python -m flexbench robot start --host IP --protocol-id ID --mode practice|real --offsets-from-run RUN_ID --go
  python -m flexbench robot pause --host IP --run ID
  python -m flexbench robot stop --host IP --run ID --go

status, runs, watch and pull use a client that refuses anything but GET before it reaches the
network, so they cannot move the robot. upload adds a protocol and waits for the robot's analysis
(no motion). start is the only command that sets a protocol moving: it refuses without --mode, --go
and --offsets-from-run (labware offsets copied from an earlier run of the same protocol on which
Labware Position Check was done in the App; there is no way to skip it), prints a PRACTICE or REAL
banner first, and never retries. pause and stop act on a run that is already moving: pause needs
only the run id; stop (the run ends for good) needs --go.

API checked on 6 Dec 2026 from source code, not on a robot:
- Opentrons robot-server (github.com/Opentrons/opentrons, robot-server/robot_server/) at tag v8.8.2,
  the last 8.x release, and at tag v10.1.0, the latest release and the version of the opentrons
  package in .venv. Every point below reads the same in both tags.
  - router.py, versioning.py: every route used here, /health included, needs the Opentrons-Version
    header (an integer >= 2, or "*" for the newest; API_VERSION is 4). We send "3", the value the
    Opentrons App itself sends (api-client/src/request.ts in both tags).
  - health/: GET /health -> name, robot_model ("OT-3 Standard" is the Flex), api_version,
    fw_version, system_version, minimum/maximum_protocol_api_version, robot_serial (no "data" wrapper).
  - instruments/: GET /instruments -> {"data": [...]} with mount, instrumentType, instrumentName,
    instrumentModel, serialNumber, ok. An entry with ok false (attached, not ready: its firmware has
    to be updated) has no mount, only subsystem (pipette_left, pipette_right, gripper; see
    subsystems/models.py) and server routes. On the Flex it refreshes the instrument cache; it sends
    no motion command.
  - runs/router/base_router.py, runs/run_models.py: POST /runs {"data": {protocolId, labwareOffsets,
    runTimeParameterValues, runTimeParameterFiles}} -> 201, or 409 RunAlreadyActive. A new run
    replaces a current run that was never played; that run then ends "stopped" with no startedAt
    (protocol_runner/run_orchestrator.py stop and finish; protocol_engine/state/commands.py), which
    watch, when it follows the current run, reads as replaced, not ended. A labwareOffsets
    item is {definitionUri, location, vector} (every version) or {definitionUri, locationSequence,
    vector} (from 8.4.0; v8.3.2 takes only the first form). GET /runs?pageLength=N -> the N newest
    runs, oldest first, with links.current.href = /runs/<id> while a run is current. A run carries
    status, current, createdAt, startedAt, completedAt, protocolId, errors, labwareOffsets and
    runTimeParameters (variableName, type, value, default; csv_file ones carry file.id).
  - runs/router/commands_router.py: GET /runs/<id>/commands?cursor=C&pageLength=N (default 20, no
    maximum) -> data, meta.cursor, meta.totalLength. Without a cursor the server picks the page around
    the current command, so we always send one. A cursor at or past the end is clamped to the last
    command (api protocol_engine/state/commands.py get_slice; runs/run_store.py get_commands_slice),
    so asking for "what is new" when nothing is new returns the last command again; meta.cursor
    says where the page really starts, and fetch_commands drops what it already has. Command
    summaries carry id, key, commandType, status, params, createdAt, startedAt, completedAt, error,
    intent, notes (no result).
  - runs/router/actions_router.py, runs/action_models.py: POST /runs/<id>/actions {"data":
    {"actionType": "play" | "pause" | "stop" | ...}} -> 201; 409 RunActionNotAllowed, or 409
    RunStopped when the run is not the current run.
  - protocols/router.py, protocols/analysis_models.py: POST /protocols, multipart field "files" ->
    201 new, or 200 when a file with the same content is already there (same id, no forced
    re-analysis; 503 LastAnalysisPending while that file's last analysis still runs). GET
    /protocols/<id>/analyses/<analysisId> -> status pending | completed; a completed one has result
    (ok | not-ok | parameter-value-required), errors[] (errorType, errorCode, detail, wrappedErrors),
    labware, pipettes, runTimeParameters, commands.
  - labware_offsets/router.py: the robot-wide store (/labwareOffsets) moves nothing by itself;
    offsets act only once they are on a run, which is why start copies them from a run.
- What pause and stop do, at 10.1.0 only (the opentrons package in .venv: protocol_engine/
  protocol_engine.py request_pause, request_stop and finish, execution/hardware_stopper.py,
  protocol_runner/run_orchestrator.py stop; robot-server runs/run_orchestrator_store.py sets no
  post-run state when it creates a run, so the default applies): pause holds the hardware at its
  next move, in the middle of a command. stop on a run that was played halts at once, then homes
  the gantry (X, Y and the Z axes, gripper included; not the plungers), with no automatic tip drop
  for Flex protocols at API 2.16 and later; a run never played is stopped where it is, no motion.
- Opentrons App at tag v8.8.2: app/src/resources/runs/useCloneRun.ts ("run again") copies protocolId,
  the newest offset per definitionUri and location, and the run-time parameter values; start does
  the same. app/src/organisms/Desktop/Devices/hooks/useDownloadRunLog.ts ("Download run log") saves
  {...GET /runs/<id> body, "commands": GET /runs/<id>/commands body}; pull writes that shape too.
- docs.opentrons.com/http/api_reference.html ("Opentrons HTTP API Spec (4)"): the header rule and
  the POST /runs request sample.
Access control (new since 8.8.2): in v10.1.0 write routes also depend on require_scopes, for example
robot_control.write on run actions (server-utils/server_utils/auth/). A robot set up with an auth
server then wants an OAuth 2 bearer token; one without an auth server allows every request
("Access control will be disabled"). This tool sends no token and handles no logins: on a robot
with access control on, the robot refuses upload, start, pause and stop (HTTP 401 or 403, printed
with a hint), and those steps are done in the App instead.
Not verified: anything on a real robot; robot software 9.x (not read; 8.8.2 and 10.1.0 agree on all
of the above); whether GET routes need a login when access control is on; that the App's newer
Labware Position Check always leaves its offsets on the run it was done for (the server
documentation implies it); pause and stop at 8.8.2 (read at 10.1.0 only). Deck configuration
conflicts are not checked here: the App checks them during run setup, before Labware Position Check.
"""
from __future__ import annotations

import argparse
import datetime as dt
import http.client
import json
import os
import pathlib
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "out" / "runs"
PORT = 31950
API_HEADER = {"Opentrons-Version": "3"}    # the value the Opentrons App sends
PAGE = 500                                 # commands per request when paging (the server has no maximum)
FLEX = "OT-3 Standard"
MODES = ("practice", "real")
TERMINAL = ("succeeded", "failed", "stopped")
PAUSE_TYPES = ("waitForResume", "pause")
FINISHED = ("succeeded", "failed")         # command statuses; queued and running ones are not finished
STEP_RE = re.compile(r"^g\d{3} \w+:")      # "g001 diluent: ..." before every group (ingest.GROUP_RE)
SUBSYSTEM_MOUNT = {"pipette_left": "left", "pipette_right": "right", "gripper": "extension"}


class RobotError(Exception):
    """The robot answered with an HTTP error (JSON:API body: errors[0].id, detail, errorCode)."""

    def __init__(self, method: str, path: str, status: int, error_id: str = "", detail: str = "", code: str = ""):
        self.method, self.path, self.status = method, path, status
        self.error_id, self.detail, self.code = error_id, detail, code
        hint = (" (the robot has access control on and this tool sends no login token: do this step in the App)"
                if status in (401, 403) else "")
        super().__init__(f"{method} {path}: HTTP {status} {error_id} {detail}".strip() + hint)

    @classmethod
    def from_body(cls, method: str, path: str, status: int, raw: bytes) -> RobotError:
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            body = {"detail": raw[:300].decode("utf-8", "replace")}
        err = (body.get("errors") or [body])[0] if isinstance(body, dict) else {}
        return cls(method, path, status, str(err.get("id") or err.get("title") or ""),
                   str(err.get("detail") or ""), str(err.get("errorCode") or ""))


class ReadOnlyError(RuntimeError):
    """A read-only client was asked to send something other than GET."""


def base_url(host: str, port: int = PORT) -> str:
    """'10.0.0.5' -> http://10.0.0.5:31950. 'IP:PORT', '[IPv6]:PORT' and http:// URLs are kept."""
    h = host.strip().rstrip("/")
    if "://" in h:
        return h
    if h.startswith("["):
        return "http://" + h if "]:" in h else f"http://{h}:{port}"
    if h.count(":") == 1:
        return "http://" + h
    if h.count(":") > 1:
        h = f"[{h}]"
    return f"http://{h}:{port}"


class Client:
    """Minimal robot-server client. read_only=True (the default) refuses anything but GET locally."""

    def __init__(self, host: str, port: int = PORT, timeout: float = 10.0, read_only: bool = True):
        self.base = base_url(host, port)
        self.timeout = timeout
        self.read_only = read_only
        self.last_status: int | None = None
        # never through a proxy: the robot is on the local network
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self, method: str, path: str, query: dict | None = None, body: bytes | None = None,
                ctype: str | None = None, timeout: float | None = None):
        if self.read_only and method != "GET":
            raise ReadOnlyError(f"read-only client refused {method} {path}")
        url = self.base + path
        if query:
            url += "?" + urllib.parse.urlencode({k: ("true" if v else "false") if isinstance(v, bool) else v
                                                 for k, v in query.items() if v is not None})
        headers = dict(API_HEADER, Accept="application/json")
        if ctype:
            headers["Content-Type"] = ctype
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=timeout or self.timeout) as r:
                self.last_status, raw = r.status, r.read()
        except urllib.error.HTTPError as e:
            self.last_status = e.code
            try:
                body = e.read()
            except (OSError, http.client.HTTPException):
                body = b""
            raise RobotError.from_body(method, path, e.code, body) from None
        except http.client.HTTPException as e:   # a cut-off or garbled answer: a network blip, like no answer
            raise ConnectionError(f"broken answer ({type(e).__name__}: {e})") from None
        return json.loads(raw) if raw.strip() else {}

    def get(self, path: str, **query):
        return self.request("GET", path, query=query or None)

    def post(self, path: str, data, timeout: float | None = None):
        """POST {"data": data} as JSON."""
        return self.request("POST", path, body=json.dumps({"data": data}).encode(), ctype="application/json",
                            timeout=timeout)

    def post_file(self, path: str, field: str, file: pathlib.Path, timeout: float | None = None):
        """POST one file as multipart/form-data under `field`."""
        boundary = "flexbench" + uuid.uuid4().hex
        name = re.sub(r'["\r\n]', "_", file.name)
        head = (f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="{name}"\r\n'
                "Content-Type: application/octet-stream\r\n\r\n").encode()
        body = head + file.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        return self.request("POST", path, body=body, ctype=f"multipart/form-data; boundary={boundary}",
                            timeout=timeout)


# ------------------------------------------------------------------ small helpers
def _when(ts) -> dt.datetime | None:
    if not ts:
        return None
    try:
        t = dt.datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def _local(ts, fmt: str = "%Y-%m-%d %H:%M") -> str:
    t = _when(ts)
    return t.astimezone().strftime(fmt) if t else "-"


def _clock(ts=None) -> str:
    """HH:MM:SS local time of a robot timestamp, or of now."""
    return _local(ts, "%H:%M:%S") if ts else dt.datetime.now().strftime("%H:%M:%S")


def _reason(e: BaseException) -> str:
    return str(getattr(e, "reason", None) or e)


def _err(e: dict | None) -> str:
    if not e:
        return "no details"
    code = f" ({e['errorCode']})" if e.get("errorCode") else ""
    return f"{e.get('errorType') or 'error'}{code}: {e.get('detail') or ''}".strip()


def _where(loc) -> str:
    if isinstance(loc, dict):
        for k in ("slotName", "addressableAreaName"):
            if loc.get(k):
                return str(loc[k])
        if loc.get("moduleId"):
            return "a module"
        if loc.get("labwareId"):
            return "an adapter"
    return str(loc)


def _api(v) -> str:
    return ".".join(str(x) for x in v) if v else "?"


def _host_args(a) -> str:
    return f"--host {a.host}" + (f" --port {a.port}" if a.port != PORT else "")


def _refuse(msg: str) -> int:
    print(f"REFUSED: {msg}")
    return 2


# ------------------------------------------------------------------ reading
def protocol_label(p: dict) -> str:
    md = p.get("metadata") or {}
    main = next((f.get("name") for f in p.get("files") or [] if f.get("role") == "main"), None)
    return md.get("protocolName") or main or p.get("id") or "?"


def protocol_name(c: Client, pid: str | None, cache: dict | None = None) -> str:
    if not pid:
        return "(no protocol)"
    if cache is not None and pid in cache:
        return cache[pid]
    try:
        name = protocol_label(c.get(f"/protocols/{pid}").get("data") or {})
    except RobotError as e:
        if e.status != 404:
            raise
        name = "(protocol no longer on the robot)"
    if cache is not None:
        cache[pid] = name
    return name


def current_run_id(c: Client) -> str | None:
    body = c.get("/runs", pageLength=1)
    href = ((body.get("links") or {}).get("current") or {}).get("href") or ""
    if href:
        return href.rstrip("/").rsplit("/", 1)[-1]
    return next((r.get("id") for r in body.get("data") or [] if r.get("current")), None)


def fetch_commands(c: Client, run_id: str, start: int = 0, end: int | None = None) -> tuple[list, int]:
    """Commands start..end-1 of a run (end None: through the newest), following the cursor
    pagination. Returns (commands, totalLength as the server last reported it)."""
    out, cur, total = [], start, start
    while end is None or cur < end:
        want = PAGE if end is None else min(PAGE, end - cur)
        body = c.get(f"/runs/{run_id}/commands", cursor=cur, pageLength=want)
        meta = body.get("meta") or {}
        data = body.get("data") or []
        try:
            got = int(meta.get("cursor", cur))
        except (TypeError, ValueError):
            got = cur
        if got < cur:   # a cursor at or past the end comes back clamped to the last command: drop the overlap
            data = data[cur - got:]
        data = data[:want]
        total = int(meta.get("totalLength", cur + len(data)))
        out += data
        cur += len(data)
        if not data or cur >= (total if end is None else min(end, total)):
            break
    return out, total


def step_message(cmd: dict) -> str | None:
    """The message of a 'gNNN step: ...' comment command, else None."""
    if cmd.get("commandType") != "comment":
        return None
    msg = str((cmd.get("params") or {}).get("message") or "")
    return msg if STEP_RE.match(msg) else None


def last_step(c: Client, run_id: str) -> str | None:
    """The run's newest 'gNNN step: ...' comment, scanning back from the newest command."""
    _, end = fetch_commands(c, run_id, 0, 1)
    while end > 0:
        start = max(0, end - PAGE)
        cmds, _ = fetch_commands(c, run_id, start, end)
        for cmd in reversed(cmds):
            msg = step_message(cmd)
            if msg:
                return msg
        end = start
    return None


def pull_run(c: Client, run_id: str, out_dir: pathlib.Path) -> tuple[pathlib.Path, dict]:
    """Save GET /runs/<id> plus every command, in the App's run-log shape, to out_dir/<run_id>.json."""
    body = c.get(f"/runs/{run_id}")
    run = body.get("data") or {}
    cmds, total = fetch_commands(c, run_id)
    proto = None
    if run.get("protocolId"):
        try:
            p = c.get(f"/protocols/{run['protocolId']}").get("data") or {}
            proto = {"id": p.get("id"), "name": protocol_label(p), "files": p.get("files"),
                     "metadata": p.get("metadata"), "robotType": p.get("robotType"), "createdAt": p.get("createdAt")}
        except RobotError as e:
            if e.status != 404:
                raise
    doc = {"data": run, "links": body.get("links") or {},
           "commands": {"data": cmds, "meta": {"cursor": 0, "totalLength": total}},
           "protocol": proto,
           "pulled": {"by": "python -m flexbench robot pull", "robot": c.base,
                      "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                      "complete": len(cmds) >= total, "run_status": run.get("status")}}
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / (re.sub(r"[^A-Za-z0-9._-]", "_", run_id) + ".json")
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(doc, indent=1))
    os.replace(part, path)
    return path, doc


def print_timing(path: pathlib.Path) -> dict:
    """Per-step timing of a saved run log, as ingest reads it."""
    from . import ingest   # numpy and the simulator load only when a log is read
    try:
        log = ingest.parse_run_log(path)
    except (ValueError, KeyError, TypeError) as e:   # the log is saved either way
        print(f"  timing not split by step ({type(e).__name__}: {e})")
        return {}
    wall = f", {log['wall_seconds'] / 60:.1f} min first to last command" if log["wall_seconds"] is not None else ""
    print(f"  {log['n_commands']} commands; {log['seconds'] / 60:.1f} min of motion in the steps{wall}")
    for step, sec in log["per_step"].items():
        print(f"  {ingest.STEP_LABEL.get(step, step):34s} {sec:8.1f} s")
    for f in log["failed"]:
        print(f"  failed: {f}")
    return log


def status_line(run: dict, recent: list) -> str:
    """One line for a run status, with the pause message or the error where there is one."""
    st = run.get("status") or "?"
    last = recent[-1] if recent else {}
    if st == "paused":
        if last.get("commandType") in PAUSE_TYPES:
            return f"PAUSED by the protocol: {(last.get('params') or {}).get('message') or '(no message)'}"
        return "PAUSED (from the App, the touchscreen or flexbench robot pause)"
    if st == "blocked-by-open-door":
        return "PAUSED: the robot door is open"
    bad = next((x for x in reversed(recent) if x.get("status") == "failed"), None)
    if st.startswith("awaiting-recovery"):
        what = f"{bad.get('commandType')} failed: {_err(bad.get('error'))}" if bad else "a command failed"
        return f"ERROR RECOVERY ({st}): {what}. Choose what to do in the App or on the touchscreen"
    if st == "failed":
        errs = run.get("errors") or ([bad.get("error")] if bad and bad.get("error") else [])
        return "FAILED: " + ("; ".join(_err(e) for e in errs) if errs else "no error details from the robot")
    return {"idle": "IDLE: not started yet", "running": "RUNNING", "succeeded": "FINISHED: the run succeeded",
            "stopped": "STOPPED: the run was cancelled before its end", "stop-requested": "STOP REQUESTED",
            "finishing": "FINISHING (end-of-run steps)"}.get(st, st.upper())


def wait_analysis(c: Client, pid: str, proto: dict, wait_s: float, every: float) -> dict | None:
    """Poll the protocol's newest analysis until it completes; None if wait_s runs out first."""
    t0 = time.monotonic()
    while True:
        sums = proto.get("analysisSummaries") or []
        if sums:
            ana = c.get(f"/protocols/{pid}/analyses/{sums[-1]['id']}").get("data") or {}
            if ana.get("status") == "completed":
                return ana
        if time.monotonic() - t0 > wait_s:
            return None
        time.sleep(every)
        if not sums:
            proto = c.get(f"/protocols/{pid}").get("data") or {}


def latest_analysis(c: Client, pid: str) -> tuple[dict, dict | None]:
    p = c.get(f"/protocols/{pid}").get("data") or {}
    sums = p.get("analysisSummaries") or []
    return p, (c.get(f"/protocols/{pid}/analyses/{sums[-1]['id']}").get("data") or {}) if sums else None


def print_analysis(ana: dict) -> bool:
    """Print a completed analysis; True when the robot found no problem."""
    res, errs = ana.get("result"), ana.get("errors") or []
    print(f"analysis      {ana.get('id')}: {ana.get('status')}, result {res}")
    for e in errs:
        print(f"  error       {_err(e)}")
        for w in e.get("wrappedErrors") or []:
            print(f"    caused by {_err(w)}")
    if not errs:
        print("  errors      none")
    if ana.get("robotType") not in (None, FLEX):
        print(f"WARNING       written for {ana.get('robotType')}, not the Flex")
    print("labware       " + ("; ".join(f"{x.get('loadName')} in {_where(x.get('location'))}"
                                       for x in ana.get("labware") or []) or "-"))
    print("pipettes      " + ("; ".join(f"{x.get('pipetteName')} on {x.get('mount')}"
                                       for x in ana.get("pipettes") or []) or "-"))
    print("parameters    " + (", ".join(f"{x.get('variableName')}={x.get('value')!r}"
                                        for x in ana.get("runTimeParameters") or []) or "-"))
    print(f"commands      {len(ana.get('commands') or [])}")
    return res == "ok" and not errs


# ------------------------------------------------------------------ offsets for a new run
def _place(o: dict) -> str:
    return json.dumps(o.get("locationSequence") or o.get("location"), sort_keys=True)


def offsets_to_copy(run: dict) -> list[dict]:
    """A run's labware offsets as POST /runs items: the newest per labware and location (what the
    App's "run again" keeps), with `location` when the robot gave one (every server version takes
    it), else `locationSequence`."""
    offs = [o for o in run.get("labwareOffsets") or [] if o.get("definitionUri") and o.get("vector")]
    keep = [o for i, o in enumerate(offs)
            if not any(p["definitionUri"] == o["definitionUri"] and _place(p) == _place(o) for p in offs[i + 1:])]
    out = []
    for o in keep:
        item = {"definitionUri": o["definitionUri"]}
        if o.get("location"):
            item["location"] = {k: v for k, v in o["location"].items() if v is not None}
        else:
            item["locationSequence"] = o.get("locationSequence")
        item["vector"] = {k: float(o["vector"].get(k) or 0.0) for k in ("x", "y", "z")}
        out.append(item)
    return out


def offset_slot(o: dict) -> str | None:
    """Deck slot of an offset for labware straight on the deck; None on a module or adapter."""
    seq = o.get("locationSequence")
    if seq:
        return seq[0].get("addressableAreaName") if len(seq) == 1 and seq[0].get("kind") == "onAddressableArea" \
            else None
    loc = o.get("location") or {}
    return loc.get("slotName") if not loc.get("moduleModel") and not loc.get("definitionUri") else None


def missing_offsets(analysis: dict, offsets: list[dict]) -> tuple[list[str], list[str]]:
    """Labware the protocol puts straight on a deck slot with no copied offset for that labware in
    that slot, and labware anywhere else (on a module or adapter, a staging slot, off the deck: not
    checked here)."""
    have = {(o["definitionUri"], offset_slot(o)) for o in offsets}
    missing, unchecked = [], []
    for lw in analysis.get("labware") or []:
        if "trash" in str(lw.get("loadName") or ""):
            continue
        loc = lw.get("location")
        label = f"{lw.get('loadName')} in {_where(loc)}"
        if isinstance(loc, dict) and loc.get("slotName"):
            if (lw.get("definitionUri"), loc["slotName"]) not in have:
                missing.append(label)
        else:
            unchecked.append(label)
    return missing, unchecked


def parameters_to_copy(run: dict) -> tuple[dict, dict]:
    """Run-time parameter values (and csv file ids) of a run, for POST /runs."""
    values, files = {}, {}
    for p in run.get("runTimeParameters") or []:
        name = p.get("variableName")
        if not name:
            continue
        if p.get("type") == "csv_file":
            if (p.get("file") or {}).get("id"):
                files[name] = p["file"]["id"]
        elif "value" in p:
            values[name] = p["value"]
    return values, files


def send_action(c: Client, run_id: str, action: str) -> tuple[str, str]:
    """POST one run action, once: ('ok', action id), ('refused', why) or ('unknown', why) when no
    answer came back, so the robot may or may not have acted."""
    try:
        act = c.post(f"/runs/{run_id}/actions", {"actionType": action}).get("data") or {}
    except RobotError as e:
        return "refused", str(e)
    except (OSError, ValueError) as e:   # ValueError: an answer that is not JSON
        return "unknown", f"no usable answer from the robot ({_reason(e)}); it may or may not have acted"
    return "ok", str(act.get("id") or "")


def banner(mode: str, base: str, protocol_id: str) -> str:
    word = f"{mode} RUN"
    return "\n".join(["#" * 76, "###   " + "   ###   ".join([word] * 3) + "   ###",
                      f"###   flexbench robot start: protocol {protocol_id}", f"###   robot {base}", "#" * 76])


# ------------------------------------------------------------------ commands
def _client(a, write: bool = False) -> Client:
    return Client(a.host, a.port, a.timeout, read_only=not write)


def cmd_status(a) -> int:
    c = _client(a)
    h = c.get("/health")
    model = h.get("robot_model")
    kind = {"OT-3 Standard": "Flex", "OT-2 Standard": "OT-2"}.get(model, model or "?")
    print(f"robot         {h.get('name')} ({kind}, serial {h.get('robot_serial') or '-'}) at {c.base}")
    print(f"software      robot server {h.get('api_version')}, system {h.get('system_version')}, firmware "
          f"{h.get('fw_version')}, protocol API {_api(h.get('minimum_protocol_api_version'))} to "
          f"{_api(h.get('maximum_protocol_api_version'))}")
    if model != FLEX:
        print("WARNING       not a Flex: the flexbench protocols are written for the Opentrons Flex")
    inst = c.get("/instruments").get("data") or []
    by_mount = {i.get("mount"): i for i in inst if i.get("ok", True) and i.get("mount")}
    # an instrument that is attached but not ready (ok false) has no mount, only its subsystem
    bad = [i for i in inst if i.get("ok") is False]
    bad_at = {SUBSYSTEM_MOUNT.get(str(i.get("subsystem"))): i for i in bad}
    not_ready = "attached but NOT READY: the robot wants a firmware update (the App or the touchscreen offers it)"
    for mount in ("left", "right", "extension"):
        i = by_mount.get(mount)
        label = "gripper" if mount == "extension" else f"{mount} mount"
        if not i and mount in bad_at:
            print(f"{label:13s} {bad_at[mount].get('instrumentType') or 'instrument'} {not_ready}")
        elif not i:
            print(f"{label:13s} {'not attached' if mount == 'extension' else 'empty'}")
        elif i.get("instrumentType") == "gripper":
            print(f"{label:13s} gripper {i.get('instrumentModel')} (serial {i.get('serialNumber')})")
        else:
            print(f"{label:13s} pipette {i.get('instrumentName')}, model {i.get('instrumentModel')} "
                  f"(serial {i.get('serialNumber')})")
    for i in bad:
        if str(i.get("subsystem")) not in SUBSYSTEM_MOUNT:
            print(f"PROBLEM       {i.get('instrumentType') or 'instrument'} on {i.get('subsystem')}: {not_ready}")
    rid = current_run_id(c)
    if not rid:
        print("current run   none")
        return 0
    run = c.get(f"/runs/{rid}").get("data") or {}
    print(f"current run   {rid}: {run.get('status')}, protocol \"{protocol_name(c, run.get('protocolId'))}\"")
    print(f"              created {_local(run.get('createdAt'))}, started {_local(run.get('startedAt'))}, "
          f"{len(run.get('labwareOffsets') or [])} labware offsets")
    print(f"current step  {last_step(c, rid) or '-'}")
    return 0


def cmd_runs(a) -> int:
    c = _client(a)
    runs = c.get("/runs", pageLength=a.last).get("data") or []
    if not runs:
        print("no runs on the robot")
        return 0
    oldest = dt.datetime.min.replace(tzinfo=dt.timezone.utc)
    runs.sort(key=lambda r: _when(r.get("createdAt")) or oldest, reverse=True)
    cache: dict = {}
    print(f"{'run id':36s}  {'status':20s}  {'created':16s}  offsets  protocol")
    for r in runs:
        print(f"{str(r.get('id')):36s}  {str(r.get('status')):20s}  {_local(r.get('createdAt')):16s}  "
              f"{len(r.get('labwareOffsets') or []):7d}  {protocol_name(c, r.get('protocolId'), cache)}"
              + ("  <- current" if r.get("current") else ""))
    return 0


def finished(cmds: list) -> list:
    """The leading commands that have finished. A queued or running command, and every command after
    it, waits for a later look, so each command is shown once, with its outcome."""
    n = 0
    while n < len(cmds) and cmds[n].get("status") in FINISHED:
        n += 1
    return cmds[:n]


def _blip(e: BaseException, contact: bool) -> bool:
    """True for an error to ride out while watching (GETs are safe to repeat): a busy robot (HTTP 5xx),
    or no answer once the robot has answered before. No answer at the first look ends the command."""
    if isinstance(e, RobotError):
        return e.status >= 500
    return contact


def _wait_for_run(c: Client, every: float, deadline: float | None) -> str | None:
    told = lost = contact = False
    while True:
        rid = None
        try:
            rid = current_run_id(c)
        except (RobotError, OSError) as e:
            if not _blip(e, contact):
                raise
            if not lost:
                print(f"{_clock()}  lost contact with the robot ({_reason(e)}); still trying")
            lost = True
        else:
            contact = True
            if lost:
                print(f"{_clock()}  in contact again")
                lost = False
        if rid:
            return rid
        if not told and not lost:
            print(f"{_clock()}  no current run on the robot; waiting for one (set it up or start it in the App)")
            told = True
        if deadline and time.monotonic() > deadline:
            return None
        time.sleep(every)


def _save_log(c: Client, run_id: str, a) -> pathlib.Path | None:
    """pull_run, tried up to 3 times (a busy robot or a network blip); None, with the command to
    save the log later, when every try failed."""
    for attempt in range(3):
        try:
            return pull_run(c, run_id, pathlib.Path(a.out))[0]
        except (RobotError, OSError) as e:
            if not _blip(e, True) or attempt == 2:
                print(f"{_clock()}  could not save the run log ({_reason(e)}). The robot keeps it; save it with:")
                print(f"  python -m flexbench robot pull {_host_args(a)} --run {run_id}")
                return None
            time.sleep(a.every)
    return None


def cmd_watch(a) -> int:
    c = _client(a)
    deadline = time.monotonic() + a.stop_after * 60 if a.stop_after else None
    run_id, follow = a.run, not a.run
    seen, status, lost, named, contact, stepped = 0, None, False, False, follow, False
    try:
        if follow:
            run_id = _wait_for_run(c, a.every, deadline)
            if not run_id:
                print("no current run before --stop-after ran out; nothing saved")
                return 1
        print(f"watching run {run_id} on {c.base} (read-only; Ctrl-C stops the watching, not the run)")
        while True:
            try:      # every GET of one look first, so a lost answer leaves nothing half printed
                run = c.get(f"/runs/{run_id}").get("data") or {}
                contact = True
                new, total = fetch_commands(c, run_id, seen)
                st = run.get("status")
                # the newest commands, running ones too: a protocol pause is a running waitForResume
                recent = fetch_commands(c, run_id, max(0, total - 10))[0] if st != status else []
                name = None if named else protocol_name(c, run.get("protocolId"))
                gone = st not in TERMINAL and run.get("current") is False
                # a run that was never played and is no longer current was replaced by a new run (the
                # robot then marks it stopped): when following the robot, follow the new one instead
                unplayed = (follow and st in TERMINAL and run.get("current") is False
                            and not run.get("startedAt") and not stepped)
                nxt = current_run_id(c) if (gone or unplayed) and follow else None
            except (RobotError, OSError) as e:
                if isinstance(e, RobotError) and e.status == 404:
                    print(f"run {run_id} is not on the robot ({e.detail or e.error_id})")
                    return 1
                if not _blip(e, contact):
                    raise
                if not lost:
                    print(f"{_clock()}  lost contact with the robot ({_reason(e)}); still trying")
                lost = True
                if deadline and time.monotonic() > deadline:
                    print(f"{_clock()}  stopped watching (--stop-after); nothing saved")
                    return 1
                time.sleep(a.every)
                continue
            if lost:
                print(f"{_clock()}  in contact again")
                lost = False
            if name is not None:
                print(f"protocol: {name}")
                named = True
            ended = st in TERMINAL
            done = new if ended else finished(new)
            seen += len(done)
            for cmd in done:
                msg = step_message(cmd)
                if msg:
                    stepped = True
                    print(f"{_clock(cmd.get('startedAt') or cmd.get('createdAt'))}  {msg}")
                elif cmd.get("status") == "failed":
                    print(f"{_clock(cmd.get('completedAt') or cmd.get('createdAt'))}  ! {cmd.get('commandType')} "
                          f"failed: {_err(cmd.get('error'))}")
            if unplayed and not stepped and nxt and nxt != run_id:
                print(f"{_clock()}  run {run_id} was replaced before it was started (nothing to save); "
                      f"now following run {nxt}")
                run_id, seen, status, named, stepped = nxt, 0, None, False, False
                continue
            if st != status:
                print(f"{_clock()}  {status_line(run, recent)}")
                status = st
            if gone:
                if nxt and nxt != run_id:
                    print(f"{_clock()}  run {run_id} was replaced on the robot; now following run {nxt}")
                    run_id, seen, status, named, stepped = nxt, 0, None, False, False
                    continue
                print(f"{_clock()}  run {run_id} is no longer the robot's current run ({st}); it cannot move again")
                ended = True
            if ended:
                path = _save_log(c, run_id, a)
                if path is None:
                    return 1
                print(f"run log saved: {path}")
                print_timing(path)
                return 0 if st == "succeeded" else 1
            if deadline and time.monotonic() > deadline:
                print(f"{_clock()}  stopped watching (--stop-after); the run goes on, nothing saved")
                return 0
            time.sleep(a.every)
    except KeyboardInterrupt:
        print("\nstopped watching; the run on the robot is not affected")
        return 130


def cmd_pull(a) -> int:
    c = _client(a)
    path, doc = pull_run(c, a.run, pathlib.Path(a.out))
    run, cmds = doc["data"], doc["commands"]
    print(f"saved {path}")
    print(f"  run {a.run}: {run.get('status')}, protocol \"{(doc['protocol'] or {}).get('name') or '-'}\", "
          f"{len(cmds['data'])} of {cmds['meta']['totalLength']} commands")
    if run.get("status") not in TERMINAL:
        print("  the run has not ended yet: pull again after it ends for the whole log")
    print_timing(path)
    return 0


def cmd_upload(a) -> int:
    if not a.mode:
        return _refuse("upload needs --mode practice or --mode real. Nothing was sent.")
    mode = a.mode.upper()
    path = pathlib.Path(a.file)
    if not path.is_file() or path.suffix not in (".py", ".json"):
        return _refuse(f"{mode}: {path} is not a protocol file (.py or .json). Nothing was sent.")
    c = _client(a, write=True)
    print(f"{mode} upload: {path.name} -> {c.base} (adds the protocol and waits for the robot's analysis; "
          "no motion)")
    try:
        p = c.post_file("/protocols", "files", path, timeout=max(a.timeout, 60.0)).get("data") or {}
    except RobotError as e:
        hint = (" The robot is still analysing the same file from an earlier upload: wait a minute, then "
                "upload again." if e.error_id == "LastAnalysisPending" else "")
        print(f"{mode} upload FAILED: {e}.{hint}")
        return 1
    pid = p.get("id")
    known = "already on the robot: same file content" if c.last_status == 200 else "new on the robot"
    print(f"protocol id   {pid} ({known})")
    print(f"protocol      {protocol_label(p)}")
    ana = wait_analysis(c, pid, p, a.wait, a.every)
    if ana is None:
        print(f"analysis      still pending after {a.wait:g} s; upload the same file again later to see it")
        return 1
    ok = print_analysis(ana)
    if ok:
        print(f"{mode}: protocol {pid} is on the robot. Next: Labware Position Check in the App on a run of this "
              "protocol, then (this moves the robot):")
        print(f"  python -m flexbench robot start {_host_args(a)} --protocol-id {pid} --mode {a.mode} "
              "--offsets-from-run RUN_ID --go")
    else:
        print(f"{mode}: the robot's analysis found problems; fix the protocol before any run")
    return 0 if ok else 1


def cmd_start(a) -> int:
    if not a.mode:
        return _refuse("start needs --mode practice or --mode real. Nothing was started.")
    mode = a.mode.upper()
    if not a.go:
        return _refuse(f"{mode}: start moves the robot; add --go to start it. Nothing was started.")
    if not a.offsets_from_run:
        return _refuse(f"{mode}: start needs --offsets-from-run RUN_ID, an earlier run of this protocol on which "
                       "Labware Position Check was done in the App (python -m flexbench robot runs lists runs with "
                       "their offset counts). There is no way to skip Labware Position Check. Nothing was started.")
    c = _client(a, write=True)
    print(banner(mode, c.base, a.protocol_id))
    # read-only checks first: nothing is created until every one passes
    src_id = a.offsets_from_run
    try:
        src = c.get(f"/runs/{src_id}").get("data") or {}
    except RobotError as e:
        if e.status == 404:
            return _refuse(f"{mode}: no run {src_id} on the robot. Nothing was started.")
        raise
    if src.get("protocolId") != a.protocol_id:
        return _refuse(f"{mode}: run {src_id} ran protocol {src.get('protocolId')} "
                       f"(\"{protocol_name(c, src.get('protocolId'))}\"), not {a.protocol_id}. Copy offsets only "
                       "from a run of the same protocol. Nothing was started.")
    offsets = offsets_to_copy(src)
    if not offsets:
        return _refuse(f"{mode}: run {src_id} has no labware offsets, so Labware Position Check was not applied "
                       "on it. Do it in the App first. Nothing was started.")
    try:
        proto, ana = latest_analysis(c, a.protocol_id)
    except RobotError as e:
        if e.status == 404:
            return _refuse(f"{mode}: no protocol {a.protocol_id} on the robot. Nothing was started.")
        raise
    if not ana or ana.get("status") != "completed" or ana.get("result") != "ok" or ana.get("errors"):
        state = ("missing" if not ana else "still running" if ana.get("status") != "completed"
                 else f"result {ana.get('result')} with {len(ana.get('errors') or [])} errors")
        return _refuse(f"{mode}: the robot's analysis of protocol {a.protocol_id} is {state}; start needs a "
                       "completed analysis with result ok. Nothing was started.")
    missing, unchecked = missing_offsets(ana, offsets)
    if missing:
        return _refuse(f"{mode}: run {src_id} has no offset for {', '.join(missing)}: its Labware Position Check "
                       "did not cover the whole deck. Do it again in the App. Nothing was started.")
    values, files = parameters_to_copy(src)
    print(f"protocol      {protocol_label(proto)} ({a.protocol_id})")
    print(f"offsets from  run {src_id}, created {_local(src.get('createdAt'))} ({src.get('status')})")
    for o in offsets:
        v = o["vector"]
        print(f"  {o['definitionUri']} in {offset_slot(o) or _place(o)}: "
              f"x {v['x']:+.2f}  y {v['y']:+.2f}  z {v['z']:+.2f} mm")
    for u in unchecked:
        print(f"  not checked here (not straight on a deck slot): {u}")
    shown = {p.get("variableName"): p.get("displayName") for p in src.get("runTimeParameters") or []}
    parts = [f"{k}={v!r}" + (f" ({shown[k]})" if shown.get(k) else "") for k, v in values.items()]
    parts += [f"{k}=file {fid}" for k, fid in files.items()]
    print("parameters    " + (f"from run {src_id}: " + ", ".join(parts) if parts else "protocol defaults"))
    create = {"protocolId": a.protocol_id, "labwareOffsets": offsets}
    if values:
        create["runTimeParameterValues"] = values
    if files:
        create["runTimeParameterFiles"] = files
    try:                               # one attempt only: a failed start is never retried
        run = c.post("/runs", create).get("data") or {}
    except RobotError as e:
        # not "nothing is moving": a 409 means another run is active, and that one may be moving
        print(f"{mode} START FAILED: the robot refused the new run: {e}. No new run was created and this tool "
              "played nothing. Not retrying.")
        return 1
    except (OSError, ValueError) as e:   # ValueError: an answer that is not JSON
        print(f"{mode} START FAILED: no usable answer to the new-run request ({_reason(e)}). A run may or may not "
              "have been created; nothing was played. Not retrying. Check: "
              f"python -m flexbench robot status {_host_args(a)}")
        return 1
    rid = run.get("id")
    got = len(run.get("labwareOffsets") or [])
    print(f"created run   {rid} with {got} labware offsets")
    if got < len(offsets):
        print(f"{mode} NOT STARTED: the robot kept {got} of {len(offsets)} offsets. Run {rid} stays idle; "
              "not playing it.")
        return 1
    state, msg = send_action(c, rid, "play")
    if state == "unknown":
        print(f"{mode} START UNCERTAIN at play: {msg}. Run {rid} was created and may or may not be moving now. "
              f"Not retrying. Check: python -m flexbench robot status {_host_args(a)}")
        return 1
    if state != "ok":
        print(f"{mode} START FAILED at play: {msg}. Run {rid} was created; the robot refused to play it. "
              f"Not retrying. Check: python -m flexbench robot status {_host_args(a)}")
        return 1
    print(f"{mode} RUN {rid} PLAYING. Follow it (read-only):")
    print(f"  python -m flexbench robot watch {_host_args(a)} --run {rid}")
    return 0


def cmd_pause(a) -> int:
    c = _client(a, write=True)
    state, msg = send_action(c, a.run, "pause")
    if state != "ok":
        print(f"pause FAILED: {msg}")
        return 1
    print(f"pause sent to run {a.run}: the robot stops after its current move. Resume it from the App or the "
          "touchscreen.")
    return 0


def cmd_stop(a) -> int:
    if not a.go:
        return _refuse(f"stop cancels run {a.run} for good; a stopped run cannot be resumed. Add --go to stop it. "
                       "Nothing was sent.")
    c = _client(a, write=True)
    print(f"STOPPING run {a.run} on {c.base}")
    state, msg = send_action(c, a.run, "stop")
    if state != "ok":
        print(f"stop FAILED: {msg}")
        return 1
    print("stop sent: the run ends for good. A robot that was moving halts, then homes its gantry: keep hands off "
          "the deck until it is still. Check the pipette for tips before the next run.")
    return 0


def _dispatch(a) -> int:
    try:
        return a.robot_fn(a)
    except RobotError as e:
        print(f"the robot answered with an error: {e}")
    except json.JSONDecodeError as e:
        print(f"the answer from {base_url(a.host, a.port)} was not JSON ({e}); is that the robot?")
    except OSError as e:               # URLError, refused connections and timeouts
        print(f"no answer from {base_url(a.host, a.port)}: {_reason(e)}. Is this computer on the robot's "
              "network, and is the robot on?")
    except KeyboardInterrupt:          # Ctrl-C: a request already sent may have reached the robot
        print(f"\ninterrupted; this tool sends nothing more. See what the robot is doing with: "
              f"python -m flexbench robot status {_host_args(a)}")
        return 130
    return 1


# ------------------------------------------------------------------ command line
def _add_commands(p: argparse.ArgumentParser) -> None:
    net = argparse.ArgumentParser(add_help=False)
    net.add_argument("--host", required=True,
                     help="robot IP address, or IP:PORT (the App shows it in the robot's Networking settings)")
    net.add_argument("--port", type=int, default=PORT, help=f"robot-server port (default {PORT})")
    net.add_argument("--timeout", type=float, default=10.0, help="seconds to wait for each HTTP answer (default 10)")
    sub = p.add_subparsers(dest="robot_cmd", required=True, metavar="COMMAND")

    def cmd(name, fn, text):
        s = sub.add_parser(name, parents=[net], help=text, description=text)
        s.set_defaults(fn=_dispatch, robot_fn=fn)
        return s

    cmd("status", cmd_status, "read-only: robot, software, instruments, current run and step")
    s = cmd("runs", cmd_runs, "read-only: recent runs with id, status, created time, offsets and protocol")
    s.add_argument("--last", type=int, default=10, help="how many of the newest runs (default 10)")
    s = cmd("watch", cmd_watch, "read-only: follow a run; when it ends, save its full log")
    s.add_argument("--run", help="run id (default: the robot's current run, waiting for one if needed)")
    s.add_argument("--every", type=float, default=2.0, help="seconds between checks (default 2)")
    s.add_argument("--out", default=str(RUNS_DIR), help="folder for <run_id>.json (default out/runs)")
    s.add_argument("--stop-after", type=float, help="stop watching after this many minutes (the run goes on)")
    s = cmd("pull", cmd_pull, "read-only: save a run's summary and full command list as JSON")
    s.add_argument("--run", required=True)
    s.add_argument("--out", default=str(RUNS_DIR), help="folder for <run_id>.json (default out/runs)")
    s = cmd("upload", cmd_upload, "add a protocol file to the robot and wait for its analysis (no motion)")
    s.add_argument("file")
    s.add_argument("--mode", type=str.lower, choices=MODES, help="which run the protocol is for (required)")
    s.add_argument("--wait", type=float, default=600.0, help="seconds to wait for the analysis (default 600)")
    s.add_argument("--every", type=float, default=1.0, help="seconds between analysis checks (default 1)")
    s = cmd("start", cmd_start, "MOVES THE ROBOT: new run with the labware offsets of an earlier run of the same "
                                "protocol (Labware Position Check done in the App), then play")
    s.add_argument("--protocol-id", required=True)
    s.add_argument("--mode", type=str.lower, choices=MODES, help="practice or real (required)")
    s.add_argument("--offsets-from-run", metavar="RUN_ID", help="run with Labware Position Check (required)")
    s.add_argument("--go", action="store_true", help="really start (required)")
    s = cmd("pause", cmd_pause, "pause a run: the robot stops after its current move")
    s.add_argument("--run", required=True)
    s = cmd("stop", cmd_stop, "cancel a run for good (needs --go); a moving robot halts, then homes its gantry")
    s.add_argument("--run", required=True)
    s.add_argument("--go", action="store_true", help="really stop (required)")


def add_parser(sub) -> argparse.ArgumentParser:
    """Add the 'robot' command group to flexbench's subcommands."""
    p = sub.add_parser("robot", help="Flex robot HTTP API: status, runs, watch, pull, upload, start, pause, stop",
                       description="\n\n".join(__doc__.split("\n\n")[:3]),
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    _add_commands(p)
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m flexbench robot", description="\n\n".join(__doc__.split("\n\n")[:3]),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    _add_commands(ap)
    a = ap.parse_args(argv)
    return a.fn(a)
