"""Fake Opentrons robot-server for offline tests and the demo, on 127.0.0.1 only: never a robot.

What it is: the routes robot.py upload, start and pull and followup_run use, shaped like the fake in
tests/test_robot.py ({data, links, meta}; JSON:API errors): GET /health (name FAKE_MARK), GET /instruments (the
analysis pipettes, for robot status), GET and POST /runs, GET /runs/<id> and /runs/<id>/commands, POST
/runs/<id>/actions, POST /protocols, GET /protocols/<id> and its analysis. Each request needs the Opentrons-Version
header and is recorded in .requests. Every upload gets the constructor's analysis (opentrons analyze output).
hold_play_s and drop_next_create lose an answer the way a network can; lpc_run, touchscreen and finish stand in for the
operator at the App and at the touchscreen.
What it is not: a motion or timing simulator (a started run shows the setup commands up to its first step comment,
a finished run every analysis command, all stamped with the real clock), and not a robot: followup_run reads
FAKE_MARK on /health as the fake, which only demo folders accept.

Opt-in switches for the agent tools (agent_tools.Toolbox) and their benchmark, keyword-only and all off by default:
with none set, every answer above is unchanged. They are attributes too, so a test can flip them mid-run.
- analysis_for(file bytes, file name) -> analysis or None: each uploaded protocol gets its own analysis (None: the
  constructor's), and its runs serve that analysis's commands, so a fake run lines up with the twin.
- instruments: the data list GET /instruments serves instead of the analysis pipettes.
- advance_per_poll=N: each GET /runs/<id> moves a running run on by N commands. A protocol pause (waitForResume)
  pauses it, the last command ends it succeeded.
- fail_command={"index": i} or {"commandType": t, "nth": k}, with "error" (a DEFINED_ERRORS name or a whole error
  dict) and "recoverable" (default True): that command fails once with a real-shaped error (errorType, errorCode,
  detail, isDefined, errorInfo, wrappedErrors, as the opentrons 10.1.0 engine's defined errors), and the run goes to
  awaiting-recovery (recoverable False: the run fails). In recovery, pause is refused (409 RunActionNotAllowed) and
  play is a no-op, as in the engine; the operator recovers with recover().
- door_open: None (no door, as before) or a bool: GET /robot/door/status answers it. Play with the door open blocks the
  run (blocked-by-open-door); play again while blocked is refused (409 RunActionNotAllowed, "Front door or top window
  is currently open.", the engine's RobotDoorOpenError text). close_door() leaves it paused; resume() plays it.
- busy_503=N: the next N requests answer 503 HardwareNotYetInitialized, as a robot server whose hardware is still
  starting (robot_server/hardware.py at v10.1.0).
- auth_401: "writes" (every POST) or "all" (every route but GET /health) answers 401 NotAuthenticated to a request
  without an Authorization header, as a robot with access control on (the body's id is this fake's own).
- stand_in_operator: the fake's own operator makes a Labware Position Check run for each new protocol (as lpc_run) and
  resumes a protocol pause at the next look. It never recovers a failed command and never closes the door.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import email.parser
import email.policy
import json
import pathlib
import re
import threading
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .followup_io import FAKE_MARK
from .robot import PAUSE_TYPES, TERMINAL, step_message
from .runrecord import read_constants

# The engine's defined errors (opentrons 10.1.0, protocol_engine/commands/pipetting_common.py, pick_up_tip.py and
# movement_common.py): errorType -> (errorCode, detail, whether errorInfo carries a retryLocation).
DEFINED_ERRORS = {
    "overpressure": ("3006", "Pipette Overpressure", True),
    "liquidNotFound": ("2017", "Liquid Not Found", False),
    "tipPhysicallyMissing": ("3003", "No Tip Detected", False),
    "tipPhysicallyAttached": ("3004", "Tip Drop Failed", True),
    "stallOrCollision": ("2003", "Stall or Collision Detected", False),
}
RECOVERY = ("awaiting-recovery", "awaiting-recovery-paused", "awaiting-recovery-blocked-by-open-door")
DOOR_OPEN = "Front door or top window is currently open."


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="microseconds")


def _err(eid: str, detail: str) -> dict:
    return {"errors": [{"id": eid, "title": eid, "detail": detail, "errorCode": "4000"}]}


def _data(body: bytes) -> dict:
    return json.loads(body or b"{}").get("data") or {}


STAND_IN = "fake-flex: built from the protocol's OPS by fakeflex.plan_analysis, not by the Opentrons engine"


def plan_analysis(source, rtp: dict | None = None) -> dict:
    """A stand-in for `opentrons analyze` on a flexbench protocol (file path or bytes), built from its own LABWARE,
    TIPRACKS, PIPETTE, LIQUIDS and OPS the way render_flex's run() turns them into commands, in a fraction of a
    second: for fast tests and the fake robot only. It is not the engine (heights are bottom-relative, labware
    definitions are empty, no motion is planned); tests check it against the engine's strokes for the dye protocol.
    Run-time parameters: mount, dry_run and lift_mm, as the protocols declare them."""
    src = source.decode("utf-8") if isinstance(source, bytes) else pathlib.Path(source).read_text()
    k = read_constants(src)
    if not {"LABWARE", "TIPRACKS", "PIPETTE", "OPS"} <= set(k):
        raise ValueError("not a flexbench protocol: no LABWARE, TIPRACKS, PIPETTE or OPS")
    p = {"mount": "left", "dry_run": False, "lift_mm": 0.0, **(rtp or {})}
    lift, n, t0 = float(p["lift_mm"]), [0], "2026-01-15T00:00:00.000000+00:00"
    cmds: list[dict] = []

    def ident(kind: str) -> str:
        n[0] += 1
        return f"plan-{kind}-{n[0]:04d}"

    def cmd(ctype: str, params: dict, result: dict | None = None) -> None:
        cmds.append({"id": ident("command"), "key": f"{len(cmds):032x}", "commandType": ctype, "status": "succeeded",
                     "params": params, "result": result or {}, "createdAt": t0, "startedAt": t0, "completedAt": t0,
                     "notes": []})

    def where(z: float) -> dict:
        return {"origin": "bottom", "offset": {"x": 0.0, "y": 0.0, "z": round(z + lift, 6)}, "volumeOffset": 0.0}

    def mix(reps_vol, loc: dict, z: float, fl: dict) -> None:       # pip.mix: aspirate and dispense pairs
        for _ in range(int(reps_vol[0])):
            for ctype in ("aspirate", "dispense"):
                cmd(ctype, {"labwareId": ids[loc["lw"]], "wellName": loc["well"], "wellLocation": where(z),
                            "flowRate": fl[ctype], "volume": float(reps_vol[1]), "pipetteId": pid,
                            **({"pushOut": 0.0} if ctype == "dispense" else {})})

    m = re.fullmatch(r"flex_(\d+)channel_(\d+)", k["PIPETTE"])
    kind = {1: "single", 8: "multi"}.get(int(m.group(1)), "ninety_six") if m else ""
    pip_name = f"p{m.group(2)}_{kind}_flex" if m else k["PIPETTE"]
    labware, ids, racks = [], {}, {}
    cmd("home", {})
    pid = ident("pipette")
    if lift:
        cmd("comment", {"message": f"Every height raised by {lift:g} mm (stand-in plates)"})
    for fam, load_name, slot in k["TIPRACKS"]:
        lid = ident("labware")
        racks.setdefault(fam, []).append(lid)
        labware.append({"id": lid, "loadName": load_name, "definitionUri": f"opentrons/{load_name}/1",
                        "location": {"slotName": slot}})
        cmd("loadLabware", {"location": {"slotName": slot}, "loadName": load_name, "namespace": "opentrons",
                            "version": 1}, {"labwareId": lid, "definition": {"wells": {}}})
    cmd("loadPipette", {"pipetteName": pip_name, "mount": p["mount"]}, {"pipetteId": pid})
    for role, (load_name, slot, label) in k["LABWARE"].items():
        ids[role] = ident("labware")
        labware.append({"id": ids[role], "loadName": load_name, "definitionUri": f"opentrons/{load_name}/1",
                        "location": {"slotName": slot}, "displayName": label})
        cmd("loadLabware", {"location": {"slotName": slot}, "loadName": load_name, "namespace": "opentrons",
                            "version": 1, "displayName": label}, {"labwareId": ids[role], "definition": {"wells": {}}})
    liquids = []
    for role, well, name, vol in k.get("LIQUIDS") or []:
        liquids.append({"id": ident("liquid"), "displayName": name, "description": name})
        cmd("loadLiquid", {"liquidId": liquids[-1]["id"], "labwareId": ids[role], "volumeByWell": {well: vol}})
    used = {fam: 0 for fam in racks}
    mode = None
    for op in k["OPS"]:
        if op["op"] == "pause":
            if p["dry_run"]:
                cmd("comment", {"message": "[skip pauses] " + op["text"]})
            else:
                cmd("waitForResume", {"message": op["text"]})
            continue
        cmd("comment", {"message": "%s %s: %s" % (op["id"], op["step"], op.get("note", ""))})
        if k.get("LOW_VOLUME_PIPETTE"):
            want = min(5.0, min(tr["vol"] for tr in op["transfers"]))
            if want != mode:
                cmd("configureForVolume", {"pipetteId": pid, "volume": want})
                mode = want
        fam = op["tips"]
        rack, col = divmod(used[fam], 12)
        used[fam] += 1
        cmd("pickUpTip", {"pipetteId": pid, "labwareId": racks[fam][rack], "wellName": f"A{col + 1}",
                          "wellLocation": {"origin": "top", "offset": {"x": 0.0, "y": 0.0, "z": 0.0}}})
        for tr in op["transfers"]:
            fl = k["FLOW"][tr["flow"] or fam]
            src, dst = tr["src"], tr["dst"]
            if tr["mix_before"]:
                mix(tr["mix_before"], src, tr["asp_z"], fl)
            cmd("aspirate", {"labwareId": ids[src["lw"]], "wellName": src["well"], "wellLocation": where(tr["asp_z"]),
                             "flowRate": fl["aspirate"], "volume": float(tr["vol"]), "pipetteId": pid})
            cmd("dispense", {"labwareId": ids[dst["lw"]], "wellName": dst["well"], "wellLocation": where(tr["disp_z"]),
                             "flowRate": fl["dispense"], "volume": float(tr["vol"]), "pipetteId": pid,
                             "pushOut": float(tr["push_out"])})
            if tr["mix_after"]:
                mix(tr["mix_after"], dst, tr["asp_z"], fl)
        cmd("moveToAddressableAreaForDropTip", {"pipetteId": pid,
                                                "addressableAreaName": f"movableTrash{k.get('TRASH')}",
                                                "offset": {"x": 0.0, "y": 0.0, "z": 0.0},
                                                "alternateDropLocation": True})
        cmd("dropTipInPlace", {"pipetteId": pid})
    params = [{"displayName": "Pipette mount", "variableName": "mount", "type": "str", "value": p["mount"],
               "default": "left"},
              {"displayName": "Skip pauses", "variableName": "dry_run", "type": "bool", "value": bool(p["dry_run"]),
               "default": False},
              {"displayName": "Raise heights (mm)", "variableName": "lift_mm", "type": "float", "value": lift,
               "default": 0.0}]
    req = k.get("requirements") or {}
    api = [int(x) for x in str(req.get("apiLevel", "2.20")).split(".")]
    return {"createdAt": t0, "files": [], "config": {"protocolType": "python", "apiVersion": api},
            "metadata": k.get("metadata") or {}, "result": "ok", "robotType": "OT-3 Standard",
            "runTimeParameters": params, "commands": cmds, "labware": labware,
            "pipettes": [{"id": pid, "pipetteName": pip_name, "mount": p["mount"]}], "modules": [], "liquids": liquids,
            "liquidClasses": [], "errors": [], "flexbench_stand_in": STAND_IN}


def defined_error(error_type: str) -> dict:
    """A failed command's error as the engine reports a defined error (an ErrorOccurrence); the retry location of the
    errors that carry one is a fake (0, 0, 0)."""
    code, detail, located = DEFINED_ERRORS[error_type]
    return {"id": str(uuid.uuid4()), "createdAt": _now(), "isDefined": True, "errorType": error_type,
            "errorCode": code, "detail": detail, "errorInfo": {"retryLocation": [0.0, 0.0, 0.0]} if located else {},
            "wrappedErrors": []}


class FakeFlex:
    """In-memory robot-server; serve() puts it on 127.0.0.1 and sets .host. Runs are kept oldest first."""

    def __init__(self, analysis: dict | None = None, serial: str = "FAKE-0001", max_runs: int = 20, *,
                 analysis_for=None, instruments: list | None = None, advance_per_poll: int = 0,
                 fail_command: dict | None = None, door_open: bool | None = None, busy_503: int = 0,
                 auth_401: str | None = None, stand_in_operator: bool = False):
        self.analysis = analysis or {"labware": [], "runTimeParameters": [], "commands": [], "errors": []}
        self.serial, self.max_runs, self.host = serial, max_runs, ""
        self.lock, self.play_seen, self._release = threading.Lock(), threading.Event(), threading.Event()
        self.requests: list[dict] = []
        self.protocols: dict[str, dict] = {}
        self.runs: dict[str, dict] = {}
        self.commands: dict[str, list] = {}
        self.hold_play_s = 0.0              # the next play is applied, then its answer is held this long
        self.drop_next_create = False       # the next POST /runs makes the run, then closes with no answer
        self._by_content: dict[bytes, str] = {}
        self._n = {"run": 0, "proto": 0}
        # opt-in switches (module docstring); all off by default
        if auth_401 not in (None, "writes", "all"):
            raise ValueError(f"auth_401 is None, 'writes' or 'all', not {auth_401!r}")
        self.analysis_for, self.instruments, self.advance_per_poll = analysis_for, instruments, advance_per_poll
        self.fail_command, self.door_open, self.busy_503 = fail_command, door_open, busy_503
        self.auth_401, self.stand_in_operator = auth_401, stand_in_operator
        self.protocol_analyses: dict[str, dict] = {}    # protocol id -> its own analysis (analysis_for)
        self._cursor: dict[str, int] = {}               # run id -> the next analysis command it runs
        self._protocol_paused: set[str] = set()         # runs a protocol pause holds
        self._failed_once = False

    def posts(self, prefix: str = "") -> list[dict]:
        return [r for r in self.requests if r["method"] == "POST" and r["path"].startswith(prefix)]

    # -------------------------------------------------- state
    def _id(self, kind: str) -> str:
        self._n[kind] += 1
        return f"fake-{kind}-{self._n[kind]:03d}-{uuid.uuid4().hex[:8]}"

    def _analysis_of(self, pid) -> dict:
        """The analysis a protocol's runs serve: its own (analysis_for), else the constructor's."""
        return self.protocol_analyses.get(pid, self.analysis)

    def _create(self, pid, offsets: list, values: dict) -> tuple[int, dict]:
        cur = next((r for r in self.runs.values() if r["current"]), None)
        if cur and cur["status"] not in ("idle", *TERMINAL):
            return 409, _err("RunAlreadyActive", f"Run {cur['id']} is active.")
        if pid not in self.protocols:
            return 404, _err("ProtocolNotFound", f"Protocol {pid} not found.")
        if cur:                             # robot-server: a current run never played is replaced and ends stopped
            cur["current"] = False
            if cur["status"] == "idle":
                cur.update(status="stopped", completedAt=_now())
        rid, t = self._id("run"), _now()
        params = [dict(p, value=values.get(p.get("variableName"), p.get("default")))
                  for p in self._analysis_of(pid).get("runTimeParameters") or []]
        offs = [dict(o, id=f"{rid}-offset-{i}", createdAt=t) for i, o in enumerate(offsets)]
        self.runs[rid] = {"id": rid, "ok": True, "protocolId": pid, "status": "idle", "current": True, "createdAt": t,
                          "startedAt": None, "completedAt": None, "errors": [], "labware": [], "pipettes": [],
                          "labwareOffsets": offs, "runTimeParameters": params}
        self.commands[rid] = []
        while len(self.runs) > self.max_runs:           # the robot keeps the newest runs only
            old = self.runs.pop(next(iter(self.runs)))["id"]
            self.commands.pop(old, None)
            self._cursor.pop(old, None)
            self._protocol_paused.discard(old)
        return 201, {"data": self.runs[rid], "links": {}}

    def _stamp(self, rid: str, cmds: list, start: int = 0) -> list[dict]:
        return [{**{k: v for k, v in c.items() if k != "result"}, "id": f"{rid}-command-{start + i:04d}",
                 "status": "succeeded", "createdAt": _now(), "startedAt": _now(), "completedAt": _now(), "error": None}
                for i, c in enumerate(cmds)]

    def _start(self, run: dict) -> None:
        """Play: running; the first start loads the labware and shows the setup commands up to the first step."""
        run["status"] = "running"
        self._protocol_paused.discard(run["id"])
        if not run["startedAt"]:
            ana = self._analysis_of(run["protocolId"])
            cmds = ana.get("commands") or []
            k = next((i + 1 for i, c in enumerate(cmds) if step_message(c)), len(cmds))
            run.update(startedAt=_now(), labware=[dict(lw) for lw in ana.get("labware") or []])
            self.commands[run["id"]] = self._stamp(run["id"], cmds[:k])
            self._cursor[run["id"]] = k

    # -------------------------------------------------- stepwise runs (advance_per_poll, fail_command)
    def _failure(self, cmds: list, i: int) -> dict | None:
        """The error of analysis command i when fail_command names it and has not fired yet; else None."""
        fc = self.fail_command
        if fc is None or self._failed_once:
            return None
        if "index" in fc:
            hit = i == fc["index"]
        else:
            t = fc.get("commandType")
            hit = cmds[i].get("commandType") == t and \
                sum(c.get("commandType") == t for c in cmds[:i + 1]) == int(fc.get("nth", 1))
        if not hit:
            return None
        self._failed_once = True
        err = fc.get("error", "overpressure")
        return dict(err) if isinstance(err, dict) else defined_error(err)

    def _advance(self, run: dict, n: int | None) -> None:
        """A running run moves on by n analysis commands (None: to its end), each stamped as it runs: a protocol pause
        pauses it, the fail_command command fails it, the last command ends it succeeded."""
        rid, moved = run["id"], 0
        cmds = self._analysis_of(run["protocolId"]).get("commands") or []
        shown = self.commands[rid]
        while run["status"] == "running" and (n is None or moved < n):
            i = self._cursor.get(rid, len(shown))
            if i >= len(cmds):
                run.update(status="succeeded", completedAt=_now())
                break
            self._cursor[rid] = i + 1
            cmd, err = self._stamp(rid, [cmds[i]], start=len(shown))[0], self._failure(cmds, i)
            shown.append(cmd)
            moved += 1
            if err is not None:
                cmd.update(status="failed", error=err)
                if (self.fail_command or {}).get("recoverable", True):
                    run.update(status="awaiting-recovery", hasEverEnteredErrorRecovery=True)
                else:
                    run.update(status="failed", errors=[err], completedAt=_now())
            elif cmds[i].get("commandType") in PAUSE_TYPES:
                run["status"] = "paused"
                self._protocol_paused.add(rid)

    def _poll(self, run: dict) -> None:
        """A look at a run (GET /runs/<id>): the stand-in operator resumes a protocol pause, then a running run moves
        on by advance_per_poll commands. Nothing at all by default."""
        if self.stand_in_operator and run["id"] in self._protocol_paused and run["status"] == "paused":
            self._start(run)
        if self.advance_per_poll and run["status"] == "running":
            self._advance(run, self.advance_per_poll)

    def _lpc_offsets(self, protocol_id: str) -> list[dict]:
        slots = [(lw, lw["location"]["slotName"]) for lw in self._analysis_of(protocol_id).get("labware") or []
                 if (lw.get("location") or {}).get("slotName") and "trash" not in str(lw.get("loadName"))]
        return [{"definitionUri": lw.get("definitionUri"), "location": {"slotName": s},
                 "locationSequence": [{"kind": "onAddressableArea", "addressableAreaName": s}],
                 "vector": {"x": 0.1, "y": -0.2, "z": 0.3}} for lw, s in slots]

    def _refusal(self, method: str, path: str, headers) -> tuple | None:
        """busy_503 and auth_401, before any route; None (every request goes on) by default."""
        if self.busy_503 > 0:
            self.busy_503 -= 1
            return 503, {"errors": [{"id": "HardwareNotYetInitialized", "title": "Hardware Not Yet Initialized",
                                     "detail": "The device's hardware has not finished initializing.",
                                     "errorCode": "4000"}]}, None
        if self.auth_401 and not headers.get("Authorization") and (
                method == "POST" or (self.auth_401 == "all" and (method, path) != ("GET", "/health"))):
            return 401, _err("NotAuthenticated", "A bearer token is required."), None
        return None

    # -------------------------------------------------- routes
    def route(self, method: str, path: str, q: dict, body: bytes, headers) -> tuple:
        """(status, payload, after): after is None, a hold in seconds, or "drop" for no answer at all."""
        if (method, path) == ("GET", "/health"):
            return 200, {"name": FAKE_MARK, "robot_serial": self.serial, "robot_model": "OT-3 Standard",
                         "api_version": "fake", "fw_version": "fake", "system_version": "fake"}, None
        if (method, path) == ("GET", "/instruments") and self.instruments is not None:
            data = [dict(i) for i in self.instruments]
            return 200, {"data": data, "meta": {"cursor": 0, "totalLength": len(data)}}, None
        if (method, path) == ("GET", "/robot/door/status") and self.door_open is not None:
            return 200, {"data": {"status": "open" if self.door_open else "closed",
                                  "doorRequiredClosedForProtocol": True, "moduleSerial": None}}, None
        if (method, path) == ("GET", "/instruments"):         # robot status reads it (the sheet's interrupted step 2)
            pips = self.analysis.get("pipettes") or [{"pipetteName": "fake_pipette", "mount": "left"}]
            data = [{"mount": p.get("mount"), "instrumentType": "pipette", "instrumentName": p.get("pipetteName"),
                     "instrumentModel": "fake", "serialNumber": f"FAKE-P{i + 1:04d}",
                     "subsystem": f"pipette_{p.get('mount')}", "ok": True} for i, p in enumerate(pips)]
            return 200, {"data": data, "meta": {"cursor": 0, "totalLength": len(data)}}, None
        if (method, path) == ("GET", "/runs"):
            runs = list(self.runs.values())
            data, cur = runs[-int(q["pageLength"]):] if q.get("pageLength") else runs, [r for r in runs if r["current"]]
            return 200, {"data": data, "links": {"current": {"href": f"/runs/{cur[0]['id']}"}} if cur else {},
                         "meta": {"cursor": max(0, len(runs) - len(data)), "totalLength": len(runs)}}, None
        if (method, path) == ("POST", "/runs"):
            d = _data(body)
            status, payload = self._create(d.get("protocolId"), d.get("labwareOffsets") or [],
                                           d.get("runTimeParameterValues") or {})
            drop = status == 201 and self.drop_next_create
            self.drop_next_create = self.drop_next_create and not drop
            return status, payload, "drop" if drop else None
        m = re.fullmatch(r"/runs/([^/]+)(/commands|/actions)?", path)
        if m:
            run, tail = self.runs.get(m.group(1)), m.group(2)
            if run is None:
                return 404, _err("RunNotFound", f"Run {m.group(1)} not found."), None
            if (method, tail) == ("POST", "/actions"):
                return self._action(run, _data(body).get("actionType"))
            if (method, tail) == ("GET", "/commands"):
                cmds, n = self.commands[run["id"]], int(q.get("pageLength", 20))
                cur = max(0, min(int(q.get("cursor", len(cmds) - n)), len(cmds) - 1))   # clamped, as robot-server
                meta = {"cursor": cur, "totalLength": len(cmds)}
                return 200, {"data": cmds[cur:cur + n], "links": {}, "meta": meta}, None
            if (method, tail) == ("GET", None):
                self._poll(run)
                return 200, {"data": run, "links": {}}, None
        if (method, path) == ("POST", "/protocols"):
            status, payload = self._upload(body, headers)
            if status == 201 and self.stand_in_operator:      # the stand-in operator's Labware Position Check
                pid = payload["data"]["id"]
                self._create(pid, self._lpc_offsets(pid), {})
            return status, payload, None
        m = re.fullmatch(r"/protocols/([^/]+)(?:/analyses/([^/]+))?", path)
        if m and method == "GET":
            p, aid = self.protocols.get(m.group(1)), m.group(2)
            if p is None or aid not in (None, p["analysisSummaries"][-1]["id"]):
                return 404, _err("ProtocolNotFound" if p is None else "AnalysisNotFound", f"{path} not found."), None
            if aid is None:
                return 200, {"data": p, "links": {"referencingRuns": []}}, None
            ana = self._analysis_of(p["id"])
            result = "not-ok" if ana.get("errors") else "ok"
            return 200, {"data": {**ana, "id": aid, "status": "completed", "result": result}}, None
        return 404, _err("RouteNotFound", f"{method} {path}"), None

    def _action(self, run: dict, act) -> tuple:
        if not run["current"] or run["status"] in TERMINAL:
            return 409, _err("RunStopped", f"Run {run['id']} is not the current run"), None
        if act not in ("play", "pause", "stop"):
            return 422, _err("InvalidRequest", f"actionType {act}"), None
        after = None
        if run["status"] in RECOVERY and act != "stop":        # only after fail_command fired
            if act == "pause":
                return 409, _err("RunActionNotAllowed", "Cannot pause a run in recovery mode."), None
            if run["status"] == "awaiting-recovery-blocked-by-open-door":
                return 409, _err("RunActionNotAllowed", DOOR_OPEN), None
            run["status"] = "awaiting-recovery"                # play: back to recovery, no command runs
            return 201, self._acted(run, act), None
        if act == "play" and self.door_open:                   # only with the door_open switch
            if run["status"] == "blocked-by-open-door":
                return 409, _err("RunActionNotAllowed", DOOR_OPEN), None
            self._start(run)
            run["status"] = "blocked-by-open-door"
            self.play_seen.set()
            return 201, self._acted(run, act), None
        if act == "play":
            self._start(run)
            self.play_seen.set()
            after, self.hold_play_s = self.hold_play_s or None, 0.0
        elif act == "pause":
            run["status"] = "paused"
        else:
            run.update(status="stopped", completedAt=_now())
        return 201, {"data": {"id": f"{run['id']}-action-{uuid.uuid4().hex[:8]}", "actionType": act}}, after

    @staticmethod
    def _acted(run: dict, act: str) -> dict:
        return {"data": {"id": f"{run['id']}-action-{uuid.uuid4().hex[:8]}", "actionType": act}}

    def _upload(self, body: bytes, headers) -> tuple[int, dict]:
        msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
            b"Content-Type: " + headers["Content-Type"].encode() + b"\r\n\r\n" + body)
        parts = [p for p in msg.iter_parts() if p.get_param("name", header="content-disposition") == "files"]
        if len(parts) != 1:
            return 422, _err("InvalidRequest", "one file in the 'files' field")
        name, data = parts[0].get_filename(), parts[0].get_payload(decode=True)
        if data in self._by_content:        # the same bytes: 200 and the same protocol, as robot-server
            return 200, {"data": self.protocols[self._by_content[data]]}
        pid = self._id("proto")
        title = re.search(rb'"protocolName":\s*("(?:[^"\\\r\n]|\\.)*")', data)
        self.protocols[pid] = {"id": pid, "createdAt": _now(), "files": [{"name": name, "role": "main"}],
                               "protocolType": "python", "robotType": "OT-3 Standard",
                               "metadata": {"protocolName": json.loads(title.group(1)) if title else name},
                               "analysisSummaries": [{"id": pid.replace("proto", "analysis"), "status": "completed"}]}
        self._by_content[data] = pid
        if self.analysis_for is not None:   # this protocol's own analysis (None: the constructor's)
            own = self.analysis_for(data, name)
            if own is not None:
                self.protocol_analyses[pid] = own
        return 201, {"data": self.protocols[pid]}

    # -------------------------------------------------- HTTP
    def _handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self._answer("GET")

            def do_POST(self):
                self._answer("POST")

            def _answer(self, method):
                url = urllib.parse.urlsplit(self.path)
                q = {k: v[-1] for k, v in urllib.parse.parse_qs(url.query).items()}
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                with fake.lock:
                    rec = {"method": method, "path": url.path, "query": q}
                    if method == "POST" and url.path.endswith("/actions"):
                        rec["action"] = _data(body).get("actionType")
                    fake.requests.append(rec)
                    refusal = fake._refusal(method, url.path, self.headers)
                    if refusal is not None:     # busy_503 or auth_401 (off by default)
                        status, payload, after = refusal
                    elif self.headers.get("Opentrons-Version"):
                        status, payload, after = fake.route(method, url.path, q, body, self.headers)
                    else:
                        status, payload, after = 422, _err("InvalidRequest", "Opentrons-Version header required"), None
                    raw = json.dumps(payload).encode()
                if after == "drop":         # the run exists; its answer never arrives
                    self.close_connection = True
                    return
                if after:                   # the robot acted; its answer comes too late for the client
                    fake._release.wait(after)
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except OSError:             # the client is gone (a broken pipe or a reset)
                    pass

        return Handler

    @contextlib.contextmanager
    def serve(self, port: int = 0):
        """Serve on 127.0.0.1 at a free port (or at port) from a daemon thread; .host is "127.0.0.1:<port>" inside the
        block."""
        self._release.clear()
        srv = ThreadingHTTPServer(("127.0.0.1", port), self._handler())
        srv.daemon_threads, srv.block_on_close = True, False
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        self.host = f"127.0.0.1:{srv.server_address[1]}"
        try:
            yield self
        finally:
            self._release.set()             # a held answer goes out at once, to nobody
            srv.shutdown()
            srv.server_close()

    # -------------------------------------------------- the operator at the App and the touchscreen
    def lpc_run(self, protocol_id: str, params: dict | None = None) -> str:
        """Labware Position Check in the App: a run of the protocol with an offset for every labware on a deck slot
        (trash excepted) and the parameter defaults updated by params; never played. Returns its id."""
        with self.lock:
            status, payload = self._create(protocol_id, self._lpc_offsets(protocol_id), dict(params or {}))
        if status != 201:
            raise RuntimeError(f"lpc_run: {payload['errors'][0]['detail']}")
        return payload["data"]["id"]

    def touchscreen(self, run_id: str, action: str) -> None:
        """"start" plays the current run; "cancel" stops it (a run never started keeps no startedAt)."""
        with self.lock:
            run = self.runs[run_id]
            if action not in ("start", "cancel") or not run["current"] or run["status"] in TERMINAL:
                raise ValueError(f"touchscreen {action}: run {run_id} is {run['status']}, current {run['current']}")
            if action == "start":
                self._start(run)
                if self.door_open:          # only with the door_open switch: an open door blocks the start
                    run["status"] = "blocked-by-open-door"
            else:
                run.update(status="stopped", completedAt=_now())

    def finish(self, run_id: str, status: str = "succeeded") -> None:
        """The run ends: its commands are every analysis command, stamped with the clock and succeeded. With
        advance_per_poll or fail_command set, the run goes on from where it is, through protocol pauses, and a
        failing command stops it there (awaiting-recovery, or failed)."""
        with self.lock:
            run = self.runs[run_id]
            if not (self.advance_per_poll or self.fail_command is not None):
                self._start(run)
                self.commands[run_id] = self._stamp(run_id, self._analysis_of(run["protocolId"]).get("commands") or [])
                run.update(status=status, completedAt=_now())
                return
            while run["status"] not in (*TERMINAL, *RECOVERY):
                self._start(run)
                self._advance(run, None)
            if run["status"] == "succeeded" and status != "succeeded":
                run["status"] = status

    def resume(self, run_id: str) -> None:
        """The operator resumes a paused run at the touchscreen (a protocol pause, a pause, or a door closed again);
        in recovery, back to recovery. A run the open door blocks stays as it is (ValueError)."""
        with self.lock:
            run = self.runs[run_id]
            st = run["status"]
            if st == "awaiting-recovery-paused":
                run["status"] = "awaiting-recovery"
            elif st == "paused" and run["current"]:
                self._start(run)
            else:
                raise ValueError(f"resume: run {run_id} is {st}" + (" (close the door first)" if "door" in st else ""))

    def recover(self, run_id: str, how: str = "retry") -> None:
        """The operator's error recovery at the touchscreen: "retry" runs the failed command again (a fixit copy that
        succeeds) and goes on, "skip" goes on after it, "cancel" stops the run."""
        with self.lock:
            run = self.runs[run_id]
            if run["status"] != "awaiting-recovery" or how not in ("retry", "skip", "cancel"):
                raise ValueError(f"recover {how}: run {run_id} is {run['status']}")
            if how == "cancel":
                run.update(status="stopped", completedAt=_now())
                return
            shown = self.commands[run_id]
            if how == "retry":
                again = {k: v for k, v in shown[-1].items() if k != "error"}
                shown.append({**again, "id": f"{run_id}-command-{len(shown):04d}", "intent": "fixit",
                              "status": "succeeded", "error": None, "createdAt": _now(), "startedAt": _now(),
                              "completedAt": _now()})
            run["status"] = "running"

    def open_door(self) -> None:
        """The operator opens the door: a running or paused run is blocked (in recovery: recovery blocked)."""
        with self.lock:
            self.door_open = True
            for run in self.runs.values():
                if run["current"] and run["status"] in ("running", "paused"):
                    run["status"] = "blocked-by-open-door"
                elif run["current"] and run["status"] in RECOVERY:
                    run["status"] = "awaiting-recovery-blocked-by-open-door"

    def close_door(self) -> None:
        """The operator closes the door: a blocked run stays paused until someone resumes it."""
        with self.lock:
            self.door_open = False
            for run in self.runs.values():
                if run["status"] == "blocked-by-open-door":
                    run["status"] = "paused"
                elif run["status"] == "awaiting-recovery-blocked-by-open-door":
                    run["status"] = "awaiting-recovery-paused"
