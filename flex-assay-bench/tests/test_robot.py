"""flexbench.robot against a fake Opentrons robot-server on 127.0.0.1.

The fake serves canned JSON shaped like robot-server 8.8.2 and 10.1.0 (sources in the robot.py
docstring): /health, /instruments, /runs with links.current, /runs/<id> with labwareOffsets and
runTimeParameters, cursor-paged /runs/<id>/commands, protocol upload and analyses, and run actions.
It pages at most 9 commands per request, so every reader has to follow the pagination, and like
robot-server it answers a cursor at or past the end with the last command (the cursor is clamped).
A new run replaces a current run that was never played, which then ends "stopped". It records every
request, so the tests can check what was sent: read-only commands send only GETs, and start sends
nothing at all when it refuses. Scripted runs move one frame on per GET /runs/<id>.
"""
from __future__ import annotations

import datetime as dt
import email.parser
import email.policy
import json
import re
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from flexbench import ingest, robot

T0 = dt.datetime(2026, 12, 10, 21, 0, 0, tzinfo=dt.timezone.utc)
TIPS = "opentrons/opentrons_flex_96_filtertiprack_200ul/1"
RES = "opentrons/nest_12_reservoir_15ml/1"
PLATE = "opentrons/corning_96_wellplate_360ul_flat/2"
DYE_NAME = "flexbench dyed-water serial dilution (96-well plate)"
PAUSE_MSG = "Photograph the plate from above with both cameras, next to the hand-made dye standard plate."
EXPECTED_STEPS = {"diluent": 24.0, "compound_prep": 22.0, "serial_dilution": 36.0}   # seconds, from the spec below
TERMINAL = ("succeeded", "failed", "stopped")


def iso(ms: int) -> str:
    return (T0 + dt.timedelta(milliseconds=ms)).isoformat().replace("+00:00", "Z")


# ------------------------------------------------------------------ canned robot data
def build_commands(spec, prefix: str, t: int = 0) -> list[dict]:
    """(commandType, milliseconds, params) -> command summaries run back to back."""
    out = []
    for i, (ctype, ms, params) in enumerate(spec):
        out.append({"id": f"{prefix}-{i:03d}", "key": f"key-{prefix}-{i:03d}", "commandType": ctype,
                    "createdAt": iso(t), "startedAt": iso(t), "completedAt": iso(t + ms), "status": "succeeded",
                    "params": params, "intent": "protocol", "notes": [], "error": None})
        t += ms
    return out


def stroke(asp_ms, disp_ms, src, dst):
    return [("aspirate", asp_ms, {"labwareId": src, "wellName": "A1", "volume": 100.0, "flowRate": 80.0}),
            ("dispense", disp_ms, {"labwareId": dst, "wellName": "A1", "volume": 100.0, "flowRate": 120.0})]


def group(gid, step, note, strokes):
    """One group as the flexbench protocols run it: comment, pick up, strokes, drop in the trash."""
    return ([("comment", 10, {"message": f"{gid} {step}: {note}"}),
             ("pickUpTip", 7000, {"labwareId": "lw-tips", "wellName": "A1"})] + strokes
            + [("moveToAddressableAreaForDropTip", 4000, {"addressableAreaName": "movableTrashA3"}),
               ("dropTipInPlace", 1000, {})])


SETUP = [("home", 3000, {}),
         ("loadLabware", 200, {"location": {"slotName": "A1"}, "loadName": "opentrons_flex_96_filtertiprack_200ul"}),
         ("loadPipette", 200, {"pipetteName": "p1000_multi_flex", "mount": "left"}),
         ("loadLabware", 200, {"location": {"slotName": "D2"}, "loadName": "nest_12_reservoir_15ml"}),
         ("loadLabware", 200, {"location": {"slotName": "B2"}, "loadName": "corning_96_wellplate_360ul_flat"}),
         ("loadLiquid", 100, {"labwareId": "lw-res", "volumeByWell": {"A1": 10200.0}}),
         ("loadLiquid", 100, {"labwareId": "lw-res", "volumeByWell": {"A3": 1400.0}})]
G001 = group("g001", "diluent", "water into columns 1-11 and the column 12 blank, one tip set",
             stroke(3000, 3000, "lw-res", "lw-plate") * 2)                                   # 24 s
DYE_SPEC = (SETUP + G001
            + group("g002", "compound_prep", "dye stock into column 11's water and mixed",
                    stroke(3000, 3000, "lw-res", "lw-plate") + stroke(2000, 2000, "lw-plate", "lw-plate"))  # 22 s
            + group("g003", "serial_dilution", "column 11 -> 10", stroke(3000, 3000, "lw-plate", "lw-plate"))  # 18 s
            + group("g004", "serial_dilution", "column 10 -> 9", stroke(3000, 3000, "lw-plate", "lw-plate"))   # 18 s
            + [("waitForResume", 60000, {"message": PAUSE_MSG})])                         # a pause: not motion
# (status, commands visible, run errors) per frame: 7 setup commands, g001 ends at 15, g003 at 29, pause is #36
DYE_FRAMES = [("idle", 7, []), ("running", 15, []), ("running", 29, []), ("paused", 36, []),
              ("running", 36, []), ("finishing", 36, []), ("succeeded", 36, [])]
OVERPRESSURE = {"id": "err-1", "createdAt": iso(30000), "isDefined": False, "errorType": "PipetteOverpressureError",
                "errorCode": "3006", "detail": "Overpressure detected while aspirating.", "errorInfo": {},
                "wrappedErrors": []}
# the 2nd aspirate (#11) fails: the middle frame shows it still running, the last one failed
FAIL_FRAMES = [("running", 10, []), ("running", 12, []), ("failed", 12, [OVERPRESSURE])]


def fail_commands() -> list[dict]:
    cmds = build_commands(SETUP + G001, "fail")[:12]
    cmds[11].update(status="failed", error=OVERPRESSURE)
    return cmds


def offset(oid, uri, slot, x, y, z, ms):
    return {"id": oid, "createdAt": iso(ms), "definitionUri": uri, "location": {"slotName": slot},
            "locationSequence": [{"kind": "onAddressableArea", "addressableAreaName": slot}],
            "vector": {"x": x, "y": y, "z": z}}


# Labware Position Check done in the App on run-lpc: the reservoir was checked twice, the newer one counts
LPC_OFFSETS = [offset("off-1", TIPS, "A1", 0.1, -0.2, 0.3, -1_100_000),
               offset("off-2", RES, "D2", 0.0, 0.5, -0.4, -1_090_000),
               offset("off-3", PLATE, "B2", -0.3, 0.2, 0.1, -1_080_000),
               offset("off-4", RES, "D2", 0.1, 0.6, -0.5, -1_000_000)]


def rtp(mount="left"):
    return [{"displayName": "Pipette mount", "variableName": "mount", "description": "Mount holding the 8-channel",
             "type": "str", "choices": [{"displayName": "Left", "value": "left"},
                                        {"displayName": "Right", "value": "right"}],
             "value": mount, "default": "left"},
            {"displayName": "Skip pauses", "variableName": "dry_run", "description": "comment instead of pausing",
             "type": "bool", "value": False, "default": False}]


def run_record(rid, pid, created_ms, status="stopped", current=False, offsets=(), params=()):
    return {"id": rid, "ok": True, "createdAt": iso(created_ms), "status": status, "current": current,
            "actions": [], "errors": [], "hasEverEnteredErrorRecovery": False, "pipettes": [], "modules": [],
            "labware": [], "liquids": [], "liquidClasses": [], "labwareOffsets": list(offsets),
            "runTimeParameters": list(params), "outputFileIds": [], "protocolId": pid,
            "startedAt": None, "completedAt": None}


def protocol_record(pid, name, file, aid):
    return {"id": pid, "createdAt": iso(-5_000_000), "files": [{"name": file, "role": "main"}],
            "protocolType": "python", "robotType": "OT-3 Standard", "protocolKind": "standard",
            "metadata": {"protocolName": name, "author": "flexbench"}, "key": None,
            "analysisSummaries": [{"id": aid, "status": "completed"}]}


DYE_LABWARE = [
    {"id": "lw-tips", "loadName": "opentrons_flex_96_filtertiprack_200ul", "definitionUri": TIPS,
     "location": {"slotName": "A1"}},
    {"id": "lw-res", "loadName": "nest_12_reservoir_15ml", "definitionUri": RES, "location": {"slotName": "D2"},
     "displayName": "reagent reservoir"},
    {"id": "lw-plate", "loadName": "corning_96_wellplate_360ul_flat", "definitionUri": PLATE,
     "location": {"slotName": "B2"}, "displayName": "dilution and read plate"}]


def analysis_record(aid, labware, result="ok", errors=()):
    return {"id": aid, "status": "completed", "result": result, "robotType": "OT-3 Standard",
            "runTimeParameters": rtp(), "commands": build_commands(SETUP, aid), "labware": labware,
            "pipettes": [{"id": "pip-1", "pipetteName": "p1000_multi_flex", "mount": "left"}],
            "modules": [], "liquids": [], "errors": list(errors)}


def error_body(eid, detail):
    return {"errors": [{"id": eid, "title": eid, "detail": detail, "errorCode": "4000"}]}


# ------------------------------------------------------------------ the fake robot-server
class FakeFlex:
    """In-memory robot-server. Every request is recorded in self.requests."""

    max_page = 9

    def __init__(self):
        self.lock = threading.Lock()
        self.requests: list[dict] = []
        self.health = {"name": "flex-test", "robot_model": "OT-3 Standard", "api_version": "8.8.2",
                       "fw_version": "Flex firmware v101", "board_revision": "", "system_version": "v1.20.0",
                       "logs": ["/logs/serial.log", "/logs/api.log", "/logs/server.log"],
                       "maximum_protocol_api_version": [2, 26], "minimum_protocol_api_version": [2, 0],
                       "robot_serial": "FLXA1020260101001",
                       "links": {"apiLog": "/logs/api.log", "serialLog": "/logs/serial.log",
                                 "serverLog": "/logs/server.log", "apiSpec": "/openapi.json",
                                 "systemTime": "/system/time"}}
        self.instruments = [{"mount": "left", "instrumentType": "pipette", "instrumentName": "p1000_multi_flex",
                             "instrumentModel": "p1000_multi_v3.5", "serialNumber": "P1KMV3520260101A01",
                             "subsystem": "pipette_left", "ok": True, "firmwareVersion": "35",
                             "data": {"channels": 8, "min_volume": 5.0, "max_volume": 1000.0}}]
        self.protocols = {
            "proto-dye": protocol_record("proto-dye", DYE_NAME, "dye_96_p1000.py", "ana-dye"),
            "proto-ip1": protocol_record("proto-ip1", "flexbench IP-One 96", "ip1_96_p1000.py", "ana-ip1"),
            "proto-broken": protocol_record("proto-broken", "broken test protocol", "broken.py", "ana-broken")}
        self.analyses = {
            "ana-dye": analysis_record("ana-dye", DYE_LABWARE),
            "ana-ip1": analysis_record("ana-ip1", DYE_LABWARE[:1]),
            "ana-broken": analysis_record("ana-broken", DYE_LABWARE, "not-ok", [OVERPRESSURE])}
        runs = [run_record("run-old", "proto-gone", -90_000_000, "succeeded"),
                run_record("run-ip1", "proto-ip1", -3_000_000, offsets=[offset("off-9", TIPS, "A1", 0, 0, 0, 0)]),
                run_record("run-orphan", "proto-gone", -2_500_000, offsets=LPC_OFFSETS),
                run_record("run-broken", "proto-broken", -2_000_000, offsets=LPC_OFFSETS),
                run_record("run-lpc", "proto-dye", -1_200_000, offsets=LPC_OFFSETS, params=rtp("right")),
                run_record("run-partial", "proto-dye", -1_150_000, offsets=[LPC_OFFSETS[0], LPC_OFFSETS[2]]),
                run_record("run-nolpc", "proto-dye", -1_100_000, params=rtp()),
                run_record("run-dye", "proto-dye", 0, "idle", True, LPC_OFFSETS[:3], rtp("right"))]
        self.runs = {r["id"]: r for r in runs}
        self.commands = {"run-dye": build_commands(DYE_SPEC, "dye")}
        self.frames = {"run-dye": DYE_FRAMES}
        self.frame = {"run-dye": -1}         # -1: the first GET /runs/run-dye shows frame 0
        self.advance = {"run-dye"}           # scripted runs that move one frame on per GET /runs/<id>
        self.pending: dict[str, int] = {}    # analysis id -> GETs still answered "pending"
        self.pending_polls = 2
        self.uploads: list[tuple[str, bytes]] = []
        self.by_content: dict[bytes, str] = {}
        self.created_runs: list[dict] = []
        self.actions: list[tuple[str, str]] = []
        self.fail_create = None              # (status, error id, detail) for POST /runs
        self.fail_actions = None             # (status, error id, detail) for POST /runs/<id>/actions
        self.delay_actions = 0.0
        self.hide_current = 0                # GET /runs answers "no current run" this many times
        self.busy = 0                        # GET /runs/<id> answers 503 this many times
        self.gets: dict[str, int] = {}       # GETs so far per path
        self.fail_on: dict[str, set] = {}    # path -> which GETs of it (1, 2, ...) answer 503
        self.cut_on: dict[str, set] = {}     # path -> which GETs of it get an answer cut off half way
        self.replace_at: dict[str, tuple] = {}   # run id -> (k, new run id or None): at the k-th GET of
        #                                          /runs/<id> a new run replaces it (None: no new run)
        self.n = 0
        self.host = ""

    # -------------------------------------------------- state views
    def pin(self, rid, frame):
        """Hold a scripted run at one frame."""
        self.advance.discard(rid)
        self.frame[rid] = frame

    def make_current(self, rid):
        for r in self.runs.values():
            r["current"] = r["id"] == rid

    def replace(self, old, new):
        """robot-server when a new run is created while `old`, never played, is current: `old` ends
        "stopped" with no startedAt (the run orchestrator's finish without a run status), `new` is current."""
        self.runs[old]["status"] = "stopped"
        self.make_current(new)

    def frame_of(self, rid):
        return self.frames[rid][max(0, self.frame[rid])]

    def visible(self, rid) -> list[dict]:
        cmds = [dict(c) for c in self.commands.get(rid, [])]
        if rid not in self.frames:
            return cmds
        st, n, _ = self.frame_of(rid)
        cmds = cmds[:n]
        # the newest command has not finished yet: a protocol pause, or a command that is about to fail
        if cmds and st not in TERMINAL and (cmds[-1]["status"] == "failed" or
                                            st == "paused" and cmds[-1]["commandType"] == "waitForResume"):
            cmds[-1].update(status="running", completedAt=None, error=None)
        return cmds

    def run_view(self, rid) -> dict:
        run = json.loads(json.dumps(self.runs[rid]))
        if rid in self.frames:
            st, _, errs = self.frame_of(rid)
            cmds = self.visible(rid)
            run.update(status=st, errors=errs)
            if st != "idle":
                run["startedAt"] = cmds[min(7, len(cmds) - 1)]["startedAt"]
            if st in TERMINAL:
                run["completedAt"] = cmds[-1]["completedAt"]
        return run

    def current_id(self):
        return next((r["id"] for r in self.runs.values() if r["current"]), None)

    def analysis_view(self, aid, poll=False) -> dict:
        if self.pending.get(aid, 0) > 0:
            if poll:
                self.pending[aid] -= 1
            return {"id": aid, "status": "pending", "runTimeParameters": []}
        return self.analyses[aid]

    def protocol_view(self, pid) -> dict:
        p = dict(self.protocols[pid])
        p["analysisSummaries"] = [{"id": s["id"], "status": self.analysis_view(s["id"])["status"]}
                                  for s in p["analysisSummaries"]]
        return p

    # -------------------------------------------------- routes
    def route(self, method, path, q, body, headers):
        if method == "GET":
            k = self.gets[path] = self.gets.get(path, 0) + 1
            if k in self.fail_on.get(path, ()):
                return 503, error_body("RobotBusy", "the robot server is busy")
        if method == "GET" and path == "/health":
            return 200, self.health
        if method == "GET" and path == "/instruments":
            return 200, {"data": self.instruments, "meta": {"cursor": 0, "totalLength": len(self.instruments)}}
        if path == "/runs":
            if method == "POST":
                return self.create_run(body)
            runs = [self.run_view(r) for r in sorted(self.runs, key=lambda r: self.runs[r]["createdAt"])]
            data = runs[-int(q["pageLength"]):] if q.get("pageLength") else runs
            cur = self.current_id()
            if self.hide_current > 0:
                self.hide_current -= 1
                cur, data = None, [dict(r, current=False) for r in data]
            links = {"current": {"href": f"/runs/{cur}"}} if cur else {}
            return 200, {"data": data, "links": links, "meta": {"cursor": 0, "totalLength": len(data)}}
        m = re.fullmatch(r"/runs/([^/]+)(/commands|/actions)?", path)
        if m:
            rid, tail = m.groups()
            if rid not in self.runs:
                return 404, error_body("RunNotFound", f"Run {rid} not found.")
            if tail == "/actions" and method == "POST":
                return self.action(rid, body)
            if tail == "/commands" and method == "GET":
                cmds = self.visible(rid)
                n = int(q.get("pageLength", 20))
                cur = int(q["cursor"]) if "cursor" in q else max(0, len(cmds) - n)
                cur = max(0, min(cur, len(cmds) - 1))    # robot-server clamps the cursor to the last command
                page = cmds[cur:cur + min(n, self.max_page)]
                last = cmds[-1] if cmds else None
                links = {"current": {"href": f"/runs/{rid}/commands/{last['id']}",
                                     "meta": {"runId": rid, "commandId": last["id"], "index": len(cmds) - 1,
                                              "key": last["key"], "createdAt": last["createdAt"]}}} if last else {}
                return 200, {"data": page, "meta": {"cursor": cur, "totalLength": len(cmds)}, "links": links}
            if tail is None and method == "GET":
                if self.busy > 0:
                    self.busy -= 1
                    return 503, error_body("RobotBusy", "the robot server is starting up")
                if rid in self.replace_at and self.gets[path] == self.replace_at[rid][0]:
                    self.replace(rid, self.replace_at[rid][1])
                if rid in self.advance:
                    self.frame[rid] = min(self.frame[rid] + 1, len(self.frames[rid]) - 1)
                return 200, {"data": self.run_view(rid), "links": {}}
        if method == "POST" and path == "/protocols":
            return self.upload(body, headers)
        m = re.fullmatch(r"/protocols/([^/]+)(?:/analyses/([^/]+))?", path)
        if m and method == "GET":
            pid, aid = m.groups()
            if pid not in self.protocols:
                return 404, error_body("ProtocolNotFound", f"Protocol {pid} not found.")
            if aid is None:
                return 200, {"data": self.protocol_view(pid), "links": {"referencingRuns": []}}
            if aid not in self.analyses:
                return 404, error_body("AnalysisNotFound", f"Analysis {aid} not found.")
            return 200, {"data": self.analysis_view(aid, poll=True)}
        return 404, error_body("RouteNotFound", f"{method} {path}")

    def upload(self, body, headers):
        msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
            b"Content-Type: " + headers["Content-Type"].encode() + b"\r\n\r\n" + body)
        parts = [p for p in msg.iter_parts() if p.get_param("name", header="content-disposition") == "files"]
        if len(parts) != 1:
            return 422, error_body("InvalidRequest", "one file in the 'files' field")
        name, data = parts[0].get_filename(), parts[0].get_payload(decode=True)
        self.uploads.append((name, data))
        if data in self.by_content:          # same content: the robot answers 200 with the same protocol
            return 200, {"data": self.protocol_view(self.by_content[data])}
        self.n += 1
        pid, aid = f"proto-up-{self.n}", f"ana-up-{self.n}"
        self.by_content[data] = pid
        broken = b"BROKEN" in data
        errs = [{"id": "e-up", "createdAt": iso(0), "isDefined": False, "errorType": "PythonException",
                 "errorCode": "4000", "detail": "NameError: name 'pip' is not defined", "errorInfo": {},
                 "wrappedErrors": []}] if broken else []
        self.protocols[pid] = protocol_record(pid, "uploaded test protocol", name, aid)
        self.analyses[aid] = analysis_record(aid, DYE_LABWARE, "not-ok" if broken else "ok", errs)
        self.pending[aid] = self.pending_polls
        return 201, {"data": self.protocol_view(pid)}

    def create_run(self, body):
        data = json.loads(body or b"{}").get("data") or {}
        self.created_runs.append(data)
        if self.fail_create:
            status, eid, detail = self.fail_create
            return status, error_body(eid, detail)
        cur = self.current_id()
        if cur and self.run_view(cur)["status"] not in ("idle",) + TERMINAL:
            return 409, error_body("RunAlreadyActive", f"Run {cur} is active.")
        if data.get("protocolId") not in self.protocols:
            return 404, error_body("ProtocolNotFound", "no such protocol")
        for o in data.get("labwareOffsets") or []:
            if not o.get("definitionUri") or not o.get("vector") or ("location" in o) == ("locationSequence" in o):
                return 422, error_body("InvalidRequest", f"bad labware offset {o}")
        self.n += 1
        rid = f"run-new-{self.n}"
        offs = [dict(o, id=f"off-new-{i}", createdAt=iso(0)) for i, o in enumerate(data.get("labwareOffsets") or [])]
        values = data.get("runTimeParameterValues") or {}
        params = [dict(p, value=values.get(p["variableName"], p["default"])) for p in rtp()]
        self.runs[rid] = run_record(rid, data["protocolId"], 5_000_000, "idle", True, offs, params)
        if cur and cur not in self.frames and self.runs[cur]["status"] == "idle":
            self.replace(cur, rid)
        self.make_current(rid)
        return 201, {"data": self.run_view(rid), "links": {}}

    def action(self, rid, body):
        t = (json.loads(body or b"{}").get("data") or {}).get("actionType")
        self.actions.append((rid, t))
        if self.fail_actions:
            status, eid, detail = self.fail_actions
            return status, error_body(eid, detail)
        if not self.runs[rid]["current"]:
            return 409, error_body("RunStopped", f"Run {rid} is not the current run")
        new = {"play": "running", "pause": "paused", "stop": "stop-requested"}.get(t)
        if new is None:
            return 422, error_body("InvalidRequest", f"actionType {t}")
        if rid not in self.frames:
            self.runs[rid]["status"] = new
        return 201, {"data": {"id": f"act-{len(self.actions)}", "createdAt": iso(0), "actionType": t}}

    # -------------------------------------------------- HTTP
    def handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.serve("GET")

            def do_POST(self):
                self.serve("POST")

            def do_DELETE(self):
                self.serve("DELETE")

            def do_PATCH(self):
                self.serve("PATCH")

            def serve(self, method):
                url = urllib.parse.urlsplit(self.path)
                q = {k: v[-1] for k, v in urllib.parse.parse_qs(url.query).items()}
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                with fake.lock:
                    fake.requests.append({"method": method, "path": url.path, "query": q, "body": body,
                                          "headers": {k.lower(): v for k, v in self.headers.items()}})
                if not self.headers.get("Opentrons-Version"):
                    return self.send(422, error_body("InvalidRequest", "Opentrons-Version header required"))
                if url.path.endswith("/actions") and fake.delay_actions:
                    time.sleep(fake.delay_actions)
                with fake.lock:
                    status, payload = fake.route(method, url.path, q, body, self.headers)
                    cut = method == "GET" and fake.gets.get(url.path) in fake.cut_on.get(url.path, ())
                self.send(status, payload, cut)

            def send(self, status, payload, cut=False):
                raw = json.dumps(payload).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    # cut: half the promised body, then the connection closes (HTTP/1.0)
                    self.wfile.write(raw[:len(raw) // 2] if cut else raw)
                except (BrokenPipeError, ConnectionResetError):   # the client gave up waiting
                    pass

        return Handler


@pytest.fixture
def flex():
    fake = FakeFlex()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    srv.daemon_threads, srv.block_on_close = True, False
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    fake.host = f"127.0.0.1:{srv.server_address[1]}"
    yield fake
    srv.shutdown()
    srv.server_close()


def methods(fake) -> list[str]:
    return [r["method"] for r in fake.requests]


def posts(fake, path_re=".*") -> list[dict]:
    return [r for r in fake.requests if r["method"] == "POST" and re.fullmatch(path_re, r["path"])]


def assert_api_header(fake):
    assert fake.requests and all(r["headers"].get("opentrons-version") == "3" for r in fake.requests)


# ------------------------------------------------------------------ client basics
@pytest.mark.parametrize("host,url", [
    ("10.0.0.5", "http://10.0.0.5:31950"), ("10.0.0.5:8080", "http://10.0.0.5:8080"),
    ("http://flex.local:31950/", "http://flex.local:31950"), ("fe80::1", "http://[fe80::1]:31950"),
    ("[fe80::1]:31950", "http://[fe80::1]:31950")])
def test_base_url(host, url):
    assert robot.base_url(host) == url


def test_read_only_client_refuses_writes_before_the_network():
    c = robot.Client("127.0.0.1:9")    # nothing listens there: a request that got out would fail differently
    with pytest.raises(robot.ReadOnlyError):
        c.post("/runs/r1/actions", {"actionType": "play"})
    with pytest.raises(robot.ReadOnlyError):
        c.request("DELETE", "/runs/r1")


def test_robot_errors_carry_the_api_error_id(flex):
    c = robot.Client(flex.host)
    with pytest.raises(robot.RobotError) as e:
        c.get("/runs/nope")
    assert (e.value.status, e.value.error_id) == (404, "RunNotFound")


# ------------------------------------------------------------------ read-only commands
def test_status_shows_robot_instruments_and_current_step(flex, capsys):
    flex.pin("run-dye", 2)                 # running, g003 is the newest group
    assert robot.main(["status", "--host", flex.host]) == 0
    out = re.sub(" +", " ", capsys.readouterr().out)
    for want in ("flex-test (Flex, serial FLXA1020260101001)", "robot server 8.8.2", "protocol API 2.0 to 2.26",
                 "left mount pipette p1000_multi_flex, model p1000_multi_v3.5", "right mount empty",
                 "gripper not attached", "run-dye: running", DYE_NAME,
                 "current step g003 serial_dilution: column 11 -> 10"):
        assert want in out
    assert "WARNING" not in out
    assert set(methods(flex)) == {"GET"}
    assert_api_header(flex)


def test_status_without_a_current_run(flex, capsys):
    flex.make_current(None)
    assert robot.main(["status", "--host", flex.host]) == 0
    assert "current run   none" in capsys.readouterr().out


def test_status_names_an_instrument_that_is_not_ready(flex, capsys):
    # robot-server lists an attached instrument whose firmware must be updated with ok false, its
    # subsystem and two server routes, and no mount
    flex.instruments.append({"subsystem": "pipette_right", "status": "/subsystems/updates/pipette_right",
                             "update": "/subsystems/updates/pipette_right", "ok": False, "instrumentType": "pipette"})
    flex.instruments.append({"subsystem": "head", "status": "/subsystems/updates/head",
                             "update": "/subsystems/updates/head", "ok": False, "instrumentType": "pipette"})
    flex.make_current(None)
    assert robot.main(["status", "--host", flex.host]) == 0
    out = re.sub(" +", " ", capsys.readouterr().out)
    assert "right mount pipette attached but NOT READY: the robot wants a firmware update" in out
    assert "PROBLEM pipette on head: attached but NOT READY" in out
    assert "left mount pipette p1000_multi_flex" in out and "/subsystems" not in out


def test_runs_lists_newest_first_with_protocol_names(flex, capsys):
    flex.pin("run-dye", 6)
    assert robot.main(["runs", "--host", flex.host]) == 0
    lines = capsys.readouterr().out.splitlines()
    ids = [ln.split()[0] for ln in lines[1:]]
    assert ids == ["run-dye", "run-nolpc", "run-partial", "run-lpc", "run-broken", "run-orphan", "run-ip1",
                   "run-old"]
    by_id = {ln.split()[0]: ln for ln in lines[1:]}
    assert "succeeded" in by_id["run-dye"] and by_id["run-dye"].endswith("<- current")
    assert DYE_NAME in by_id["run-lpc"] and re.search(r"\s4\s", by_id["run-lpc"])   # 4 offsets on record
    assert "(protocol no longer on the robot)" in by_id["run-old"]
    assert flex.requests[0]["query"] == {"pageLength": "10"}
    assert set(methods(flex)) == {"GET"}


def test_pull_saves_the_full_log_and_ingest_splits_it_by_step(flex, tmp_path, capsys):
    flex.pin("run-dye", 6)
    assert robot.main(["pull", "--host", flex.host, "--run", "run-dye", "--out", str(tmp_path)]) == 0
    path = tmp_path / "run-dye.json"
    doc = json.loads(path.read_text())
    assert doc["data"]["id"] == "run-dye" and doc["data"]["status"] == "succeeded"
    assert len(doc["commands"]["data"]) == doc["commands"]["meta"]["totalLength"] == 36
    assert doc["pulled"]["complete"] and doc["protocol"]["name"] == DYE_NAME
    # the fake pages 9 at a time: the client followed the cursor through all of it
    cursors = [r["query"]["cursor"] for r in flex.requests if r["path"] == "/runs/run-dye/commands"]
    assert cursors == ["0", "9", "18", "27"]
    log = ingest.parse_run_log(path)
    assert log["n_commands"] == 36 and log["failed"] == []
    assert log["per_step"] == EXPECTED_STEPS
    assert log["seconds"] == sum(EXPECTED_STEPS.values())
    out = capsys.readouterr().out
    assert "36 of 36 commands" in out and "24.0 s" in out and "36.0 s" in out
    assert set(methods(flex)) == {"GET"}


def test_watch_follows_steps_pauses_and_the_end_then_saves_the_log(flex, tmp_path, capsys):
    flex.hide_current = 2                  # no current run for the first two looks: watch waits
    rc = robot.main(["watch", "--host", flex.host, "--every", "0", "--out", str(tmp_path), "--stop-after", "1"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "waiting for one" in out and "watching run run-dye" in out and f"protocol: {DYE_NAME}" in out
    steps = ["g001 diluent:", "g002 compound_prep:", "g003 serial_dilution: column 11 -> 10",
             "g004 serial_dilution: column 10 -> 9"]
    assert [out.count(s) for s in steps] == [1, 1, 1, 1]
    order = ["IDLE", steps[0], "RUNNING", steps[1], steps[3], f"PAUSED by the protocol: {PAUSE_MSG}",
             "FINISHING", "FINISHED: the run succeeded", "run log saved"]
    at = [out.index(s) for s in order]
    assert at == sorted(at)
    log = ingest.parse_run_log(tmp_path / "run-dye.json")
    assert log["per_step"] == EXPECTED_STEPS and log["n_commands"] == 36
    assert set(methods(flex)) == {"GET"}
    assert_api_header(flex)


STEPS = ["g001 diluent:", "g002 compound_prep:", "g003 serial_dilution: column 11 -> 10",
         "g004 serial_dilution: column 10 -> 9"]


def test_fetch_commands_past_the_end_returns_nothing(flex):
    # robot-server answers a cursor at or past the end with the last command again
    flex.pin("run-dye", 6)
    c = robot.Client(flex.host)
    assert robot.fetch_commands(c, "run-dye", 36) == ([], 36)
    assert robot.fetch_commands(c, "run-dye", 40) == ([], 36)
    cmds, total = robot.fetch_commands(c, "run-dye", 30)
    assert total == 36 and [x["id"] for x in cmds] == [f"dye-{i:03d}" for i in range(30, 36)]
    assert [r["query"]["cursor"] for r in flex.requests] == ["36", "40", "30"]


def test_watch_shows_each_step_once_when_looks_find_nothing_new(flex, tmp_path, capsys):
    # idle and quiet looks get the last command back (clamped cursor): it is not shown again,
    # and the commands after it are not skipped
    flex.frames["run-dye"] = [("idle", 7, [])] * 3 + [("running", 8, [])] * 2 + DYE_FRAMES[1:]
    argv = ["watch", "--host", flex.host, "--run", "run-dye", "--every", "0", "--out", str(tmp_path)]
    assert robot.main(argv) == 0
    out = capsys.readouterr().out
    assert [out.count(s) for s in STEPS] == [1, 1, 1, 1]
    assert ingest.parse_run_log(tmp_path / "run-dye.json")["per_step"] == EXPECTED_STEPS
    assert set(methods(flex)) == {"GET"}


@pytest.mark.parametrize("new", ["run-dye", None])
def test_watch_follows_the_run_that_replaced_an_unstarted_one(flex, tmp_path, capsys, new):
    # the robot's current run is a set-up run never played (Labware Position Check done on it);
    # start then creates the real run, which replaces it: the set-up run ends "stopped", never started
    flex.runs["run-setup"] = run_record("run-setup", "proto-dye", -600_000, "idle", True, LPC_OFFSETS, rtp("right"))
    flex.commands["run-setup"] = build_commands(SETUP, "setup")
    flex.make_current("run-setup")
    flex.replace_at["run-setup"] = (2, new)
    rc = robot.main(["watch", "--host", flex.host, "--every", "0", "--out", str(tmp_path), "--stop-after", "1"])
    out = capsys.readouterr().out
    assert "watching run run-setup" in out and set(methods(flex)) == {"GET"}
    if new:
        assert rc == 0
        assert "run run-setup was replaced before it was started (nothing to save); now following run run-dye" in out
        assert [out.count(s) for s in STEPS] == [1, 1, 1, 1] and "STOPPED" not in out
        assert "FINISHED: the run succeeded" in out
        assert sorted(p.name for p in tmp_path.iterdir()) == ["run-dye.json"]
        assert ingest.parse_run_log(tmp_path / "run-dye.json")["per_step"] == EXPECTED_STEPS
    else:                                  # cancelled with no new run: it ended, and its log is saved
        assert rc == 1
        assert "STOPPED: the run was cancelled before its end" in out and "replaced" not in out
        assert sorted(p.name for p in tmp_path.iterdir()) == ["run-setup.json"]


def test_watch_rides_out_a_cut_off_answer(flex, tmp_path, capsys):
    # the 3rd commands request (the 2nd look) gets half its body, then the connection closes
    flex.cut_on["/runs/run-dye/commands"] = {3}
    argv = ["watch", "--host", flex.host, "--run", "run-dye", "--every", "0", "--out", str(tmp_path)]
    assert robot.main(argv) == 0
    out = capsys.readouterr().out
    assert out.count("lost contact with the robot (broken answer (IncompleteRead") == 1
    assert "in contact again" in out and [out.count(s) for s in STEPS] == [1, 1, 1, 1]
    assert ingest.parse_run_log(tmp_path / "run-dye.json")["per_step"] == EXPECTED_STEPS


def test_watch_reports_a_failed_run_with_its_error(flex, tmp_path, capsys):
    flex.runs["run-fail"] = run_record("run-fail", "proto-dye", 100_000, "running", True)
    flex.commands["run-fail"], flex.frames["run-fail"] = fail_commands(), FAIL_FRAMES
    flex.frame["run-fail"] = -1
    flex.advance.add("run-fail")
    flex.make_current("run-fail")
    rc = robot.main(["watch", "--host", flex.host, "--run", "run-fail", "--every", "0", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 1
    # the aspirate was still running at the second look: it is shown once it has failed, not skipped
    assert "g001 diluent:" in out and out.count("! aspirate failed: PipetteOverpressureError (3006)") == 1
    assert "FAILED: PipetteOverpressureError (3006): Overpressure detected while aspirating." in out
    log = ingest.parse_run_log(tmp_path / "run-fail.json")
    assert log["per_step"] == {"diluent": 16.0}
    assert log["failed"] == ["aspirate A1 Overpressure detected while aspirating."]
    assert set(methods(flex)) == {"GET"}


def test_watch_rides_out_a_busy_robot(flex, tmp_path, capsys):
    flex.pin("run-dye", 6)
    flex.busy = 2
    argv = ["watch", "--host", flex.host, "--run", "run-dye", "--every", "0", "--out", str(tmp_path)]
    assert robot.main(argv) == 0
    out = capsys.readouterr().out
    assert out.count("lost contact with the robot") == 1 and "in contact again" in out
    assert "FINISHED" in out and (tmp_path / "run-dye.json").exists()


def test_watch_tries_again_to_save_the_log(flex, tmp_path, capsys):
    flex.pin("run-dye", 6)
    flex.fail_on["/runs/run-dye"] = {2}    # 1st GET: the look that sees the end; 2nd: the save, refused once
    argv = ["watch", "--host", flex.host, "--run", "run-dye", "--every", "0", "--out", str(tmp_path)]
    assert robot.main(argv) == 0
    out = capsys.readouterr().out
    assert "run log saved" in out and "could not save" not in out
    assert ingest.parse_run_log(tmp_path / "run-dye.json")["per_step"] == EXPECTED_STEPS


def test_watch_prints_the_pull_command_when_the_log_cannot_be_saved(flex, tmp_path, capsys):
    flex.pin("run-dye", 6)
    flex.fail_on["/runs/run-dye"] = {2, 3, 4}
    argv = ["watch", "--host", flex.host, "--run", "run-dye", "--every", "0", "--out", str(tmp_path)]
    assert robot.main(argv) == 1
    out = capsys.readouterr().out
    assert "could not save the run log" in out
    assert f"python -m flexbench robot pull --host {flex.host} --run run-dye" in out
    assert not (tmp_path / "run-dye.json").exists() and set(methods(flex)) == {"GET"}


@pytest.mark.parametrize("run", [["--run", "run-dye"], []])
def test_watch_stops_at_once_when_the_robot_never_answers(capsys, tmp_path, run):
    argv = ["watch", "--host", "127.0.0.1:9", *run, "--every", "0", "--timeout", "2", "--out", str(tmp_path)]
    assert robot.main(argv) == 1
    out = capsys.readouterr().out
    assert "no answer from http://127.0.0.1:9" in out and "still trying" not in out


def test_read_only_commands_send_only_gets(flex, tmp_path):
    flex.pin("run-dye", 6)
    for argv in (["status"], ["runs"], ["pull", "--run", "run-dye", "--out", str(tmp_path)],
                 ["watch", "--run", "run-dye", "--every", "0", "--out", str(tmp_path)]):
        assert robot.main([*argv, "--host", flex.host]) == 0
    assert len(flex.requests) > 20 and set(methods(flex)) == {"GET"}
    assert_api_header(flex)


def test_cli_wiring_through_flexbench_main(flex, capsys):
    from flexbench.__main__ import main as flexbench_main
    assert flexbench_main(["robot", "runs", "--host", flex.host, "--last", "2"]) == 0
    out = capsys.readouterr().out
    assert "run-dye" in out and "run-nolpc" in out and "run-old" not in out


def test_unreachable_robot_is_a_clear_error(capsys):
    assert robot.main(["status", "--host", "127.0.0.1:9", "--timeout", "2"]) == 1
    assert "no answer from http://127.0.0.1:9" in capsys.readouterr().out


# ------------------------------------------------------------------ upload
def test_upload_waits_for_analysis_and_prints_the_result(flex, tmp_path, capsys):
    proto = tmp_path / "dye_test.py"
    proto.write_text('requirements = {"robotType": "Flex", "apiLevel": "2.20"}\n\ndef run(ctx):\n    pass\n')
    assert robot.main(["upload", str(proto), "--host", flex.host, "--mode", "practice", "--every", "0"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("PRACTICE upload: dye_test.py")
    assert "protocol id   proto-up-1 (new on the robot)" in out
    assert "analysis      ana-up-1: completed, result ok" in out and "errors      none" in out
    assert "--protocol-id proto-up-1 --mode practice" in out
    assert flex.uploads == [("dye_test.py", proto.read_bytes())]
    up = posts(flex)
    assert len(up) == 1 and up[0]["path"] == "/protocols"
    assert up[0]["headers"]["content-type"].startswith("multipart/form-data; boundary=")
    polls = [r for r in flex.requests if r["path"] == "/protocols/proto-up-1/analyses/ana-up-1"]
    assert len(polls) == 3                 # pending, pending, completed


def test_upload_reports_analysis_errors_and_known_files(flex, tmp_path, capsys):
    proto = tmp_path / "broken.py"
    proto.write_text("# BROKEN on purpose\n")
    assert robot.main(["upload", str(proto), "--host", flex.host, "--mode", "REAL", "--every", "0"]) == 1
    out = capsys.readouterr().out
    assert out.startswith("REAL upload")
    assert "result not-ok" in out and "PythonException (4000): NameError: name 'pip' is not defined" in out
    assert robot.main(["upload", str(proto), "--host", flex.host, "--mode", "real", "--every", "0"]) == 1
    assert "proto-up-1 (already on the robot: same file content)" in capsys.readouterr().out


def test_upload_refuses_without_mode(flex, tmp_path, capsys):
    proto = tmp_path / "p.py"
    proto.write_text("def run(ctx):\n    pass\n")
    assert robot.main(["upload", str(proto), "--host", flex.host]) == 2
    assert capsys.readouterr().out.startswith("REFUSED")
    assert flex.requests == []


# ------------------------------------------------------------------ start
START = ["start", "--protocol-id", "proto-dye"]


@pytest.mark.parametrize("args", [
    ["--mode", "real", "--offsets-from-run", "run-lpc"],         # no --go
    ["--go", "--offsets-from-run", "run-lpc"],                   # no --mode
    ["--mode", "practice", "--go"],                              # no offsets: Labware Position Check cannot be skipped
])
def test_start_refuses_without_go_mode_or_offsets(flex, capsys, args):
    assert robot.main([*START, "--host", flex.host, *args]) == 2
    assert capsys.readouterr().out.startswith("REFUSED")
    assert flex.requests == []             # not even a GET


@pytest.mark.parametrize("protocol,source,why", [
    ("proto-dye", "run-nolpc", "has no labware offsets"),
    ("proto-dye", "run-ip1", "ran protocol proto-ip1"),
    ("proto-dye", "run-gone", "no run run-gone on the robot"),
    ("proto-dye", "run-partial", "no offset for nest_12_reservoir_15ml in D2"),
    ("proto-broken", "run-broken", "result not-ok"),
    ("proto-gone", "run-orphan", "no protocol proto-gone on the robot"),
])
def test_start_refuses_offsets_it_cannot_trust(flex, capsys, protocol, source, why):
    flex.pin("run-dye", 6)
    argv = ["start", "--protocol-id", protocol, "--host", flex.host, "--mode", "real", "--go",
            "--offsets-from-run", source]
    assert robot.main(argv) == 2
    out = capsys.readouterr().out
    assert "REAL RUN" in out.splitlines()[1] and why in out and "Nothing was started" in out
    assert set(methods(flex)) == {"GET"}


def test_start_copies_offsets_and_parameters_then_plays_once(flex, capsys):
    flex.pin("run-dye", 6)                 # the earlier run has ended: a new one may be created
    argv = [*START, "--host", flex.host, "--mode", "practice", "--offsets-from-run", "run-lpc", "--go"]
    assert robot.main(argv) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0].startswith("####") and "PRACTICE RUN" in lines[1]    # the banner comes first
    assert len(flex.created_runs) == 1
    body = flex.created_runs[0]
    assert body["protocolId"] == "proto-dye"
    assert body["runTimeParameterValues"] == {"mount": "right", "dry_run": False}
    offs = {o["location"]["slotName"]: o for o in body["labwareOffsets"]}
    assert sorted(offs) == ["A1", "B2", "D2"]
    assert all(set(o) == {"definitionUri", "location", "vector"} for o in offs.values())
    assert offs["D2"] == {"definitionUri": RES, "location": {"slotName": "D2"},
                          "vector": {"x": 0.1, "y": 0.6, "z": -0.5}}
    assert offs["A1"]["vector"] == {"x": 0.1, "y": -0.2, "z": 0.3}
    assert flex.actions == [("run-new-1", "play")]
    assert [r["path"] for r in posts(flex)] == ["/runs", "/runs/run-new-1/actions"]
    assert "parameters    from run run-lpc: mount='right' (Pipette mount), dry_run=False (Skip pauses)" in out
    assert "created run   run-new-1 with 3 labware offsets" in out
    assert "PRACTICE RUN run-new-1 PLAYING" in out
    assert "watch --host" in out and "--run run-new-1" in out


@pytest.mark.parametrize("fault,actions", [
    ("create", 0),             # the robot refuses the new run (another run is active)
    ("login", 0),              # robot software 10.x with access control on: no token, so 401
    ("play", 1),               # the run is created, play is refused
    ("timeout", 1),            # play gets no answer in time: the robot may or may not be moving
])
def test_start_never_retries(flex, capsys, fault, actions):
    flex.pin("run-dye", 6)
    if fault == "create":
        flex.fail_create = (409, "RunAlreadyActive", "Run run-dye is active.")
    elif fault == "login":
        flex.fail_create = (401, "NotAuthenticated", "A bearer token is required.")
    elif fault == "play":
        flex.fail_actions = (409, "RunActionNotAllowed", "Cannot play: the door is open.")
    else:
        flex.delay_actions = 1.5
    argv = [*START, "--host", flex.host, "--mode", "real", "--offsets-from-run", "run-lpc", "--go", "--timeout", "0.4"]
    assert robot.main(argv) == 1
    out = capsys.readouterr().out
    assert "Not retrying" in out
    assert len(posts(flex, "/runs")) == 1 and len(posts(flex, r"/runs/[^/]+/actions")) == actions
    if fault == "timeout":
        assert "START UNCERTAIN at play" in out and "may or may not be moving" in out
    if fault == "play":
        assert "START FAILED at play" in out and "the robot refused to play it" in out
    if fault in ("create", "login"):   # another run may be moving: the message must not say nothing is
        assert "No new run was created and this tool played nothing" in out and "Nothing is moving" not in out
    if fault == "login":
        assert "access control on" in out and "do this step in the App" in out


def test_start_replaces_a_current_run_that_was_never_played(flex, capsys):
    # the usual flow: Labware Position Check done in the App on run-lpc, which is still the current run
    flex.runs["run-lpc"]["status"] = "idle"
    flex.make_current("run-lpc")
    argv = [*START, "--host", flex.host, "--mode", "practice", "--offsets-from-run", "run-lpc", "--go"]
    assert robot.main(argv) == 0
    assert flex.current_id() == "run-new-1" and flex.runs["run-lpc"]["status"] == "stopped"
    assert flex.actions == [("run-new-1", "play")]
    assert "PRACTICE RUN run-new-1 PLAYING" in capsys.readouterr().out


def test_ctrl_c_prints_where_to_look(monkeypatch, capsys):
    def interrupted(a):
        raise KeyboardInterrupt
    monkeypatch.setattr(robot, "cmd_start", interrupted)
    argv = [*START, "--host", "127.0.0.1:9", "--mode", "real", "--offsets-from-run", "run-lpc", "--go"]
    try:
        rc = robot.main(argv)
    except KeyboardInterrupt:
        pytest.fail("Ctrl-C came out of the robot command as a traceback")
    assert rc == 130
    assert "interrupted; this tool sends nothing more" in capsys.readouterr().out


def test_start_refuses_while_the_analysis_runs(flex, capsys):
    flex.pending["ana-dye"] = 5
    argv = [*START, "--host", flex.host, "--mode", "real", "--offsets-from-run", "run-lpc", "--go"]
    assert robot.main(argv) == 2
    assert "analysis of protocol proto-dye is still running" in capsys.readouterr().out
    assert set(methods(flex)) == {"GET"}


def test_offsets_without_a_legacy_location_keep_their_location_sequence():
    run = {"labwareOffsets": [{k: v for k, v in o.items() if k != "location"} for o in LPC_OFFSETS]}
    offs = robot.offsets_to_copy(run)
    assert [robot.offset_slot(o) for o in offs] == ["A1", "B2", "D2"]
    assert all(set(o) == {"definitionUri", "locationSequence", "vector"} for o in offs)
    ana = {"labware": DYE_LABWARE + [{"loadName": "opentrons_96_pcr_adapter", "definitionUri": "x",
                                      "location": {"moduleId": "m1"}}]}
    assert robot.missing_offsets(ana, offs) == ([], ["opentrons_96_pcr_adapter in a module"])
    assert robot.missing_offsets(ana, offs[:2])[0] == ["nest_12_reservoir_15ml in D2"]


# ------------------------------------------------------------------ pause and stop
def test_pause_needs_only_the_run(flex, capsys):
    flex.pin("run-dye", 2)
    assert robot.main(["pause", "--host", flex.host, "--run", "run-dye"]) == 0
    assert flex.actions == [("run-dye", "pause")]
    assert "pause sent to run run-dye" in capsys.readouterr().out


def test_pause_reports_a_refusal(flex, capsys):
    assert robot.main(["pause", "--host", flex.host, "--run", "run-old"]) == 1
    assert "RunStopped" in capsys.readouterr().out


def test_stop_needs_go(flex, capsys):
    assert robot.main(["stop", "--host", flex.host, "--run", "run-dye"]) == 2
    assert capsys.readouterr().out.startswith("REFUSED") and flex.requests == []
    assert robot.main(["stop", "--host", flex.host, "--run", "run-dye", "--go"]) == 0
    assert flex.actions == [("run-dye", "stop")]
    assert "STOPPING run run-dye" in capsys.readouterr().out
