"""FakeFlex's opt-in switches and its stand-in analysis (flexbench.fakeflex). Off by default; each answer is shaped
like the robot server's (opentrons 10.1.0). Only 127.0.0.1: the fake robot is the only robot here."""
from __future__ import annotations

import json
import pathlib
import socket
import urllib.error
import urllib.request

import pytest

from flexbench import engine, robot
from flexbench.design import Config, build
from flexbench.fakeflex import DEFINED_ERRORS, DOOR_OPEN, FakeFlex, defined_error, plan_analysis
from flexbench.protocols import SPECS, file_name
from flexbench.sim import Sim

ROOT = pathlib.Path(__file__).resolve().parent.parent
DYE = ROOT / "protocols" / "dye_96_p1000.py"


def own(data, name):
    return plan_analysis(data)


def client(fake, write=False):
    return robot.Client(fake.host, timeout=5.0, read_only=not write)


def upload(fake, path=DYE) -> str:
    return client(fake, True).post_file("/protocols", "files", path)["data"]["id"]


def started(fake, pid: str) -> str:
    """A run of the protocol with the Labware Position Check run's offsets, played."""
    c = client(fake, True)
    lpc = fake.lpc_run(pid)
    offs = robot.offsets_to_copy(c.get(f"/runs/{lpc}")["data"])
    rid = c.post("/runs", {"protocolId": pid, "labwareOffsets": offs})["data"]["id"]
    c.post(f"/runs/{rid}/actions", {"actionType": "play"})
    return rid


def status(fake, rid: str) -> str:
    return client(fake).get(f"/runs/{rid}")["data"]["status"]


def test_switches_are_off_by_default():
    fake = FakeFlex()
    assert (fake.analysis_for, fake.instruments, fake.advance_per_poll, fake.fail_command, fake.door_open,
            fake.busy_503, fake.auth_401, fake.stand_in_operator) == (None, None, 0, None, None, 0, None, False)
    with fake.serve():
        c = client(fake)
        with pytest.raises(robot.RobotError) as e:
            c.get("/robot/door/status")
        assert (e.value.status, e.value.error_id) == (404, "RouteNotFound")
        assert [i["instrumentName"] for i in c.get("/instruments")["data"]] == ["fake_pipette"]
        pid = upload(fake)
        rid = started(fake, pid)
        before = len(fake.commands[rid])
        for _ in range(3):
            assert status(fake, rid) == "running"          # looking does not move a run on
        assert len(fake.commands[rid]) == before == 0      # the empty analysis: no commands at all
    with pytest.raises(ValueError):
        FakeFlex(auth_401="some")


@pytest.mark.parametrize("spec", SPECS, ids=[file_name(s[0], s[1], s[2], s[4]) for s in SPECS])
def test_plan_analysis_matches_the_twin(spec):
    """The stand-in analysis of every protocol gives the twin's strokes, stroke for stroke (as engine.check does with
    the real engine), with heights raised by lift_mm, and the pause as a comment on a dry run."""
    assay, fmt, pip, days, part, extra = spec
    path = ROOT / "protocols" / file_name(assay, fmt, pip, part)
    plan = build(Config(assay=assay, fmt=fmt, pipette=pip, **extra))
    events = Sim(plan, seed=0, nominal=True, infinite=True).run(days=days).events
    eng, eng_groups = engine.engine_strokes(plan_analysis(path), path)
    tw, tw_groups = engine.twin_strokes(events)
    assert engine.compare(eng, tw) == [] and eng_groups == tw_groups and len(eng) == len(tw)
    raised, _ = engine.engine_strokes(plan_analysis(path, {"lift_mm": 1.5}), path)
    assert engine.compare(raised, engine.twin_strokes(events, lift=1.5)[0]) == []
    dry = plan_analysis(path, {"dry_run": True})
    assert not [c for c in dry["commands"] if c["commandType"] == "waitForResume"]
    pauses = [e for e in events if e["commandType"] == "waitForResume"]
    skipped = [c for c in dry["commands"] if c["params"].get("message", "").startswith("[skip pauses] ")]
    assert len(skipped) == len(pauses)


@pytest.mark.slow
def test_plan_analysis_matches_the_engine():
    real = engine.analyze(DYE)
    fake = plan_analysis(DYE)
    assert [c["commandType"] for c in fake["commands"]] == [c["commandType"] for c in real["commands"]]
    e1, g1 = engine.engine_strokes(real, DYE)
    e2, g2 = engine.engine_strokes(fake, DYE)
    assert engine.compare(e1, e2) == [] and g1 == g2


def test_each_protocol_serves_its_own_analysis():
    fake = FakeFlex(analysis_for=own)
    with fake.serve():
        c = client(fake)
        dye, ip1 = upload(fake), upload(fake, ROOT / "protocols" / "ip1_96_p1000.py")
        n = {}
        for pid in (dye, ip1):
            p = c.get(f"/protocols/{pid}")["data"]
            n[pid] = len(c.get(f"/protocols/{pid}/analyses/{p['analysisSummaries'][-1]['id']}")["data"]["commands"])
        assert n[dye] == len(plan_analysis(DYE)["commands"]) != n[ip1]
        rid = started(fake, dye)
        assert {lw["loadName"] for lw in c.get(f"/runs/{rid}")["data"]["labware"]} == \
            {"opentrons_flex_96_filtertiprack_200ul", "nest_12_reservoir_15ml", "corning_96_wellplate_360ul_flat"}
        fake.finish(rid)
        cmds, total = robot.fetch_commands(c, rid)
        assert total == n[dye] and all(x["status"] == "succeeded" for x in cmds)


def test_runs_move_on_when_looked_at():
    fake = FakeFlex(analysis_for=own, advance_per_poll=40, stand_in_operator=True)
    with fake.serve():
        c = client(fake)
        pid = upload(fake)
        lpc = [r for r in c.get("/runs")["data"] if r["protocolId"] == pid]
        assert len(lpc) == 1 and lpc[0]["labwareOffsets"] and lpc[0]["status"] == "idle"   # the stand-in's LPC
        rid = started(fake, pid)
        seen, counts = [], []
        for _ in range(20):
            seen.append(status(fake, rid))
            counts.append(len(fake.commands[rid]))
            if seen[-1] == "succeeded":
                break
        assert seen[-1] == "succeeded" and "paused" in seen          # the protocol pause, resumed by the stand-in
        assert counts == sorted(counts) and counts[-1] == len(plan_analysis(DYE)["commands"])
        assert counts[1] - counts[0] == 40
    fake = FakeFlex(analysis_for=own, advance_per_poll=1000)
    with fake.serve():
        rid = started(fake, upload(fake))
        assert status(fake, rid) == "paused"                          # no stand-in: the pause holds
        assert status(fake, rid) == "paused"
        last = client(fake).get(f"/runs/{rid}/commands", cursor=0, pageLength=1000)["data"][-1]
        assert robot.status_line({"status": "paused"}, [last]).startswith("PAUSED by the protocol")
        fake.resume(rid)
        assert status(fake, rid) == "succeeded"


def test_defined_error_codes():
    from opentrons_shared_data.errors import ErrorCodes
    names = {"overpressure": "PIPETTE_OVERPRESSURE", "liquidNotFound": "PIPETTE_LIQUID_NOT_FOUND",
             "tipPhysicallyMissing": "TIP_PICKUP_FAILED", "tipPhysicallyAttached": "TIP_DROP_FAILED",
             "stallOrCollision": "STALL_OR_COLLISION_DETECTED"}
    assert {k: v[0] for k, v in DEFINED_ERRORS.items()} == {k: getattr(ErrorCodes, v).value.code
                                                           for k, v in names.items()}


@pytest.mark.slow
def test_defined_errors_are_the_engines():
    from opentrons.protocol_engine.commands import pick_up_tip, pipetting_common
    classes = {"overpressure": pipetting_common.OverpressureError,
               "liquidNotFound": pipetting_common.LiquidNotFoundError,
               "tipPhysicallyMissing": pick_up_tip.TipPhysicallyMissingError,
               "tipPhysicallyAttached": pipetting_common.TipPhysicallyAttachedError,
               "stallOrCollision": pipetting_common.StallOrCollisionError}
    assert set(classes) == set(DEFINED_ERRORS)
    for name, cls in classes.items():
        f = cls.model_fields
        e = defined_error(name)
        assert (e["errorType"], e["errorCode"], e["detail"]) == \
            (f["errorType"].default, f["errorCode"].default, f["detail"].default)
        assert e["isDefined"] is True and e["wrappedErrors"] == [] and set(e) == {
            "id", "createdAt", "isDefined", "errorType", "errorCode", "detail", "errorInfo", "wrappedErrors"}


def test_a_failed_command_awaits_recovery():
    fake = FakeFlex(analysis_for=own, advance_per_poll=1000,
                    fail_command={"commandType": "aspirate", "nth": 3, "error": "overpressure"})
    with fake.serve():
        c, w = client(fake), client(fake, True)
        rid = started(fake, upload(fake))
        run = c.get(f"/runs/{rid}")["data"]
        assert run["status"] == "awaiting-recovery" and run["hasEverEnteredErrorRecovery"] is True
        bad = fake.commands[rid][-1]
        assert bad["commandType"] == "aspirate" and bad["status"] == "failed"
        assert (bad["error"]["errorType"], bad["error"]["errorCode"]) == ("overpressure", "3006")
        assert bad["error"]["errorInfo"] == {"retryLocation": [0.0, 0.0, 0.0]}
        assert sum(x["commandType"] == "aspirate" for x in fake.commands[rid]) == 3
        assert robot.status_line(run, fake.commands[rid][-3:]).startswith("ERROR RECOVERY (awaiting-recovery): "
                                                                           "aspirate failed")
        state, msg = robot.send_action(w, rid, "pause")
        assert state == "refused" and "RunActionNotAllowed" in msg
        assert robot.send_action(w, rid, "play")[0] == "ok" and status(fake, rid) == "awaiting-recovery"
        n = len(fake.commands[rid])
        fake.recover(rid, "retry")
        fix = fake.commands[rid][n]
        assert fix["intent"] == "fixit" and fix["status"] == "succeeded" and fix["commandType"] == "aspirate"
        assert status(fake, rid) == "paused"                    # on to the protocol pause; no stand-in operator
        fake.resume(rid)
        assert status(fake, rid) == "succeeded"
        assert fake.commands[rid][n - 1]["status"] == "failed"           # the failed command stays failed
        assert sum(x["status"] == "failed" for x in fake.commands[rid]) == 1   # it fails once
    fake = FakeFlex(analysis_for=own, advance_per_poll=1000,
                    fail_command={"index": 12, "error": "tipPhysicallyMissing", "recoverable": False})
    with fake.serve():
        rid = started(fake, upload(fake))
        run = client(fake).get(f"/runs/{rid}")["data"]
        assert run["status"] == "failed" and run["errors"][0]["errorCode"] == "3003"
        assert len(fake.commands[rid]) == 13
        assert robot.send_action(client(fake, True), rid, "stop")[0] == "refused"     # it has ended


def test_skip_and_cancel_recovery():
    for how, end in (("skip", "succeeded"), ("cancel", "stopped")):
        fake = FakeFlex(analysis_for=own,
                        fail_command={"commandType": "dispense", "nth": 1, "error": "stallOrCollision"})
        with fake.serve():
            rid = started(fake, upload(fake))
            fake.finish(rid)
            assert status(fake, rid) == "awaiting-recovery"
            fake.recover(rid, how)
            if how == "skip":
                fake.finish(rid)
            assert status(fake, rid) == end
            assert not [x for x in fake.commands[rid] if x.get("intent") == "fixit"]
            with pytest.raises(ValueError):
                fake.recover(rid, "retry")


def test_an_open_door_blocks_play():
    fake = FakeFlex(analysis_for=own, door_open=True)
    with fake.serve():
        c, w = client(fake), client(fake, True)
        door = c.get("/robot/door/status")["data"]
        assert door == {"status": "open", "doorRequiredClosedForProtocol": True, "moduleSerial": None}
        rid = started(fake, upload(fake))
        run = c.get(f"/runs/{rid}")["data"]
        assert run["status"] == "blocked-by-open-door" and run["startedAt"]
        assert robot.status_line(run, []) == "PAUSED: the robot door is open"
        state, msg = robot.send_action(w, rid, "play")
        assert state == "refused" and "409" in msg and DOOR_OPEN in msg
        with pytest.raises(ValueError):
            fake.resume(rid)                                    # not while the door is open
        fake.close_door()
        assert c.get("/robot/door/status")["data"]["status"] == "closed"
        assert status(fake, rid) == "paused"                    # closing the door does not resume
        fake.resume(rid)
        assert status(fake, rid) == "running"
        fake.open_door()
        assert status(fake, rid) == "blocked-by-open-door"


def test_busy_then_ready():
    fake = FakeFlex(busy_503=2)
    with fake.serve():
        c = client(fake)
        for _ in range(2):
            with pytest.raises(robot.RobotError) as e:
                c.get("/health")
            assert (e.value.status, e.value.error_id) == (503, "HardwareNotYetInitialized")
        assert c.get("/health")["robot_serial"] == "FAKE-0001"


def test_access_control():
    fake = FakeFlex(auth_401="writes")
    with fake.serve():
        c, w = client(fake), client(fake, True)
        assert c.get("/runs")["data"] == []
        with pytest.raises(robot.RobotError) as e:
            w.post_file("/protocols", "files", DYE)
        assert e.value.status == 401 and "access control" in str(e.value)
        req = urllib.request.Request(f"http://{fake.host}/runs", method="POST",
                                     data=json.dumps({"data": {"protocolId": "none"}}).encode(),
                                     headers={"Opentrons-Version": "3", "Authorization": "Bearer test-only",
                                              "Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as e2:
            urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=5)
        assert e2.value.code == 404                              # past the login check: no such protocol
    fake = FakeFlex(auth_401="all")
    with fake.serve():
        c = client(fake)
        assert c.get("/health")["name"]
        with pytest.raises(robot.RobotError) as e:
            c.get("/runs")
        assert e.value.status == 401


def test_serve_on_a_given_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    with FakeFlex().serve(port=port) as fake:
        assert fake.host == f"127.0.0.1:{port}"
        assert client(fake).get("/health")["robot_serial"] == "FAKE-0001"
