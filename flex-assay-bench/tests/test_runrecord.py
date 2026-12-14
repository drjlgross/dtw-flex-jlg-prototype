"""One run record for the twin and the robot (flexbench.runrecord), joined by step key. The robot is
fakeflex.FakeFlex on 127.0.0.1, running the dye protocol (protocols/dye_96_p1000.py) as its engine commands."""
from __future__ import annotations

import json
import pathlib

import pytest

from flexbench import robot
from flexbench import runrecord as rr
from flexbench.design import Config, build
from flexbench.engine import as_run_log
from flexbench.fakeflex import FakeFlex, plan_analysis

ROOT = pathlib.Path(__file__).resolve().parent.parent
DYE = ROOT / "protocols" / "dye_96_p1000.py"
BEFORE = "2026-01-15T09:00:00+00:00"          # a pass criterion fixed before any run here
CRITERION = "every keyed step pairs with the twin and succeeds"


@pytest.fixture(scope="module")
def plan():
    return build(Config(assay="dye", dye_layout="plate"))


def fake_run(tmp_path, **switches) -> tuple[pathlib.Path, dict, FakeFlex]:
    """A FakeFlex run of the dye protocol, started with the LPC run's offsets and finished; pulled as robot.py pulls
    it. Returns (run log path, identity, fake)."""
    fake = FakeFlex(analysis_for=lambda data, name: plan_analysis(data), **switches)
    with fake.serve():
        c, w = robot.Client(fake.host, timeout=5.0), robot.Client(fake.host, timeout=5.0, read_only=False)
        pid = w.post_file("/protocols", "files", DYE)["data"]["id"]
        lpc = fake.lpc_run(pid)
        rid = w.post("/runs", {"protocolId": pid,
                               "labwareOffsets": robot.offsets_to_copy(c.get(f"/runs/{lpc}")["data"])})["data"]["id"]
        w.post(f"/runs/{rid}/actions", {"actionType": "play"})
        fake.finish(rid)
        if fake.runs[rid]["status"] == "awaiting-recovery":
            fake.recover(rid, "retry")
            fake.finish(rid)
        identity = {"health": c.get("/health"), "instruments": c.get("/instruments")["data"]}
        path, _ = robot.pull_run(c, rid, tmp_path / "runs")
    return path, identity, fake


def twin(plan, tmp_path):
    return rr.from_sim(plan, protocol_file=DYE, raw_dir=tmp_path / "twin",
                       criterion=rr.pass_criterion("the twin rehearsal passes", BEFORE))


def test_twin_and_fake_robot_join(plan, tmp_path):
    tw = twin(plan, tmp_path)
    assert tw["label"] == "SIMULATED" and tw["counts"] and tw["timing"] == "timing model (SIMULATED)"
    path, ident, _ = fake_run(tmp_path)
    rec = rr.from_robot_log(path, identity=ident, protocol_file=DYE, operator="Di Hu", mode="practice",
                            criterion=rr.pass_criterion(CRITERION, BEFORE))
    assert rec["label"] == "FAKE ROBOT" and rec["evidence"] == "fake robot: not a hardware run"
    assert rec["counts"], rec["not_counting_because"]
    assert rec["timing"].startswith("fake clock")
    keys = [s["key"] for s in rec["steps"] if s["key"]]
    assert keys[:3] == ["g001:1:pickUpTip", "g001:2:aspirate", "g001:3:dispense"] and keys[-1] == "pause:1"
    assert len(keys) == len(set(keys)) == 183
    h = rec["header"]
    assert (h["instrument"]["serial"], h["instrument"]["model"], h["operator"]) == ("FAKE-0001", "Flex", "Di Hu")
    assert h["room"] == {"temperature_C": "unknown", "humidity_pct": "unknown"}
    assert {x["lot"] for x in h["labware"] + h["tips"] + h["liquids"]} == {"unknown"}
    assert h["layout"] == {"A1": "tips t200", "D2": "reagent reservoir",
                           "B2": "dilution and read plate"}
    assert len(h["configuration"]["labware_offsets"]) == 3 and h["configuration"]["mode"] == "practice"
    assert h["driver"]["opentrons"] and h["twin"]["flexbench"] == h["driver"]["flexbench"]
    asp = next(s for s in rec["steps"] if s["key"] == "g002:2:aspirate")
    assert (asp["labware"], asp["well"], asp["volume_uL"], asp["flow_uL_s"], asp["z_mm"]) == \
        ("res12", "A3", 100.0, 80.0, 1.0)
    j = rr.join(tw, rec)
    assert j["ok"] and j["pairs"] == 183 and not j["diffs"] and not j["twin_only"] and not j["robot_only"]
    assert j["seconds"] == []                       # a fake clock is not compared with the timing model
    dye = next(p for p in tw["outcome"]["predicted"] if p["quantity"] == "dye fraction of stock")
    assert dye["values"]["A11"] == pytest.approx(0.5) and dye["values"]["A12"] == 0.0
    vol = next(p for p in tw["outcome"]["predicted"] if p["quantity"] == "well volume")
    assert vol["units"] == "uL" and set(vol["values"].values()) == {100.0}


def test_engine_analysis_record(plan, tmp_path):
    ana = plan_analysis(DYE)
    rec = rr.from_engine_analysis(ana, protocol_file=DYE)
    assert rec["label"] == "SIMULATED" and rec["timing"].startswith("none")
    assert not rec["counts"] and set(rec["not_counting_because"]) == {"no raw files",
                                                                       "no pass criterion set before the run"}
    assert all(s["t0_s"] is None for s in rec["steps"])
    assert rr.join(twin(plan, tmp_path), rec)["ok"]
    path = tmp_path / "analysis.json"
    path.write_text(json.dumps(ana))
    assert rr.from_engine_analysis(path, protocol_file=DYE)["raw_files"][0]["sha256"] == rr.sha256_bytes(
        path.read_bytes())


def test_app_run_log_shape(plan, tmp_path):
    """The App's "Download run log" ({...GET /runs/<id>, commands: GET /runs/<id>/commands}) reads the same."""
    path = tmp_path / "app_run_log.json"
    path.write_text(json.dumps(as_run_log(plan_analysis(DYE), "app-run-1")))
    rec = rr.from_robot_log(path, protocol_file=DYE, criterion=rr.pass_criterion(CRITERION, BEFORE))
    assert rec["label"] == "ROBOT" and rec["header"]["instrument"]["serial"] == "unknown"
    assert rr.join(twin(plan, tmp_path), rec)["ok"]


def test_a_failed_command_shows_in_the_join(plan, tmp_path):
    path, ident, _ = fake_run(tmp_path, fail_command={"commandType": "aspirate", "nth": 2, "error": "overpressure"})
    rec = rr.from_robot_log(path, identity=ident, protocol_file=DYE)
    (bad,) = [s for s in rec["steps"] if s["status"] == "failed"]
    assert (bad["key"], bad["rc"], bad["error"]["errorType"]) == ("g001:4:aspirate", 3006, "overpressure")
    fix = next(s for s in rec["steps"] if s["intent"] == "fixit")
    assert fix["key"] is None and fix["type"] == "aspirate" and fix["rc"] == 0
    j = rr.join(twin(plan, tmp_path), rec)
    assert not j["ok"] and [d["key"] for d in j["diffs"]] == ["g001:4:aspirate"]
    assert j["diffs"][0]["status"]["robot"] == "failed" and not j["twin_only"] and not j["robot_only"]


def test_what_does_not_count(plan, tmp_path):
    path, ident, fake = fake_run(tmp_path)
    doc = json.loads(path.read_text())
    assert rr.from_robot_log(doc, identity=ident)["not_counting_because"][0] == "no raw files"
    rec = rr.from_robot_log(path, identity=ident, criterion=rr.pass_criterion(CRITERION, BEFORE))
    assert rec["counts"]
    rec["header"]["pass_criterion"]["text"] = "something easier"
    assert "pass criterion edited after it was fixed (hash mismatch)" in rr.check(rec)["not_counting_because"]
    late = rr.from_robot_log(path, identity=ident, criterion=rr.pass_criterion(CRITERION, "2099-01-01T00:00:00+00:00"))
    assert "pass criterion fixed after the run started" in late["not_counting_because"]
    late["source"]["start_sent_at"] = "2099-01-01T00:00:01+00:00"     # a tool session: this computer's clock decides
    assert rr.check(late)["counts"]
    path.write_text(path.read_text() + " ")
    assert any(w.startswith("raw file changed") for w in rr.check(rec)["not_counting_because"])
    doc["data"]["status"] = "running"
    part = tmp_path / "running.json"
    part.write_text(json.dumps(doc))
    run = rr.from_robot_log(part, identity=ident, criterion=rr.pass_criterion(CRITERION, BEFORE))
    assert run["not_counting_because"] == ["the run had not ended when its log was pulled (status running)"]


def test_measured_outcome(plan, tmp_path):
    path, ident, _ = fake_run(tmp_path)
    rec = rr.from_robot_log(path, identity=ident, criterion=rr.pass_criterion(CRITERION, BEFORE))
    csv = tmp_path / "plate.csv"
    csv.write_text("Well,value\nA1,0.52\nA2,0.31\n")
    rr.attach_measured(rec, rr.measured_from_plate_csv(csv, "absorbance", "AU", "plate reader, 630 nm", "unknown"))
    (m,) = rec["outcome"]["measured"]
    assert m["values"] == {"A1": 0.52, "A2": 0.31} and m["units"] == "AU"
    assert str(csv) in [f["path"] for f in rec["raw_files"]] and rec["counts"]
    saved = rr.save(rec, tmp_path / "records" / "run.runrecord.json")
    assert json.loads(saved.read_text())["schema"] == rr.SCHEMA


def test_twin_record_without_raw_files(plan):
    rec = rr.from_sim(plan)
    assert not rec["counts"] and "no raw files" in rec["not_counting_because"]
    with pytest.raises(ValueError):
        rr._record("PREDICTED", {}, {}, [], "none", [])


GRIPPER = '''requirements = {"robotType": "Flex", "apiLevel": "2.20"}
metadata = {"protocolName": "gripper move", "author": "Di Hu"}


def run(ctx):
    plate = ctx.load_labware("corning_96_wellplate_360ul_flat", "C2")
    ctx.move_labware(plate, "D2", use_gripper=True)
    ctx.home()
'''


@pytest.mark.slow
def test_a_gripper_move_through_the_engine_and_the_fake(tmp_path):
    """No flexbench protocol uses the gripper: a 2-command protocol takes moveLabware (strategy usingGripper) through
    the real engine (opentrons analyze), then through FakeFlex as a run, into a run record (state tier only)."""
    from flexbench.engine import analyze
    path = tmp_path / "gripper_move.py"
    path.write_text(GRIPPER)
    ana = analyze(path)
    (move,) = [c for c in ana["commands"] if c["commandType"] == "moveLabware"]
    assert move["params"]["strategy"] == "usingGripper" and move["params"]["newLocation"] == {"slotName": "D2"}
    assert move["status"] == "succeeded" and ana["commands"][-1]["commandType"] == "home"
    eng = rr.from_engine_analysis(ana)
    assert [s["commandType"] for s in eng["steps"] if s["commandType"] in ("moveLabware", "home")] == \
        ["home", "moveLabware", "home"]
    fake = FakeFlex(analysis_for=lambda data, name: ana)
    with fake.serve():
        w = robot.Client(fake.host, timeout=5.0, read_only=False)
        pid = w.post_file("/protocols", "files", path)["data"]["id"]
        rid = w.post("/runs", {"protocolId": pid, "labwareOffsets": robot.offsets_to_copy(
            fake.runs[fake.lpc_run(pid)])})["data"]["id"]
        w.post(f"/runs/{rid}/actions", {"actionType": "play"})
        fake.finish(rid)
        log, _ = robot.pull_run(robot.Client(fake.host, timeout=5.0), rid, tmp_path / "runs")
    rec = rr.from_robot_log(log, criterion=rr.pass_criterion("the plate ends in D2", BEFORE))
    (step,) = [s for s in rec["steps"] if s["commandType"] == "moveLabware"]
    assert step["status"] == "succeeded" and step["key"] is None and rec["label"] == "FAKE ROBOT"
    assert rec["counts"] and rec["header"]["layout"] == {"C2": "corning_96_wellplate_360ul_flat"}   # as loaded
    assert rec["header"]["labware"][0]["moved_to"] == "D2"
    assert eng["header"]["layout"] == rec["header"]["layout"] and eng["header"]["labware"] == rec["header"]["labware"]
