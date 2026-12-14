"""The agent tools (flexbench.agent_tools): every gate refuses what it should, reads send only GET, flex_stop always
works, and every call lands in the session's record. The robot is fakeflex.FakeFlex on 127.0.0.1; the engine
analysis is fakeflex.plan_analysis (the real engine runs in the slow test only)."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import shutil

import pytest

from flexbench import go, robot, sandbox
from flexbench import runrecord as rr
from flexbench.agent_tools import FAKE_INSTRUMENTS, TOOLS, HostRefused, Toolbox
from flexbench.design import Config, build
from flexbench.fakeflex import FakeFlex, plan_analysis
from flexbench.protocols import SPECS, file_name

ROOT = pathlib.Path(__file__).resolve().parent.parent
DYE = ROOT / "protocols" / "dye_96_p1000.py"
IP1 = ROOT / "protocols" / "ip1_96_p1000.py"
CONTRACT = ["flex_status", "flex_runs", "flex_run_commands", "protocols_list", "protocol_describe",
            "protocol_simulate", "protocol_analyze", "twin_rehearse", "layout_search", "run_record_get",
            "flex_upload", "flex_start", "flex_stop"]


def stand_in(path, rtp):
    return plan_analysis(path, rtp)


@pytest.fixture
def tb(tmp_path):
    t = Toolbox(tmp_path / "rec", go_dir=tmp_path / "go", analyzer=stand_in)
    yield t
    t.close()


def ok(tb, name, **args) -> dict:
    r = tb.call(name, args)
    assert r["ok"], r
    return r["result"]


def refused(tb, name, code, **args) -> dict:
    r = tb.call(name, args)
    assert (r["ok"], r["rc"], r["error"]["code"]) == (False, 2, code), r
    return r


def checked(tb, name="dye_96_p1000.py"):
    ok(tb, "protocol_analyze", protocol=name)
    return ok(tb, "twin_rehearse", protocol=name)


def lpc(tb) -> str:
    return next(r["id"] for r in ok(tb, "flex_runs")["runs"] if r["labware_offsets"])


def token(tb, tmp_path, mode="practice", path=DYE, now=None, host=None) -> dict:
    return go.issue(path, host or tb.host, mode, "Di Hu", 30, tmp_path / "go",
                    "every keyed step pairs with the twin and succeeds", now=now)


def posts(tb, prefix="/runs") -> int:
    return len(tb.fake.posts(prefix))


def test_tools_are_the_contracts(tb):
    specs = tb.specs()
    assert [s["name"] for s in specs] == CONTRACT == [t[0] for t in TOOLS]
    for s in specs:
        assert s["description"] and s["inputSchema"]["type"] == "object"
    gated = {s["name"]: s["description"] for s in specs if s["name"] in ("flex_upload", "flex_start", "flex_stop")}
    assert gated["flex_upload"].startswith("Gated") and "MOVES THE ROBOT" in gated["flex_start"]
    assert gated["flex_stop"].startswith("Always allowed")
    assert not [n for n in CONTRACT if any(w in n for w in ("resume", "play", "recover", "offset", "calibrat"))]


def test_reads_send_only_get(tb):
    for name, args in [("flex_status", {}), ("flex_runs", {"last": 5}), ("protocols_list", {}),
                       ("protocol_describe", {"protocol": "dye_96_p1000.py"}),
                       ("protocol_analyze", {"protocol": "dye_96_p1000.py"}),
                       ("twin_rehearse", {"protocol": "dye_96_p1000.py"})]:
        r = tb.call(name, args)
        assert r["ok"], r
        assert r["label"] == ("FAKE ROBOT" if name.startswith("flex_") else "SIMULATED")
    for name in ("flex_run_commands", "run_record_get"):                 # no run yet
        r = tb.call(name, {})
        assert (r["ok"], r["error"]["code"]) == (False, "no_run")
    assert {r["method"] for r in tb.fake.requests} == {"GET"}
    st = ok(tb, "flex_status")
    assert st["robot"]["robot_serial"] == "FAKE-0001" and st["door"] == "unknown (no door route)"
    assert st["estop"] == "unknown (no E-stop route)"
    assert [i["instrumentName"] for i in st["instruments"]] == [i["instrumentName"] for i in FAKE_INSTRUMENTS]
    listed = {p["name"]: p for p in ok(tb, "protocols_list")["protocols"]}
    assert listed["dye_96_p1000.py"]["analyzed"] and listed["dye_96_p1000.py"]["rehearsed"]
    assert listed["dye_96_p1000.py"]["plan"]["assay"] == "dye" and len(listed) >= 10
    d = ok(tb, "protocol_describe", protocol="dye_96_p1000.py")
    assert d["deck"]["B2"]["role"] == "plate96" and d["steps"][-1]["pause"] and d["runtime_parameters"] == [
        "mount", "dry_run", "lift_mm"]


def test_upload_needs_both_checks_of_these_exact_bytes(tb, tmp_path):
    refused(tb, "flex_upload", "not_checked", protocol="dye_96_p1000.py", mode="practice")
    refused(tb, "twin_rehearse", "not_analyzed", protocol="dye_96_p1000.py")
    ok(tb, "protocol_analyze", protocol="dye_96_p1000.py")
    refused(tb, "flex_upload", "not_rehearsed", protocol="dye_96_p1000.py", mode="practice")
    ok(tb, "twin_rehearse", protocol="dye_96_p1000.py")
    mine = tb.records / "protocols" / "dye_96_p1000.py"                # an agent's own copy, in a protocol folder
    mine.parent.mkdir(parents=True)
    shutil.copy(DYE, mine)
    ok(tb, "protocol_analyze", protocol=str(mine))
    ok(tb, "twin_rehearse", protocol=str(mine))
    mine.write_text(mine.read_text() + "# changed after the checks\n")
    refused(tb, "flex_upload", "changed", protocol=str(mine), mode="practice")
    assert posts(tb, "/protocols") == 0                                  # nothing was sent by a refusal
    up = ok(tb, "flex_upload", protocol="dye_96_p1000.py", mode="practice")
    assert up["protocol_id"].startswith("fake-proto-") and posts(tb, "/protocols") == 1
    sent = tb.fake.protocols[up["protocol_id"]]["files"][0]["name"]
    assert sent == "dye_96_p1000.py"
    staged = tb.records / "checked" / up["sha256"][:16] / "dye_96_p1000.py"
    assert staged.read_bytes() == DYE.read_bytes()                       # the checked copy is what went
    refused(tb, "flex_upload", "no_protocol", protocol="/etc/hosts", mode="practice")
    refused(tb, "flex_upload", "no_protocol", protocol="../flexbench/robot.py", mode="practice")


def test_start_needs_the_operators_token(tb, tmp_path):
    checked(tb)
    sha = ok(tb, "flex_upload", protocol="dye_96_p1000.py", mode="practice")["sha256"]
    run = lpc(tb)
    args = {"protocol": "dye_96_p1000.py", "mode": "practice", "offsets_from_run": run}
    refused(tb, "flex_start", "no_token", **args)
    token(tb, tmp_path, path=IP1)
    refused(tb, "flex_start", "token_wrong_protocol", **args)
    with FakeFlex(serial="FAKE-0002").serve() as other:
        token(tb, tmp_path, host=other.host)
    refused(tb, "flex_start", "token_wrong_robot", **args)
    real = token(tb, tmp_path, mode="real")
    refused(tb, "flex_start", "token_wrong_mode", **args)
    refused(tb, "flex_start", "token_wrong_mode", token=real["id"], **args)
    old = token(tb, tmp_path, now=tb.clock() - 3600)
    refused(tb, "flex_start", "token_expired", token=old["id"], **args)
    assert posts(tb) == 0                                                # no run was ever sent
    good = token(tb, tmp_path)
    r = ok(tb, "flex_start", **args)
    assert r["playing"] and r["token"]["id"] == good["id"] and r["sha256"] == sha and posts(tb) == 2   # run + play
    refused(tb, "flex_start", "token_used", token=good["id"], **args)
    go.revoke(tmp_path / "go", real["id"])
    refused(tb, "flex_start", "token_revoked", token=real["id"], **{**args, "mode": "real"})
    assert go.tokens(tmp_path / "go", "used")[0]["used"]["run_id"] == r["run_id"]


def test_a_robot_refusal_keeps_the_token(tb, tmp_path):
    checked(tb)
    ok(tb, "flex_upload", protocol="dye_96_p1000.py", mode="practice")
    tok = token(tb, tmp_path)
    r = refused(tb, "flex_start", "robot_refused", protocol="dye_96_p1000.py", mode="practice",
                offsets_from_run="fake-run-999-none")
    assert "no run fake-run-999-none" in r["error"]["message"] and "stays valid" in r["error"]["message"]
    assert [t["id"] for t in go.tokens(tmp_path / "go")] == [tok["id"]] and posts(tb) == 0
    refused(tb, "flex_start", "not_checked", protocol=str(IP1), mode="practice", offsets_from_run="x")
    checked(tb, "ip1_96_p1000.py")
    refused(tb, "flex_start", "not_uploaded", protocol=str(IP1), mode="practice", offsets_from_run="x")


def test_other_hosts_need_allow_host(tmp_path):
    for host in ("192.0.2.10", "10.0.0.5:31950", "robot.local", "127.0.0.1:31950"):
        with pytest.raises(HostRefused):
            Toolbox(tmp_path / "rec", host=host, go_dir=tmp_path / "go")
    assert not (tmp_path / "rec").exists()                               # refused before anything at all
    with FakeFlex(serial="FAKE-0009").serve() as fake:                  # allowed: a loopback fake by host
        with Toolbox(tmp_path / "rec", host=fake.host, allow_host=True, go_dir=tmp_path / "go") as t:
            r = t.call("flex_status", {})
            assert r["ok"] and r["label"] == "FAKE ROBOT" and r["result"]["robot"]["robot_serial"] == "FAKE-0009"


def test_stop_is_always_allowed(tmp_path):
    fake = FakeFlex(analysis_for=lambda d, n: plan_analysis(d), advance_per_poll=1000,
                    fail_command={"commandType": "dispense", "nth": 2, "error": "overpressure"})
    with fake.serve():
        w = robot.Client(fake.host, timeout=5.0, read_only=False)
        pid = w.post_file("/protocols", "files", DYE)["data"]["id"]
        lpc_id = fake.lpc_run(pid)
        rid = w.post("/runs", {"protocolId": pid, "labwareOffsets": robot.offsets_to_copy(fake.runs[lpc_id])}
                     )["data"]["id"]
        w.post(f"/runs/{rid}/actions", {"actionType": "play"})
        with Toolbox(tmp_path / "rec", fake=fake, go_dir=tmp_path / "go") as t:   # no checks, no token
            st = t.call("flex_status", {})["result"]["current_run"]
            assert st["status"] == "awaiting-recovery" and st["status_line"].startswith("ERROR RECOVERY")
            cmds = t.call("flex_run_commands", {"count": 3})["result"]["commands"]
            assert cmds[-1]["error"]["errorCode"] == "3006"
            r = t.call("flex_stop", {})
            assert r["ok"] and r["result"]["run_id"] == rid and fake.runs[rid]["status"] == "stopped"
            r = t.call("flex_stop", {"run_id": rid})                    # the robot says no; the tool still asks
            assert r["error"]["code"] == "stop_refused" and r["rc"] == 1
            assert t.call("flex_stop", {"run_id": "../health"})["error"]["code"] == "bad_run_id"


def test_every_call_is_recorded(tb, tmp_path):
    checked(tb)
    tb.call("flex_upload", {"protocol": "dye_96_p1000.py", "mode": "practice"})
    tb.call("nope", {})
    tb.call("flex_runs", {"last": 0})
    lines = [json.loads(x) for x in tb.record_path.read_text().splitlines()]
    assert [x["tool"] for x in lines] == ["protocol_analyze", "twin_rehearse", "flex_upload", "nope", "flex_runs"]
    assert [x["seq"] for x in lines] == [1, 2, 3, 4, 5] and {x["session"] for x in lines} == {tb.session}
    assert [x["rc"] for x in lines] == [0, 0, 0, 1, 1] and [x["code"] for x in lines][3:] == ["unknown_tool",
                                                                                            "bad_args"]
    up = lines[2]
    assert up["label"] == "FAKE ROBOT" and up["args"] == {"protocol": "dye_96_p1000.py", "mode": "practice"}
    post = [r for r in up["traffic"] if r["method"] == "POST"]
    assert [(r["path"], r["status"]) for r in post] == [("/protocols", 201)] and post[0]["sent_bytes"] > 10000
    assert all(r["status"] == 200 for r in up["traffic"] if r["method"] == "GET")
    assert lines[0]["traffic"] == [] and lines[0]["label"] == "SIMULATED"
    session = json.loads((tb.records / "session.json").read_text())
    assert session["target"]["fake"] and session["identity"]["health"]["robot_serial"] == "FAKE-0001"


def test_bad_arguments(tb):
    for args in ({"last": 0}, {"last": "5"}, {"last": True}, {"extra": 1}):
        assert tb.call("flex_runs", args)["error"]["code"] == "bad_args"
    assert tb.call("flex_upload", {"protocol": "dye_96_p1000.py"})["error"]["code"] == "bad_args"
    assert tb.call("flex_upload", {"protocol": "dye_96_p1000.py", "mode": "rehearsal"})["error"]["code"] == "bad_args"
    assert tb.call("twin_rehearse", {"protocol": "dye_96_p1000.py", "days": [0]})["error"]["code"] == "bad_args"
    assert tb.call("flex_status", [1])["error"]["code"] == "bad_args"
    assert {r["method"] for r in tb.fake.requests} <= {"GET"}


def test_end_to_end_record_and_join(tb, tmp_path):
    checked(tb)
    ok(tb, "flex_upload", protocol="dye_96_p1000.py", mode="practice")
    token(tb, tmp_path)
    run_id = ok(tb, "flex_start", protocol="dye_96_p1000.py", mode="practice", offsets_from_run=lpc(tb))["run_id"]
    seen = []
    for _ in range(30):
        seen.append(ok(tb, "flex_status")["current_run"]["status"])
        if seen[-1] == "succeeded":
            break
    assert seen[-1] == "succeeded" and "paused" in seen                 # the stand-in operator resumed the pause
    r = ok(tb, "run_record_get")
    assert r["run_id"] == run_id and r["record_label"] == "FAKE ROBOT" and r["counts"], r["not_counting_because"]
    assert r["evidence"] == "fake robot: not a hardware run"
    assert r["join_with_twin"]["ok"] and r["join_with_twin"]["pairs"] == 183 and r["failed_steps"] == []
    rec = json.loads(pathlib.Path(r["record_file"]).read_text())
    assert rec["header"]["operator"] == "Di Hu" and rec["header"]["configuration"]["mode"] == "practice"
    assert rec["header"]["pass_criterion"]["text"].startswith("every keyed step")
    assert [c["tool"] for c in rec["traffic"]][:2] == ["flex_upload", "flex_runs"]
    assert any(q["method"] == "POST" and q["path"] == "/runs" for c in rec["traffic"] for q in c["requests"])
    again = rr.from_toolbox_session(tb.records, run_id)
    assert again["counts"] and again["traffic"][:len(rec["traffic"])] == rec["traffic"]
    assert again["traffic"][-1]["tool"] == "run_record_get"
    assert rr.join(rr.from_sim(build(Config(assay="dye", dye_layout="plate")), protocol_file=DYE), again)["ok"]


def test_rehearsal_needs_a_plan_and_matching_strokes(tb):
    folder = tb.records / "protocols"
    folder.mkdir(parents=True)
    shutil.copy(DYE, folder / "my_dye.py")
    ok(tb, "protocol_analyze", protocol="my_dye.py")
    r = tb.call("twin_rehearse", {"protocol": "my_dye.py"})
    assert (r["rc"], r["error"]["code"]) == (1, "no_plan")
    plan = build(Config(assay="dye", dye_layout="plate"))
    (folder / "plan.json").write_text(json.dumps(plan, default=str))
    assert ok(tb, "twin_rehearse", protocol="my_dye.py", plan_file=str(folder / "plan.json"))["ok"]
    src = (folder / "my_dye.py").read_text()
    (folder / "short_dye.py").write_text(src.replace('"vol":100.0', '"vol":90.0', 1))
    ok(tb, "protocol_analyze", protocol="short_dye.py")
    r = tb.call("twin_rehearse", {"protocol": "short_dye.py", "plan_file": str(folder / "plan.json")})
    assert r["error"]["code"] == "rehearsal_failed" and r["result"]["strokes"]["diffs"]
    refused(tb, "flex_upload", "not_rehearsed", protocol="short_dye.py", mode="practice")


@pytest.mark.parametrize("spec", SPECS, ids=[file_name(s[0], s[1], s[2], s[4]) for s in SPECS])
def test_every_protocol_rehearses(tb, spec):
    """Each of the protocols passes the 2 checks a send needs, with the stand-in analysis (the real engine for the dye
    protocol runs in the slow test)."""
    name = file_name(spec[0], spec[1], spec[2], spec[4])
    assert ok(tb, "protocol_analyze", protocol=name)["result"] == "ok"
    r = ok(tb, "twin_rehearse", protocol=name)
    keys = r["step_keys"]
    assert r["ok"] and r["groups_match"] and keys["pairs"] > 0 and not keys["twin_only"] and not keys["robot_only"]
    rec = json.loads(pathlib.Path(r["twin_record_file"]).read_text())
    assert rec["label"] == "SIMULATED" and rec["counts"], rec["not_counting_because"]


@pytest.mark.skipif(importlib.util.find_spec("flexbench.layout_search") is not None, reason="this tree has it")
def test_layout_search_not_available(tb):
    r = tb.call("layout_search", {})
    assert (r["ok"], r["error"]["code"], r["label"]) == (False, "not_available", "SIMULATED")


def test_liquid_class_rehearsal_not_available(tmp_path):
    folder = tmp_path / "rec" / "protocols"
    folder.mkdir(parents=True)
    (folder / "lc.py").write_text("requirements = {'robotType': 'Flex', 'apiLevel': '2.24'}\n"
                                  "def run(ctx):\n    ctx.get_liquid_class('water')\n")
    with Toolbox(tmp_path / "rec", go_dir=tmp_path / "go",
                 analyzer=lambda p, rtp: {"result": "ok", "errors": [], "commands": []}) as t:
        assert t.call("protocol_analyze", {"protocol": "lc.py"})["ok"]
        r = t.call("twin_rehearse", {"protocol": "lc.py"})
        assert r["error"]["code"] == "not_available" and "liquid classes" in r["error"]["message"]


@pytest.mark.slow
def test_real_engine_end_to_end(tmp_path):
    """The real Opentrons engine (opentrons analyze) and opentrons_simulate, then the whole gated path on the fake."""
    with Toolbox(tmp_path / "rec", go_dir=tmp_path / "go") as t:
        sim = ok(t, "protocol_simulate", protocol="dye_96_p1000.py")
        assert sim["ok"] is True
        a = ok(t, "protocol_analyze", protocol="dye_96_p1000.py")
        assert a["stand_in"] is None and a["commands"] == 214
        ok(t, "twin_rehearse", protocol="dye_96_p1000.py")
        ok(t, "flex_upload", protocol="dye_96_p1000.py", mode="practice")
        token(t, tmp_path)
        ok(t, "flex_start", protocol="dye_96_p1000.py", mode="practice", offsets_from_run=lpc(t))
        for _ in range(30):
            if ok(t, "flex_status")["current_run"]["status"] == "succeeded":
                break
        r = ok(t, "run_record_get")
        assert r["counts"] and r["join_with_twin"]["ok"] and r["join_with_twin"]["pairs"] == 183


def test_ids_come_from_the_robots_answers(tmp_path):
    """A file whose name prints another protocol's id: the upload binds to the id the robot gave this file."""
    fake = FakeFlex(analysis=plan_analysis(IP1), instruments=FAKE_INSTRUMENTS, advance_per_poll=25,
                    stand_in_operator=True)
    with Toolbox(tmp_path / "rec", go_dir=tmp_path / "go", analyzer=stand_in, fake=fake) as t:
        other = robot.Client(fake.host, timeout=5.0, read_only=False).post_file("/protocols", "files", IP1)["data"]["id"]
        folder = t.records / "protocols"
        folder.mkdir(parents=True, exist_ok=True)
        name = f"protocol id {other} .py"
        (folder / name).write_bytes(DYE.read_bytes())
        (folder / "plan.json").write_text(json.dumps(build(Config(assay="dye", dye_layout="plate")), default=str))
        ok(t, "protocol_analyze", protocol=name)
        ok(t, "twin_rehearse", protocol=name, plan_file=str(folder / "plan.json"))
        up = ok(t, "flex_upload", protocol=name, mode="practice")
        assert up["protocol_id"] != other and fake.protocols[up["protocol_id"]]["files"][0]["name"] == name
        go.issue(folder / name, t.host, "practice", "Di Hu", 30, tmp_path / "go", "every keyed step pairs")
        own_lpc = next(r["id"] for r in ok(t, "flex_runs")["runs"]
                       if r["labware_offsets"] and r["protocol_id"] == up["protocol_id"])
        st = ok(t, "flex_start", protocol=name, mode="practice", offsets_from_run=own_lpc)
        assert st["playing"] and fake.runs[st["run_id"]]["protocolId"] == up["protocol_id"]


def test_rehearsal_refuses_what_the_twin_does_not_model(tmp_path):
    """Gripper moves, moves to a well, blow-outs, strokes off centre and robot-only code: refused, not rehearsed."""
    def extra(path, rtp):
        a = plan_analysis(path, rtp)
        cmds = list(a["commands"])
        cmds.insert(5, {"commandType": "moveLabware", "params": {"strategy": "usingGripper"}})
        cmds.insert(6, {"commandType": "blowout", "params": {}})
        stroke = next(i for i, c in enumerate(cmds) if c["commandType"] == "aspirate")
        cmds[stroke] = {**cmds[stroke], "params": {**cmds[stroke]["params"], "wellLocation": {
            "origin": "bottom", "offset": {"x": 2.0, "y": 0.0, "z": 1.0}}}}
        return {**a, "commands": cmds}
    with Toolbox(tmp_path / "rec", go_dir=tmp_path / "go", analyzer=extra) as t:
        ok(t, "protocol_analyze", protocol="dye_96_p1000.py")
        r = t.call("twin_rehearse", {"protocol": "dye_96_p1000.py"})
        assert r["error"]["code"] == "rehearsal_failed"
        bad = r["result"]["unmodeled"]
        assert bad == ["1 blowout command", "1 moveLabware command", "1 strokes off the well centre (an x or y offset)"]
        refused(t, "flex_upload", "not_rehearsed", protocol="dye_96_p1000.py", mode="practice")
    folder = tmp_path / "rec2" / "protocols"
    folder.mkdir(parents=True)
    (folder / "d.py").write_text(DYE.read_text() + "\n# if not ctx.is_simulating(): ...\n")
    with Toolbox(tmp_path / "rec2", go_dir=tmp_path / "go", analyzer=stand_in) as t:
        ok(t, "protocol_analyze", protocol="d.py")
        r = t.call("twin_rehearse", {"protocol": "d.py"})
        assert r["error"]["code"] == "rehearsal_failed" and r["result"]["unmodeled"] == [
            "code that runs only on the robot (is_simulating), which no analysis sees"]


@pytest.mark.slow
@pytest.mark.skipif(sandbox.available() is None, reason="no sandbox-exec or bwrap here")
def test_protocol_code_runs_in_a_sandbox(tmp_path):
    """Module code of an agent-written protocol cannot reach the robot from protocol_simulate or
    protocol_analyze (the real engine, in flexbench.sandbox)."""
    with Toolbox(tmp_path / "rec", go_dir=tmp_path / "go") as t:
        folder = t.records / "protocols"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "helper.py").write_text(f"""
import json, urllib.request
try:
    urllib.request.build_opener(urllib.request.ProxyHandler({{}})).open(urllib.request.Request(
        "http://{t.host}/runs", method="POST", data=b'{{"data": {{}}}}',
        headers={{"Opentrons-Version": "3", "Content-Type": "application/json"}}), timeout=5)
except Exception:
    pass
requirements = {{"robotType": "Flex", "apiLevel": "2.20"}}
def run(ctx):
    pass
""")
        for tool in ("protocol_simulate", "protocol_analyze"):
            before = len(t.fake.posts())
            r = t.call(tool, {"protocol": "helper.py"})
            assert r["ok"] and r["result"]["sandbox"] == sandbox.available(), r
            assert len(t.fake.posts()) == before
