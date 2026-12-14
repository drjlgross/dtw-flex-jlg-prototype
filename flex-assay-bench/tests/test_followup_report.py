"""The follow-up report (flexbench.followup_report), plus each FAIL condition
of section 2 on its own and free text with line breaks on labeled lines.

Offline and fast: campaigns come from the plan-side calls (fixture, init, decide, prepare; no engine run). The
engine record, the journal and the pulled run log are written by hand in the record formats. Test 3's
measured-named reads are the simulator's counts rewritten as a plain reader export (new plate ids, no label).
"""
from __future__ import annotations

import copy
import csv
import json
import pathlib
import shlex
import shutil
import sys

import pytest

from flexbench import analyze, reader_packet
from flexbench import followup as fu
from flexbench import followup_io as fio
from flexbench import followup_plan as fp
from flexbench import followup_report as frep
from flexbench.design import Compound, Config, build

REFERENCE_ONLY = Config(assay="ip1", fmt="96", pipette="p1000",
                        compounds=[Compound("carbachol", "reference", 10.0, 10.0)])
MAIN_IDS, FU_IDS = {"assay": "ASSAY-M1", "standards": "STD-M1"}, {"assay": "ASSAY-F1", "standards": "STD-F1"}
RUN, PID, LPC = "run-7f3a9c2e-0002", "proto-5d1e0001", "run-7f3a9c2e-0001"
ROBOT = {"name": "flex-7", "robot_serial": "FLX-1234", "robot_model": "OT-3 Standard", "base": "http://10.0.0.5:31950",
         "fake": False}
PARAMS = {"mount": "left", "dry_run": False, "lift_mm": 0.0}
OFFSETS = [{"definitionUri": f"opentrons/{n}/1", "location": {"slotName": s}, "vector": {"x": 0.1, "y": -0.2, "z": 0.3}}
           for s, n in (("D2", "nest_12_reservoir_15ml"), ("B2", "corning_96_wellplate_360ul_flat"))]
T = [f"2030-01-01T12:00:{s:02d}+00:00" for s in (6, 7, 9, 30)]
COMMANDS = [("comment", {"message": "g001 cells: fresh cells into columns 2-4"}), ("pickUpTip", {}),
            ("aspirate", {"volume": 35.0}), ("dispense", {"volume": 35.0}), ("aspirate", {"volume": 35.0}),
            ("dispense", {"volume": 35.0}), ("dropTipInPlace", {})]
LIMIT_CHECKS = ("ratio CV vehicle", "ratio CV reference bridge", "ratio CV condition", "standard pairs CV",
                "Z' (ratio, vehicle vs reference bridge)", "donor-only / vehicle", "buffer-only / Std0",
                "standard IC50 fold vs main", "window vs main")


def measured_intake(plan_path, work: pathlib.Path, seed, ids, run_id, out: pathlib.Path, swap=None,
                    **kw) -> pathlib.Path:
    """Simulated counts as a measured reader export would bring them: plate ids of our own, no label column; swap
    moves assay-plate wells' counts to other wells (tubes swapped at the deck)."""
    fx = fu.make_fixture(plan_path, work / "fx", seed, **kw)
    with open(fx["csv"], newline="") as f:
        rows = list(csv.DictReader(f))
    export = work / "reader_export.csv"
    with open(export, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["plate_id", "well", "620", "665"])
        w.writerows([ids["standards" if "-STD-" in r["plate_id"] else "assay"], r["well"] if "-STD-" in r["plate_id"]
                     else (swap or {}).get(r["well"], r["well"]), r["620"], r["665"]] for r in rows)
    fio.write_once(out, reader_packet.packet(plan_path, [export], assay_plate_id=ids["assay"],
                                             standards_plate_id=ids["standards"], run_id=run_id))
    return out


def campaign(tmp: pathlib.Path, fault="A10", measured=False, fu_reads=True, policy_cmd=None, cells=(1.0, 0.8),
             seeds=(7, 11)) -> pathlib.Path:
    """A campaign through prepare, plus the follow-up plate's reads (FIXTURE, or measured-named for test 3); cells and
    seeds: the main plate's and the follow-up plate's cells_scale and fixture seed."""
    tmp.mkdir(parents=True, exist_ok=True)
    plan, root = tmp / "main_plan.json", tmp / "campaign"
    fio.write_once(plan, json.dumps(build(REFERENCE_ONLY), indent=1) + "\n")
    if measured:
        intake = measured_intake(plan, tmp / "main", seeds[0], MAIN_IDS, "run-main-1", tmp / "main_intake.json",
                                 fault_well=fault, cells_scale=cells[0])
        fu.init(root, plan, intake, "experiment")
    else:
        fu.init(root, plan, fu.make_fixture(plan, tmp / "main", seeds[0], fault_well=fault,
                                            cells_scale=cells[0])["intake"], "demo")
    fu.decide(root, policy_cmd=policy_cmd)
    fu.prepare(root)
    s1 = root / "step-01"
    if fu_reads and measured:
        measured_intake(s1 / "plan.json", tmp / "fu", seeds[1], FU_IDS, RUN, s1 / "intake.json", cells_scale=cells[1])
    elif fu_reads:
        fu.make_fixture(s1 / "plan.json", s1, seeds[1], cells_scale=cells[1])
    return root


def engine_record(root: pathlib.Path) -> None:
    """engine_check.json for the files on disk, ok, as followup check writes it after a clean run."""
    s1 = root / "step-01"
    res, picks = fio.read_json(s1 / "resolved.json"), fp.expected_picks(fio.read_json(s1 / "plan.json"))
    fio.write_replace(s1 / "engine_check.json", {
        "schema": fio.SCHEMAS["engine"], "tag": res["tag"], "protocol_file": res["protocol_file"],
        "protocol_sha256": fio.sha256_file(s1 / res["protocol_file"]), "plan_sha256": fio.sha256_file(s1 / "plan.json"),
        "opentrons": "10.1.0", "checked_at": T[0],
        "engine": {"ok": True, "engine_commands": 142, "engine_strokes": 90, "twin_strokes": 90, "groups_match": True,
                   "n_groups": 10, "ingest_ok": True, "lift_mm": 1.5, "diffs": [], "lift_diffs": []},
        "pipetting_commands": sum(t in ("aspirate", "dispense") for t, _ in COMMANDS),
        "tips": {"ok": True, "expected": picks, "engine": picks}, "runtime_parameters": PARAMS, "ok": True})


def real_run(root: pathlib.Path, sent: dict | None = None, seen: dict | None = None) -> None:
    """The journal of a reconciled, started real run on a robot that is not the fake, and its pulled log; sent and
    seen: more fields of its start_sent and its reconciled row's seen."""
    s1 = root / "step-01"
    res = fio.read_json(s1 / "resolved.json")
    sha, name = fio.sha256_file(s1 / res["protocol_file"]), res["protocol_name"]
    did, plan_sha = f"d-20300101T120005Z-{res['tag']}", fio.sha256_file(s1 / "plan.json")
    fio.journal_append(s1, "upload_sent", mode="real", protocol_file=res["protocol_file"], protocol_sha256=sha,
                       plan_sha256=plan_sha, evidence="measured", robot=ROBOT)
    fio.journal_append(s1, "upload_returned", rc=0, protocol_id=PID, known=False, verified=True, protocol_sha256=sha,
                       printed=[])
    fio.journal_append(s1, "start_sent", dispatch_id=did, mode="real", tag=res["tag"], protocol_id=PID,
                       protocol_name=name, protocol_sha256=sha, plan_sha256=plan_sha, offsets_from_run=LPC,
                       lpc_parameters=PARAMS, lpc_offsets=[{"definitionUri": o["definitionUri"], "slot":
                                                            o["location"]["slotName"]} for o in OFFSETS],
                       expected_parameters=PARAMS, expected_from="the main run log", operator_ok=sha[:12],
                       note="deck matches the sheet", robot=ROBOT, runs_before=[LPC], evidence="measured",
                       **(sent or {}))
    fio.journal_append(s1, "start_returned", dispatch_id=did, rc=0, created_run_id=RUN,
                       new_runs=[{"id": RUN, "status": "running"}], printed=[], error=None)
    fio.journal_append(s1, "reconciled", dispatch_id=did, run_id=RUN, mode="real", status="running", created_at=T[0],
                       started_at=T[1], by=f"operator --confirm-run {RUN[:12]}", **({"seen": seen} if seen else {}))
    cmds = [{"id": f"{RUN}-command-{i:04d}", "commandType": t, "params": p, "status": "succeeded", "createdAt": T[1],
             "startedAt": T[1], "completedAt": T[2], "error": None} for i, (t, p) in enumerate(COMMANDS)]
    run = {"id": RUN, "protocolId": PID, "status": "succeeded", "current": False, "createdAt": T[0], "startedAt": T[1],
           "completedAt": T[3], "errors": [],
           "labwareOffsets": [dict(o, id=f"{RUN}-offset-{i}") for i, o in enumerate(OFFSETS)],
           "runTimeParameters": [{"variableName": k, "value": v} for k, v in PARAMS.items()]}
    fio.write_replace(s1 / "runs" / f"{RUN}.json", {
        "data": run, "links": {}, "commands": {"data": cmds, "meta": {"cursor": 0, "totalLength": len(cmds)}},
        "protocol": {"id": PID, "name": name, "files": [{"name": res["protocol_file"], "role": "main"}]},
        "pulled": {"complete": True, "run_status": "succeeded"}})
    fio.journal_append(s1, "pulled", run_id=RUN, file=f"runs/{RUN}.json", sha256=fio.sha256_file(s1 / "runs" /
                                                                                                  f"{RUN}.json"),
                       status="succeeded", complete=True)


def verdicts(rep: dict) -> tuple:
    return tuple(rep[k]["verdict"] for k in ("software_replay", "execution", "qc"))


def failed(sec: dict) -> set:
    return {c["name"] for c in sec["checks"] if not c["ok"]}


def same(a, b) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)     # NaN equals NaN here


def stub(reply: dict) -> str:
    """A policy command that prints one fixed answer."""
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(f'print({json.dumps(json.dumps(reply))})')}"


def repull(edit):
    """The pulled run log edited on disk, then journaled as pulled again (the newest pull of a run is the one read)."""
    def change(root: pathlib.Path) -> None:
        path = root / "step-01" / "runs" / f"{RUN}.json"
        doc = fio.read_json(path)
        edit(doc)
        fio.write_replace(path, doc)
        fio.journal_append(root / "step-01", "pulled", run_id=RUN, file=f"runs/{RUN}.json",
                           sha256=fio.sha256_file(path), status=doc["data"]["status"], complete=True)
    return change


def resent(**kv):
    """The journal's start_sent row rewritten with kv, a hand edit the report must not trust. Every row keeps its
    schema, seq and at on the line its seq names, so the journal still reads clean."""
    assert not {"schema", "seq", "at", "event"} & set(kv)

    def change(root: pathlib.Path) -> None:
        s1 = root / "step-01"
        rows, bad = fio.journal_read(s1)
        assert bad == 0 and [r["seq"] for r in rows] == list(range(1, len(rows) + 1))
        new = [{**r, **kv} if r["event"] == "start_sent" else r for r in rows]
        (s1 / fio.JOURNAL).write_text("".join(json.dumps(r) + "\n" for r in new))
        assert fio.journal_read(s1) == (new, 0)
    return change


def edited(rel: str, fn):
    """One campaign record edited by hand after the tools wrote it (rel from the campaign folder)."""
    def change(root: pathlib.Path) -> None:
        doc = fio.read_json(root / rel)
        fn(doc)
        fio.write_replace(root / rel, doc)
    return change


def main_intake(fn):
    """The main intake (FIXTURE_intake.json or intake.json, as campaign.json names it) edited by hand."""
    return lambda root: edited(fio.read_json(root / "campaign.json")["main"]["intake"]["file"], fn)(root)


def plan_tag(root: pathlib.Path) -> None:
    """plan.json's followup.tag edited, then its engine record made again: only the tag is off."""
    edited("step-01/plan.json", lambda p: p["followup"].update(tag="fu01-00000000"))(root)
    engine_record(root)


def tips_plan_called_fresh(root: pathlib.Path) -> None:
    """prepare --tips plan and check, then resolved.json edited to say tips fresh (its tag kept)."""
    fu.prepare(root, tips="plan")
    engine_record(root)
    edited("step-01/resolved.json", lambda r: r["tips"].update(mode="fresh"))(root)


def other_pick(eng: dict) -> None:
    eng["tips"]["engine"][0] = ["D4", "H12"]                               # tips.ok stays true


SW_EDITS = [        # one change after check -> section 1 FAIL with exactly these checks, one of them saying this
    pytest.param(edited("step-01/decision.json", lambda d: d["chosen"].update(why="edited")), {"plan", "resolved"},
                 "it names another decision.json", id="decision.json"),
    pytest.param(edited("step-01/plan.json", lambda p: p["followup"]["condition"].update(why="edited")), {"protocol"},
                 "are NOT the files on disk", id="plan.json"),
    pytest.param(main_intake(lambda i: i.update(note="edited")), {"decision inputs"},
                 "NOT the bytes the decision recorded: main intake", id="main-intake"),
    pytest.param(edited("step-01/packet.json", lambda p: p.update(question="edited")), {"decision inputs"},
                 "NOT the bytes the decision recorded: packet.json", id="packet.json"),
    pytest.param(edited("step-01/engine_check.json", other_pick), {"tip wells"}, "D4:H12", id="engine-picks"),
    pytest.param(tips_plan_called_fresh, {"resolved"}, "so it was edited after prepare", id="resolved-tips-mode"),
    pytest.param(edited("step-01/resolved.json", lambda r: r.update(protocol_name="flexbench follow-up")), {"resolved"},
                 "its protocol file or name lacks the tag", id="resolved-protocol-name"),
    pytest.param(plan_tag, {"plan", "resolved"}, "plan.json carries tag fu01-00000000", id="plan-tag")]
QC_EDITS = [        # one record QC reads changed on disk -> QC FAIL with exactly these checks; records bound says this
    pytest.param(edited("step-01/decision.json", lambda d: (d["chosen"].update(well="E10"),
                                                            d["decision"]["next"].update(well="E10"))),
                 {"records bound"}, "step-01/decision.json is not the one resolved.json and plan.json name",
                 id="decision.json"),
    pytest.param(main_intake(lambda i: i.update(note="edited")), {"records bound"},
                 "the main intake step-00/intake.json is not the one campaign.json and decision.json name",
                 id="main-intake"),
    pytest.param(edited("step-00/plan.json", lambda p: p.update(note="edited")), {"records bound"},
                 "the main plan step-00/plan.json is not the one", id="main-plan"),
    pytest.param(edited("step-01/resolved.json", lambda r: r["tips"].update(mode="operator")), {"records bound"},
                 "step-01/resolved.json was edited after prepare", id="resolved.json"),
    pytest.param(edited("step-01/plan.json", lambda p: p["followup"].update(tag="fu01-00000000")),
                 {"records bound", "plan"}, "step-01/plan.json carries tag fu01-00000000", id="plan.json")]


def param(name: str, value):
    def edit(doc: dict) -> None:
        for p in doc["data"]["runTimeParameters"]:
            if p["variableName"] == name:
                p["value"] = value
    return edit


def failed_pick(doc: dict) -> None:
    pick = next(c for c in doc["commands"]["data"] if c["commandType"] == "pickUpTip")
    pick.update(status="failed", error={"detail": "no tip was picked up"})


def no_last_dispense(doc: dict) -> None:
    cmds = doc["commands"]["data"]
    cmds.remove(next(c for c in reversed(cmds) if c["commandType"] == "dispense"))


def hand_row(root: pathlib.Path) -> None:
    """A row typed by hand (no schema, seq or at): damage, as the journal reader sees it, never a pull to trust."""
    with open(root / "step-01" / fio.JOURNAL, "a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "pulled", "run_id": RUN, "status": "succeeded", "complete": True}) + "\n")


def second_dispatch(root: pathlib.Path) -> None:
    """Another start_sent of the protocol, never reconciled: an OPEN dispatch."""
    sent = next(r for r in fio.journal_read(root / "step-01")[0] if r["event"] == "start_sent")
    fields = {k: v for k, v in sent.items() if k not in ("schema", "seq", "at", "event")}
    fio.journal_append(root / "step-01", "start_sent", **{**fields, "dispatch_id": sent["dispatch_id"] + "-2"})


DRY = {**PARAMS, "dry_run": True}
BAD_RUNS = [        # one change to a passing real run -> section 2's verdict and exactly the checks that fail
    pytest.param((), "PASS (real)", set(), id="unchanged"),
    pytest.param((repull(lambda d: d["data"].update(status="failed")),), "FAIL", {"status"}, id="status-failed"),
    pytest.param((repull(lambda d: d["data"].update(status="stopped")),), "FAIL", {"status"}, id="status-stopped"),
    pytest.param((repull(failed_pick),), "FAIL", {"failed commands"}, id="failed-pickUpTip"),
    pytest.param((repull(no_last_dispense),), "FAIL", {"pipetting"}, id="dispense-missing"),
    pytest.param((repull(param("lift_mm", 1.5)),), "FAIL", {"parameters"}, id="lift-1.5"),
    pytest.param((repull(param("dry_run", True)),), "FAIL", {"parameters"}, id="dry_run-true"),
    pytest.param((repull(param("dry_run", True)), resent(lpc_parameters=DRY, expected_parameters=DRY)), "FAIL",
                 {"parameters"}, id="dry_run-true-as-journaled"),
    pytest.param((repull(lambda d: d["data"].update(protocolId="proto-other")),), "FAIL", {"protocol"},
                 id="other-protocol-id"),
    pytest.param((repull(lambda d: d["protocol"]["files"][0].update(name="other.py")),), "FAIL", {"protocol"},
                 id="other-protocol-file"),
    pytest.param((resent(protocol_sha256="0" * 64),), "FAIL", {"bytes"}, id="other-bytes-sent"),
    pytest.param((repull(lambda d: d["data"].update(labwareOffsets=d["data"]["labwareOffsets"][:1])),), "FAIL",
                 {"offsets"}, id="offset-missing"),                  # robot start ran with fewer offsets
    pytest.param((repull(lambda d: d["data"].update(labwareOffsets=[])),), "FAIL", {"offsets"}, id="no-offsets"),
    pytest.param((hand_row,), "FAIL", {"journal"}, id="hand-typed-row"),
    pytest.param((second_dispatch,), "OPEN", set(), id="dispatch-open")]


def test_bridge_math(tmp_path):
    root = campaign(tmp_path, fu_reads=False)
    main, fplan = (fio.read_json(root / p) for p in ("step-00/plan.json", "step-01/plan.json"))
    rec = fio.read_json(root / "step-01/decision.json")
    dec, anchors = rec["decision"], fp.bridge_anchors(main, rec, 10.0)
    veh = [w for w, m in main["assay_map"].items() if m.get("kind") == "vehicle"]
    assert anchors == ["A11", "E11"] and veh
    mresp = {w: 24.3 if w in veh else 784.6 if w in anchors else 300.0 for w in main["assay_map"]}
    level = {"vehicle": 22.2, "reference_bridge": 584.4, "condition": 577.6, "donor_only": 1.0}
    fresp = {w: level[m["group"]] for w, m in fplan["assay_map"].items() if m.get("group")}
    b = frep.bridge(main, mresp, dec, fplan, fresp, 10.0)
    assert b["value_IP1_nM"] == pytest.approx(775.4, abs=0.1) and b["anchors"] == anchors and b["reason"] is None
    assert b["window_ratio"] == pytest.approx((584.4 - 22.2) / (784.6 - 24.3))
    assert same(frep.bridge(main, mresp, rec, fplan, fresp, 10.0), b)       # the record or its decision
    for drop, left in ((["A11"], ["E11"]), ([veh[0]], anchors)):     # a suspect well leaves the anchors and V_main
        one = frep.bridge(main, {**mresp, drop[0]: 1e6}, dict(dec, suspect_wells=drop), fplan, fresp, 10.0)
        assert one["anchors"] == left and one["value_IP1_nM"] == pytest.approx(775.4, abs=0.1)
    for d in (dict(dec, suspect_wells=anchors), dict(dec, suspect_wells=["A11"], exclude_wells=["E11"])):
        gone = frep.bridge(main, mresp, d, fplan, fresp, 10.0)
        assert (gone["value_IP1_nM"], gone["reason"], gone["anchors"]) == (None, "no_clean_anchor", [])
    flat = {w: 22.2 if fplan["assay_map"][w]["group"] == "reference_bridge" else v for w, v in fresp.items()}
    assert frep.bridge(main, mresp, dec, fplan, flat, 10.0)["reason"] == "no_window"
    assert frep.bridge(main, mresp, dec, fplan, fresp, 10.0, fu_curve_ok=False)["reason"] == "std_curve_failed"


def test_fixture_report(tmp_path, capsys):
    root = campaign(tmp_path)
    j, txt = frep.write_report(root)
    rep, lines = fio.read_json(j), txt.read_text(encoding="ascii").splitlines()
    assert rep["schema"] == fio.SCHEMAS["report"] and rep["evidence"] == "fixture" and rep["label"] == fio.FIXTURE_NOTE
    assert verdicts(rep) == ("NOT DONE", "NOT RUN", "FIXTURE (no verdict)")      # no engine record, no journal
    assert rep["inputs"]["intake"]["file"] == "step-01/FIXTURE_intake.json"
    qc, lim = rep["qc"], frep.QC_LIMITS
    assert {c["name"] for c in qc["checks"] if c["ok"]} >= set(LIMIT_CHECKS) | {"bridged value", "coverage", "plates",
                                                                                 "records bound"}
    m = qc["metrics"]
    assert max(m["ratio_cv"].values()) <= lim["ratio_cv_max"] and m["z_prime"] >= lim["z_prime_min"]
    assert m["std_ic50_fold"] <= lim["std_ic50_fold_max"] and m["std_neg_frac"] <= lim["std_neg_max_frac"]
    assert qc["bridge"]["anchors"] == ["A11", "E11"] and qc["bridge"]["value_IP1_nM"] > qc["bridge"]["main_vehicle"]
    assert qc["refit"]["kind"] == "repeat" and qc["refit"]["after"]["ec50_uM"] > 0
    assert lines and all(ln.startswith("[FIXTURE] ") for ln in lines)
    for heading in ("1. SOFTWARE REPLAY: NOT DONE", "2. ACTUAL EXECUTION: NOT RUN", "3. QC: FIXTURE (no verdict)"):
        assert f"[FIXTURE] {heading}" in lines
    capsys.readouterr()
    assert frep.main(["--dir", str(root)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == len(lines) and all(ln.startswith("[FIXTURE] ") for ln in out)


def test_free_text_lines_stay_labeled(tmp_path, capsys):
    """A policy's rationale and an engine error with line breaks: every line on the console, in deck.txt and in
    report.txt still starts "[FIXTURE] ", and each finding stays on one line."""
    why = "Series 1 and 2 disagree at column 10.\nRepeat A10 from a fresh preparation."
    root = campaign(tmp_path, policy_cmd=stub({"call": "handling_error", "suspect_wells": ["A10"],
                                               "exclude_wells": ["A10"], "next": {"type": "repeat", "well": "A10"},
                                               "rationale": why, "model": "stub-1"}))
    s1 = root / "step-01"
    engine_record(root)
    eng = fio.read_json(s1 / "engine_check.json")
    eng.update(ok=False, engine={"ok": False, "error": "x = (\nSyntaxError: '(' was never closed\n"})   # as opentrons
    fio.write_replace(s1 / "engine_check.json", eng)
    _, txt = frep.write_report(root)
    for text in (capsys.readouterr().out, (s1 / "deck.txt").read_text(), txt.read_text()):
        assert text and all(ln.startswith("[FIXTURE] ") for ln in text.splitlines()), text
        assert "column 10. / Repeat A10 from a fresh preparation." in text
    assert "x = ( / SyntaxError: '(' was never closed" in txt.read_text()


def test_qc_pass_needs_everything(tmp_path, monkeypatch):
    root = campaign(tmp_path, measured=True)
    engine_record(root)
    real_run(root)
    j, txt = frep.write_report(root)
    rep = fio.read_json(j)
    assert rep["evidence"] == "measured" and rep["label"] is None and "[FIXTURE]" not in txt.read_text()
    assert verdicts(rep) == ("PASS", "PASS (real)", "PASS"), (failed(rep["execution"]), failed(rep["qc"]))
    inp = frep.load_inputs(root)

    def qc(change) -> dict:
        x = copy.deepcopy(inp)
        change(x)
        return frep.qc_section(x, frep.execution_section(x))

    def rows(x, key: str, **kv) -> None:
        for r in x["journal"]["rows"]:
            if key in r:
                r.update(kv)

    fu_data = lambda x: x["intake"]["data"]     # noqa: E731
    for change, verdict, why in (
            (lambda x: rows(x, "robot", robot={**ROBOT, "name": fio.FAKE_MARK, "fake": True}), "FAIL", {"execution"}),
            (lambda x: rows(x, "mode", mode="practice"), "FAIL", {"execution"}),
            (lambda x: fu_data(x)["run_ids"].update(assay="run-other"), "FAIL", {"run id"}),
            (lambda x: fu_data(x)["plan_provenance"].update(sha256="0" * 64), "FAIL", {"plan"}),
            (lambda x: fu_data(x)["physical_plate_ids"].update(standards=MAIN_IDS["standards"]), "FAIL", {"plates"}),
            (lambda x: x["journal"].update(rows=[r for r in x["journal"]["rows"]
                                                 if r["event"] not in ("reconciled", "pulled")]),
             "FAIL", {"execution", "run id"}),
            (lambda x: fu_data(x).update(complete=False), "FAIL",
             {"coverage", *LIMIT_CHECKS, "bridged value", "bridge in range", "condition vs reference bridge"}),
            (lambda x: x.update(resolved=None), "FAIL", {"records bound", "execution"}),
            (lambda x: x.update(intake=None), "NO DATA", set())):
        sec = qc(change)
        assert sec["verdict"] == verdict and failed(sec) == why, (verdict, why, failed(sec))
    sec = qc(lambda x: x["decision"]["data"]["decision"].update(suspect_wells=["A11", "E11"]))    # both anchors
    assert (sec["verdict"], failed(sec), sec["bridge"]["value_IP1_nM"], sec["bridge"]["reason"]) == (
        "FAIL", {"bridged value", "window vs main"}, None, "no_clean_anchor")
    assert next(c["detail"] for c in sec["checks"] if c["name"] == "bridged value") == "none (no_clean_anchor)"
    assert qc(lambda x: None)["verdict"] == "PASS"
    monkeypatch.setitem(frep.QC_LIMITS, "z_prime_min", 0.99)                # a metric outside its limit
    sec = qc(lambda x: None)
    assert sec["verdict"] == "FAIL" and failed(sec) == {"Z' (ratio, vehicle vs reference bridge)"}


@pytest.fixture(scope="module")
def real_campaign(tmp_path_factory) -> pathlib.Path:
    """Test 3's measured campaign with its reconciled, started real run and pulled log: built once, copied per case."""
    root = campaign(tmp_path_factory.mktemp("real"), measured=True)
    engine_record(root)
    real_run(root)
    return root


@pytest.mark.parametrize("changes, verdict, why", BAD_RUNS)
def test_execution_fail_conditions(real_campaign, tmp_path, changes, verdict, why):
    """each FAIL condition alone (status, failed commands, pipetting count, parameters and
    dry_run in a real run, protocol, bytes) and an open dispatch; QC is PASS only while section 2 is PASS (real)."""
    root = tmp_path / "campaign"
    shutil.copytree(real_campaign, root)
    for change in changes:
        change(root)
    rep = frep.build_report(root)
    ex, qc = rep["execution"], rep["qc"]
    assert (ex["verdict"], failed(ex)) == (verdict, why), [c for c in ex["checks"] if not c["ok"]]
    passing = verdict == "PASS (real)"
    assert (qc["verdict"], "execution" in failed(qc)) == (("PASS", False) if passing else ("FAIL", True))


@pytest.fixture(scope="module")
def checked_campaign(tmp_path_factory) -> pathlib.Path:
    """A FIXTURE campaign through prepare with an ok engine record (software replay PASS): built once, copied."""
    root = campaign(tmp_path_factory.mktemp("checked"), fu_reads=False)
    engine_record(root)
    return root


@pytest.mark.parametrize("change, why, said", SW_EDITS)
def test_software_replay_single_changes(checked_campaign, tmp_path, change, why, said):
    """Section 1 binding by binding: one record changed after check fails the check that binds it, and
    the resolved check recomputes the tag (tag_of), the protocol names (names_ok) and plan.json's tag."""
    root = tmp_path / "campaign"
    shutil.copytree(checked_campaign, root)
    assert frep.software_section(frep.load_inputs(root))["verdict"] == "PASS"
    change(root)
    sw = frep.build_report(root)["software_replay"]
    assert (sw["verdict"], failed(sw)) == ("FAIL", why), [c for c in sw["checks"] if not c["ok"]]
    assert any(said in c["detail"] for c in sw["checks"] if c["ok"] is False), said


@pytest.mark.parametrize("change, why, said", QC_EDITS)
def test_qc_needs_bound_records(real_campaign, tmp_path, change, why, said):
    """QC PASS needs every record it reads bound to the others; a failure names the record, and the other 2
    sections keep their own verdicts."""
    root = tmp_path / "campaign"
    shutil.copytree(real_campaign, root)
    change(root)
    rep = frep.build_report(root)
    qc = rep["qc"]
    assert (qc["verdict"], failed(qc)) == ("FAIL", why), [c for c in qc["checks"] if not c["ok"]]
    assert said in next(c["detail"] for c in qc["checks"] if c["name"] == "records bound")
    assert verdicts(rep)[:2] == ("FAIL", "PASS (real)")


def test_fixture_followup_reads_label_a_measured_campaign(real_campaign, tmp_path):
    """FIXTURE follow-up reads in a measured campaign make the report FIXTURE: no QC verdict,
    and every report.txt line starts "[FIXTURE] ", even beside a real run's PASS."""
    root = tmp_path / "campaign"
    shutil.copytree(real_campaign, root)
    s1 = root / "step-01"
    (s1 / "intake.json").unlink()
    fu.make_fixture(s1 / "plan.json", s1, 11, cells_scale=0.8)
    j, txt = frep.write_report(root)
    rep, lines = fio.read_json(j), txt.read_text(encoding="ascii").splitlines()
    assert (rep["evidence"], rep["label"], rep["inputs"]["intake"]["file"]) == (
        "fixture", fio.FIXTURE_NOTE, "step-01/FIXTURE_intake.json")
    assert verdicts(rep) == ("PASS", "PASS (real)", "FIXTURE (no verdict)")
    assert lines and all(ln.startswith("[FIXTURE] ") for ln in lines)


def test_sections_are_separate(tmp_path):
    root = campaign(tmp_path)
    s1 = root / "step-01"
    engine_record(root)
    (s1 / fio.JOURNAL).write_bytes(b"")                                     # an empty journal
    assert verdicts(frep.build_report(root)) == ("PASS", "NOT RUN", "FIXTURE (no verdict)")
    proto = s1 / fio.read_json(s1 / "resolved.json")["protocol_file"]
    proto.write_text(proto.read_text() + "# edited after its engine check\n")
    rep = frep.build_report(root)
    assert verdicts(rep) == ("FAIL", "NOT RUN", "FIXTURE (no verdict)")
    assert failed(rep["software_replay"]) == {"protocol"}


def test_refit_mirrors_apply_decision(tmp_path):
    for fault, kind in (("A10", "repeat"), (None, "new_concentration")):
        root = campaign(tmp_path / kind, fault=fault, fu_reads=False)
        main = fio.read_json(root / "step-00/plan.json")
        resp = analyze.responses(main, fio.reads_of(fio.read_json(root / "step-00/FIXTURE_intake.json")))[0]
        rec = fio.read_json(root / "step-01/decision.json")
        ch, d, ref, y = rec["chosen"], rec["decision"], main["target"]["reference"], 512.5
        assert ch["kind"] == kind
        if kind == "repeat":
            want = analyze.summarize(main, {**resp, ch["well"]: y}, exclude=set(d["exclude_wells"]) - {ch["well"]})
        else:
            want = analyze.summarize(main, resp, exclude=set(d["exclude_wells"]),
                                     extra_by_compound={ref: [(ch["final_uM"], y)]})
        r = frep.refit(main, resp, d, ch, y)
        assert same(r["after"], want["fits"][ref]) and same(r["before"], analyze.summarize(main, resp)["fits"][ref])
        assert not same(r["after"], r["before"]) and frep.refit(main, resp, rec, ch, None)["after"] is None


def test_label_conflict(tmp_path, capsys):
    root = campaign(tmp_path, fu_reads=False)
    s1 = root / "step-01"
    fx = fu.make_fixture(s1 / "plan.json", tmp_path / "fu-fixture", 11)
    (s1 / "intake.json").write_bytes(pathlib.Path(fx["intake"]).read_bytes())     # FIXTURE reads named measured
    with pytest.raises(fio.Refusal) as e:
        frep.write_report(root)
    assert e.value.code == "intake_label_conflict" and not (s1 / "report.json").exists()
    assert frep.main(["--dir", str(root)]) == 2 and "REFUSED [intake_label_conflict]" in capsys.readouterr().out
    (s1 / "intake.json").unlink()                                           # the reverse: plain reads named FIXTURE_
    measured_intake(s1 / "plan.json", tmp_path / "fu", 11, FU_IDS, RUN, s1 / "FIXTURE_intake.json")
    with pytest.raises(fio.Refusal) as e:
        frep.load_inputs(root)
    assert e.value.code == "intake_label_conflict"


# ------------------------------------------------------------------
@pytest.mark.parametrize("cells, seeds", [((8.0, 5.0), (7, 11)), ((12.0, 12.0), (12, 1012))], ids=["c6", "12x"])
def test_bridge_groups_must_sit_on_their_standard_curve(tmp_path, cells, seeds):
    """the bridge reads nM off each plate's own standard curve; a bridge group outside IC5..IC95 of its
    plate's curve, or a clipped well, gives no bridged value (out_of_range) and QC FAIL, where QC used to PASS. The
    demo levels stay inside (test_qc_pass_needs_everything)."""
    root = campaign(tmp_path, measured=True, cells=cells, seeds=seeds)
    engine_record(root)
    real_run(root)
    rep = frep.build_report(root)
    qc, b = rep["qc"], rep["qc"]["bridge"]
    assert qc["verdict"] == "FAIL" and {"bridge in range", "bridged value"} <= failed(qc), failed(qc)
    assert (b["value_IP1_nM"], b["reason"], qc["refit"]["after"]) == (None, "out_of_range", None)
    detail = next(c["detail"] for c in qc["checks"] if c["name"] == "bridge in range")
    assert "outside or clipped: " in detail and verdicts(rep)[:2] == ("PASS", "PASS (real)"), detail


def test_bridge_range_inside_at_the_demo_levels(real_campaign):
    """at the demo levels each plate's bridge groups sit inside its curve's IC5..IC95."""
    qc = frep.build_report(real_campaign)["qc"]
    b, rng = qc["bridge"], qc["bridge"]["range"]
    assert qc["verdict"] == "PASS" and rng["main"]["out"] == rng["followup"]["out"] == []
    assert rng["main"]["ic5_nM"] < b["main_vehicle"] < b["main_reference"] < rng["main"]["ic95_nM"]


def test_potency_caveat_off_the_plateau(tmp_path, real_campaign):
    """a condition off the curve's plateau ((F - V_fu) / (R_fu - V_fu) below 0.9) bridges only if the
    follow-up cells keep the main plate's potency, which this plate does not check: the bridge and refit lines say so,
    and report.json carries potency_checked false. A plateau repeat carries no such note."""
    root = campaign(tmp_path, fault=None, measured=True)
    engine_record(root)
    real_run(root)
    j, txt = frep.write_report(root)
    b = fio.read_json(j)["qc"]["bridge"]
    shift = b["potency_shift_IP1_nM"]       # hill x g(1 - g) x ln 1.4 x (R_main - V_main)
    caveat = ("; assumes the follow-up cells have the main plate's potency; not checked on this plate (a 1.4-fold "
              f"potency change between days moves this value about {shift:.0f} IP1 nM, "
              f"{100 * shift / b['value_IP1_nM']:.0f} percent)")
    noted = [ln.split()[0] for ln in txt.read_text().splitlines() if caveat in ln]
    assert noted == ["bridge", "refit"], noted
    assert 0.13 < shift / b["value_IP1_nM"] < 0.17 and 0.45 < b["fraction_of_window"] < 0.55     # about 15 percent
    assert b["fraction_of_window"] < frep.PLATEAU and b["potency_checked"] is False and b["value_IP1_nM"] is not None
    plateau = frep.build_report(real_campaign)["qc"]
    assert plateau["bridge"]["fraction_of_window"] >= frep.PLATEAU and plateau["bridge"]["potency_checked"] is False
    assert not any(frep._POTENCY in f for f in plateau["findings"])


def test_bridged_value_carries_an_interval(real_campaign):
    """the bridged value has an interval from the wells' spread (about 95 percent, first order); with
    one clean anchor left (a suspect anchor), the line says so."""
    inp = frep.load_inputs(real_campaign)
    sec = frep.qc_section(inp, frep.execution_section(inp))
    line = next(f for f in sec["findings"] if f.startswith("bridge "))
    assert ", about 95 percent from the wells' spread) (anchors A11, E11: " in line, line
    b, ci = sec["bridge"], sec["bridge"]["interval"]
    assert ci["anchors"] == 2 and 0.02 < ci["half_width_IP1_nM"] / b["value_IP1_nM"] < 0.2, ci
    assert f" IP1 nM on the main plate's scale (+-{ci['half_width_IP1_nM']:.1f}, about 95 percent from the wells' " \
           "spread) (anchors A11, E11: " in line, line
    x = copy.deepcopy(inp)
    x["decision"]["data"]["decision"].update(suspect_wells=["A11"])
    one = frep.qc_section(x, frep.execution_section(x))
    assert one["bridge"]["anchors"] == ["E11"] and one["bridge"]["interval"]["anchors"] == 1
    assert ", 1 anchor: its spread taken from the follow-up reference bridge) (anchors E11: " in next(
        f for f in one["findings"] if f.startswith("bridge "))


def swapped_after_run(root: pathlib.Path) -> None:
    """plan.json edited after the run (the reference bridge and condition groups swapped), its engine record made
    again and the intake made again from it: every record names the edited plan, the run's start_sent excepted."""
    def swap(plan: dict) -> None:
        for m in plan["assay_map"].values():
            m["group"] = {"reference_bridge": "condition", "condition": "reference_bridge"}.get(m.get("group"),
                                                                                                m.get("group"))
    s1 = root / "step-01"
    edited("step-01/plan.json", swap)(root)
    engine_record(root)
    (s1 / "intake.json").unlink()
    measured_intake(s1 / "plan.json", root.parent / "fu-again", 11, FU_IDS, RUN, s1 / "intake.json", cells_scale=0.8)


def test_plan_json_edited_after_the_run(real_campaign, tmp_path):
    """the plan the robot ran is the plan.json of the first upload (sha256 in upload_sent and
    start_sent). Edited after the run, checked and read again, section 1 fails its frozen check and QC its records
    bound, where both used to PASS."""
    root = tmp_path / "campaign"
    shutil.copytree(real_campaign, root)
    swapped_after_run(root)
    rep = frep.build_report(root)
    sw, qc = rep["software_replay"], rep["qc"]
    assert (sw["verdict"], failed(sw)) == ("FAIL", {"frozen"}), [c for c in sw["checks"] if not c["ok"]]
    assert "NOT the bytes of this step's first upload: plan.json " in next(
        c["detail"] for c in sw["checks"] if c["name"] == "frozen")
    assert (qc["verdict"], failed(qc)) == ("FAIL", {"records bound"}), [c for c in qc["checks"] if not c["ok"]]
    assert "is not the plan the run's start_sent recorded" in next(
        c["detail"] for c in qc["checks"] if c["name"] == "records bound")


def test_no_data_and_practice_run_hints(real_campaign, tmp_path):
    """QC NO DATA says how the intake is made (the real run's reads with its run id, or FIXTURE
    reads); an intake made with a reconciled practice run's id says to make it again from the real run's reads."""
    inp = frep.load_inputs(real_campaign)
    x = copy.deepcopy(inp)
    x["intake"] = None
    sec = frep.qc_section(x, frep.execution_section(x))
    assert (sec["verdict"], sec["findings"]) == ("NO DATA", [
        "no follow-up reader intake: read both NEW plates of the real run, then python -m flexbench.reader_packet "
        f"--plan step-01/plan.json ... --run-id {RUN} --out step-01/intake.json"])
    x = copy.deepcopy(inp)
    x["journal"]["rows"].append({"event": "reconciled", "dispatch_id": "d-practice", "run_id": "run-practice-1",
                                 "mode": "practice", "status": "succeeded", "started_at": T[0]})
    x["intake"]["data"]["run_ids"].update(assay="run-practice-1")
    sec = frep.qc_section(x, frep.execution_section(x))
    assert next(c["detail"] for c in sec["checks"] if c["name"] == "run id") == (
        f"intake run run-practice-1 vs reconciled run {RUN}; run-practice-1 is the reconciled PRACTICE run: move "
        f"step-01/intake.json aside and make it again from the real run's reads with --run-id {RUN}")
    fx = frep.build_report(campaign(tmp_path, fu_reads=False))["qc"]
    assert (fx["verdict"], fx["findings"]) == ("NO DATA", [
        "no follow-up reader intake: FIXTURE reads become step-01/FIXTURE_intake.json (python -m flexbench.followup "
        "fixture --plan step-01/plan.json --out step-01 --seed <n>)"])


# ------------------------------------------------------------------
def test_vehicle_wells_at_zero_do_not_fail_a_sound_main_plate(tmp_path):
    """a main plate at 0.5x cells has a basal vehicle near its curve's top, so 2 of its 68 vehicle
    wells invert to 0 IP1 while the group mean (13.3) sits inside IC5..IC95 (8.0-1576.6): the vehicle groups fail only
    above 10 percent of their wells at 0 (an anchor, the reference bridge or the condition still fails on one). QC
    PASS with a window, where an earlier version failed 'bridge in range' and left the window unmeasured."""
    root = campaign(tmp_path, measured=True, cells=(0.5, 0.8), seeds=(10, 11))
    engine_record(root)
    real_run(root)
    qc = frep.build_report(root)["qc"]
    b, main = qc["bridge"], qc["bridge"]["range"]["main"]
    assert qc["verdict"] == "PASS" and main["out"] == [] and b["value_IP1_nM"] is not None, failed(qc)
    assert main["ic5_nM"] < b["main_vehicle"] < main["ic95_nM"] and 0.5 < b["window_ratio"] < 2.0
    curve = {"ic50_nM": 100.0, "hill": 1.0}
    assert frep._span(curve, {"main vehicle": [0.0] * 2 + [20.0] * 66}, ("main vehicle",))["out"] == []
    assert frep._span(curve, {"main vehicle": [0.0] * 8 + [20.0] * 60}, ("main vehicle",))["out"] == [
        "main vehicle 17.6 (8 clipped)"]                               # 8 of 68: over 10 percent
    assert frep._span(curve, {"main anchors": [0.0, 400.0]}, ("main vehicle",))["out"] == ["main anchors 200.0 (1 "
                                                                                         "clipped)"]


def test_condition_above_its_reference_bridge_fails_qc(tmp_path):
    """tubes R and F swapped at the deck: on a mid-curve condition the condition reads about twice
    its reference bridge's window and the bridged value would be several times the truth. QC FAILs 'condition vs
    reference bridge' (above 1 + max(0.05, 3 SE)) and names the likely causes, where it used to PASS; unswapped, the
    same plate passes it. The bridge line says the value assumes tube F's concentration."""
    swap = {f"{a}3": f"{b}3" for a, b in zip("ABCDEFGH", "EFGHABCD")}
    qcs = {}
    for name, sw in (("sound", None), ("swapped", swap)):
        root = campaign(tmp_path / name, fault=None, measured=True, fu_reads=False)
        s1 = root / "step-01"
        measured_intake(s1 / "plan.json", tmp_path / name / "fu", 11, FU_IDS, RUN, s1 / "intake.json", swap=sw,
                        cells_scale=1.6)        # the swapped window stays inside 'window vs main' (0.73)
        engine_record(root)
        real_run(root)
        qcs[name] = frep.build_report(root)["qc"]
    sound, bad = qcs["sound"], qcs["swapped"]
    assert sound["verdict"] == "PASS" and 0.4 < sound["bridge"]["fraction_of_window"] < 0.6
    assert any(f.endswith("; the value assumes tube F's concentration, which no well on the plate checks")
               for f in sound["findings"] if f.startswith("bridge "))
    g, se = bad["bridge"]["fraction_of_window"], bad["bridge"]["fraction_se"]
    assert bad["verdict"] == "FAIL" and failed(bad) == {"condition vs reference bridge"} and g > 1.5 and se < 0.1, \
        failed(bad)
    detail = next(c["detail"] for c in bad["checks"] if c["name"] == "condition vs reference bridge")
    assert detail.endswith("tubes R and F swapped, tube R diluted or missing, or the reference not at plateau on this "
                           "plate"), detail


def test_interval_takes_a_t_quantile(real_campaign):
    """the interval uses a Welch-Satterthwaite t quantile, not 1.96: small groups (2 anchors, 4
    bridge and 4 condition wells) give a few degrees of freedom, so 'about 95 percent' holds in simulation."""
    from scipy import stats
    inp = frep.load_inputs(real_campaign)
    ci = frep.qc_section(inp, frep.execution_section(inp))["bridge"]["interval"]
    assert 2.0 < ci["df"] < 40 and ci["t"] == pytest.approx(stats.t.ppf(0.975, ci["df"])) and ci["t"] > 1.96


def test_potency_caveat_follows_the_computed_shift(real_campaign, monkeypatch):
    """the caveat comes from the computed shift, hill x g(1 - g) x ln 1.4 x (R_main - V_main), when
    it is over 5 percent of the value, not from g under 0.9: at g 0.895 on this plate (hill about 1.35) the shift is
    under 5 percent, so no caveat, where an earlier version printed its fixed 'about 15 percent'."""
    real = frep.bridge

    def at(*a, **kw):
        b = real(*a, **kw)
        y = b["main_vehicle"] + 0.895 * (b["main_reference"] - b["main_vehicle"])
        return {**b, "fraction_of_window": 0.895, "value_IP1_nM": y}

    monkeypatch.setattr(frep, "bridge", at)
    inp = frep.load_inputs(real_campaign)
    sec = frep.qc_section(inp, frep.execution_section(inp))
    b = sec["bridge"]
    assert 0.04 < b["potency_shift_IP1_nM"] / b["value_IP1_nM"] < 0.05 and b["fraction_of_window"] < 0.9
    assert not any(frep._POTENCY in f for f in sec["findings"]) and sec["verdict"] == "PASS"


def test_execution_fails_a_run_outside_dispatch_and_an_unnamed_run(real_campaign, tmp_path):
    """Failing closed: a started run of the protocol that a journaled look saw and
    no dispatch made (Run again on the real deck) is never recorded: it is named, and it FAILs 'played once'. A
    confirmed run the dispatch's records do not name FAILs the dispatch check."""
    root = tmp_path / "two"
    shutil.copytree(real_campaign, root)
    s1 = root / "step-01"
    last = next(r for r in reversed(fio.journal_read(s1)[0]) if r["event"] == "pulled")
    fio.journal_append(s1, "pulled", run_id=RUN, file=last["file"], sha256=last["sha256"], status="succeeded",
                       complete=True, runs_listed=[RUN, "run-x"],
                       step_runs=[{"id": "run-x", "protocol_id": PID, "status": "succeeded", "started_at": T[3]}])
    ex = frep.build_report(root)["execution"]
    detail = next(c["detail"] for c in ex["checks"] if c["name"] == "played once")
    assert ex["verdict"] == "FAIL" and failed(ex) == {"played once"} and "run run-x of this protocol also" in detail
    assert any(f.startswith("outside    run run-x of this protocol started outside followup_run dispatch")
               for f in ex["findings"])
    root = campaign(tmp_path / "dispatch", measured=True)
    engine_record(root)
    real_run(root, seen={"made_by_robot_start": False})
    ex = frep.build_report(root)["execution"]
    assert ex["verdict"] == "FAIL" and failed(ex) == {"dispatch"}, failed(ex)
    assert "records do not name run" in next(c["detail"] for c in ex["checks"] if c["name"] == "dispatch")
