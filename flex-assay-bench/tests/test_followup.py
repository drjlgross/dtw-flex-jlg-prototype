"""The follow-up's plan-side commands (flexbench.followup), and check.

Offline and robot-free: FIXTURE campaigns from the simulator, the builtin policies and stub policy commands that
print one fixed answer. The slow test runs the Opentrons engine through check.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import pathlib
import shlex
import sys
import threading

import pytest

from flexbench import bench, cases, reader_packet
from flexbench import followup as fu
from flexbench import followup_io as fio
from flexbench.decision_prompt import SCHEMA_TEXT, SYSTEM_PROMPT, assert_no_hidden, hidden_keys
from flexbench.design import Compound, Config, build

WHY = "series disagree at columns [10]"
STARTS = {"t50": ("A2", 5), "t200": ("C1", 2), "t1000": ("C3", 2)}


def plan_file(folder: pathlib.Path, reference_only: bool = True) -> pathlib.Path:
    """The reference-only IP-One 96-well plan as an archived plan file (or the default ip1 plan)."""
    path = folder / ("plan_ref_only_ip1_96.json" if reference_only else "plan_default_ip1_96.json")
    if not path.exists():
        compounds = [Compound("carbachol", "reference", 10.0, 10.0)] if reference_only else []
        plan = build(Config(assay="ip1", fmt="96", pipette="p1000", compounds=compounds))
        path.write_text(json.dumps(plan, indent=1) + "\n")
    return path


def pulled_log(main: dict, run_id: str) -> dict:
    """A robot.pull_run document of a finished main run: one succeeded pickUpTip per tip column, rack by rack."""
    slots: dict = {}
    for r in main["tip_racks"]:
        slots.setdefault(r["tips"], []).append(r["slot"])
    picks = [{"id": f"pick-{t}-{k}", "commandType": "pickUpTip", "status": "succeeded",
              "params": {"labwareId": f"lw-{slots[t][k // 12]}", "wellName": f"A{k % 12 + 1}"}}
             for t, n in main["tip_columns"].items() for k in range(n)]
    labware = [{"id": f"lw-{r['slot']}", "loadName": r["load_name"], "location": {"slotName": r["slot"]}}
               for r in main["tip_racks"]]
    return {"data": {"id": run_id, "status": "succeeded", "labware": labware}, "commands": {"data": picks},
            "pulled": {"complete": True}}


def campaign(tmp_path: pathlib.Path, fault: str | None = "A10", name: str = "camp", log: bool = False) -> pathlib.Path:
    """The test campaign: the main plan file, make_fixture(seed 7, fault A10), then init with purpose demo (with
    log, also the main run's pulled log)."""
    plan, main_log = plan_file(tmp_path), None
    fx = fu.make_fixture(plan, tmp_path / f"{name}-fixture", 7, fault_well=fault)
    if log:
        main_log = tmp_path / f"{name}-run.json"
        run_id = fio.read_json(fx["intake"])["run_ids"]["assay"]
        main_log.write_text(json.dumps(pulled_log(fio.read_json(plan), run_id)))
    fu.init(tmp_path / name, plan, fx["intake"], "demo", main_log=main_log)
    return tmp_path / name


def refusal(call, *args, **kw) -> str:
    with pytest.raises(fio.Refusal) as e:
        call(*args, **kw)
    assert e.value.msg.endswith("Nothing was sent to the robot.")
    return e.value.code


def stub(reply) -> str:
    """A policy command that prints one fixed reply on stdout."""
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(f'print({json.dumps(json.dumps(reply))})')}"


def answer(**nxt) -> dict:
    return {"call": "genuine", "suspect_wells": [], "exclude_wells": [], "next": nxt, "rationale": "stub",
            "model": "stub-1"}


def files(folder: pathlib.Path) -> dict:
    return {p.name: p.read_bytes() for p in folder.iterdir() if p.name != fio.JOURNAL}


def test_packet_matches_bench_packets(tmp_path):
    root = campaign(tmp_path)
    packet, inputs = fu.decision_packet(root)
    theirs = cases.make_case(build(Config(assay="ip1")), "clean", 1)["packet"]
    assert (fu.QUESTION, fu.LAYOUT, fu.ANSWER_FORMAT) == (theirs["question"], theirs["layout"], theirs["answer_format"])
    assert list(packet) == [k for k in theirs if k != "case_id"]
    assert_no_hidden(packet)
    assert (packet["focal_compound"], packet["reference_compound"], packet["robot_log"]) == ("carbachol",) * 2 + ([],)
    assert packet["camera_volume_uL"] == {"assay": {}, "dilution": {}}
    assert len(packet["expected_volume_uL"]["assay"]) == len(packet["expected_volume_uL"]["dilution"]) == 96
    main = fio.read_json(root / "step-00/plan.json")
    assert packet["plate_map"] == main["assay_map"]
    reads = fio.reads_of(fio.read_json(root / "step-00/FIXTURE_intake.json"))
    assert packet["reader_export_csv"] == cases.reader_csv(main, reads)     # its "# SIMULATED" header is right
    assert packet["derived"]["response_units"] == "IP1 nM" and packet["derived"]["fits"]["carbachol"]["ok"]
    for k, f in (("plan", "step-00/plan.json"), ("intake", "step-00/FIXTURE_intake.json")):
        assert inputs[k]["file"] == f and inputs[k]["sha256"] == fio.sha256_file(root / f)


def test_init_refusals(tmp_path):
    plan, default = plan_file(tmp_path), plan_file(tmp_path, reference_only=False)
    fx, other = fu.make_fixture(plan, tmp_path / "fx", 7), fu.make_fixture(default, tmp_path / "other", 7)
    assert refusal(fu.init, tmp_path / "a", default, other["intake"], "demo") == "not_reference_only"
    assert refusal(fu.init, tmp_path / "b", plan, other["intake"], "demo") == "intake_plan_mismatch"
    ids = fio.read_json(fx["manifest"])["physical_plate_ids"]
    regenerated = reader_packet.packet(Config(assay="ip1", fmt="96", pipette="p1000"), [fx["csv"]],
                                       assay_plate_id=ids["assay"], standards_plate_id=ids["standards"],
                                       run_id="FIXTURE-RUN-1")     # what --assay ip1 makes
    (tmp_path / "regenerated.json").write_text(json.dumps(regenerated))
    assert refusal(fu.init, tmp_path / "c", plan, tmp_path / "regenerated.json", "demo") == "intake_not_archived"
    (tmp_path / "partial.json").write_text(json.dumps({**fio.read_json(fx["intake"]), "complete": False}))
    assert refusal(fu.init, tmp_path / "d", plan, tmp_path / "partial.json", "demo") == "intake_incomplete"
    (tmp_path / "log.json").write_text(json.dumps({"data": {"id": "run-of-another-plate"}}))
    assert refusal(fu.init, tmp_path / "e", plan, fx["intake"], "demo", main_log=tmp_path / "log.json") == (
        "main_log_mismatch")
    assert not any((tmp_path / d).exists() for d in "abcde")
    camp = fu.init(tmp_path / "f", plan, fx["intake"], "demo")
    assert (tmp_path / "f/step-00/plan.json").read_bytes() == plan.read_bytes()
    assert camp == fio.load_campaign(tmp_path / "f") and camp["main"]["intake"]["evidence"] == "fixture"
    assert camp["main"]["intake"]["sha256"] == fio.sha256_file(tmp_path / "f/step-00/FIXTURE_intake.json")
    assert refusal(fu.init, tmp_path / "f", plan, fx["intake"], "demo") == "exists"


def test_fixture_labels(tmp_path):
    plan = plan_file(tmp_path)
    fx = fu.make_fixture(plan, tmp_path / "fx", 7, fault_well="a10")
    with open(fx["csv"], newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 128 and {r["label"] for r in rows} == {fio.FIXTURE_NOTE}
    assert all(r["plate_id"].startswith(("FIXTURE-ASSAY-", "FIXTURE-STD-")) for r in rows)
    assert not pathlib.Path(fx["csv"]).read_text().startswith("#")
    man = fio.read_json(fx["manifest"])
    assert man["csv"] == {"file": pathlib.Path(fx["csv"]).name, "sha256": fio.sha256_file(fx["csv"])}
    assert man["faults"] == [{"type": "missed_transfer", "group": "g024", "transfer": 0, "channel": 0, "well": "A10"}]
    assert (man["seed"], man["cells_scale"], man["simulated_pharmacology"]) == (7, 1.0,
                                                                                {"carbachol": fu.SIM_PHARMACOLOGY})
    assert hidden_keys(man) == [] and man["plan"]["sha256"] == fio.sha256_file(plan)
    intake = fio.read_json(fx["intake"])
    assert intake["complete"] and intake["planned_well_counts"]["recorded"] == intake["expected_wells"] == 128
    assert fio.evidence_of(intake) == "fixture" and intake["run_ids"] == {"assay": man["run_id"]}
    before = files(tmp_path / "fx")
    assert refusal(fu.make_fixture, plan, tmp_path / "fx", 7, fault_well="A10") == "exists"
    assert files(tmp_path / "fx") == before
    for kw in ({"fault_well": "B5"}, {"fault_well": "A1"}, {"run_id": "RUN-1"}, {"cells_scale": 0.0}):
        assert refusal(fu.make_fixture, plan, tmp_path / "bad", 7, **kw) == "fixture_bad"
    assert not (tmp_path / "bad").exists()


def test_decide_fault_records_repeat_and_why(tmp_path):
    root = campaign(tmp_path)
    rec, s1 = fu.decide(root), root / "step-01"
    assert rec == fio.read_json(s1 / "decision.json") and rec["schema"] == fio.SCHEMAS["decision"]
    assert rec["decision"]["call"] == "handling_error" and rec["decision"]["next"] == {"type": "repeat", "well": "A10"}
    assert rec["chosen"]["why"] == WHY
    assert rec["chosen"]["final_uM"] == fio.read_json(root / "step-00/plan.json")["assay_map"]["A10"]["final_uM"]
    assert (rec["evidence"], rec["label"], rec["buildable"], rec["refusal"], rec["prompt_sha256"]) == (
        "fixture", fio.FIXTURE_NOTE, True, None, None)
    for k, f in (("plan", "step-00/plan.json"), ("intake", "step-00/FIXTURE_intake.json")):
        assert rec["inputs"][k]["file"] == f and rec["inputs"][k]["sha256"] == fio.sha256_file(root / f)
    packet = fio.read_json(s1 / "packet.json")
    assert rec["packet"] == {"file": "step-01/packet.json", "sha256": fio.sha256_file(s1 / "packet.json"),
                             "packet_sha": bench.packet_sha(packet)}
    assert packet == fu.decision_packet(root)[0]
    assert rec["policy"] == {"name": "baseline", "kind": "builtin", "version": bench.BUILTIN["baseline"]["version"],
                             "cmd": None}
    assert refusal(fu.decide, root, policy="naive") == "exists"


def test_decide_clean_new_concentration(tmp_path):
    rec = fu.decide(campaign(tmp_path, fault=None))
    assert rec["decision"]["call"] == "genuine" and rec["buildable"]
    assert (rec["chosen"]["kind"], rec["chosen"]["final_uM"]) == ("new_concentration", 0.0507)
    # The asked value is the baseline's fitted EC50, so its last digits depend on the platform's maths library
    # (0.05070584739 on macOS, 0.05070584720 on Linux). The plan uses the snapped value above, which does not move.
    assert rec["chosen"]["final_uM_asked"] == pytest.approx(0.0507058473, rel=1e-6)


def test_policy_rules(tmp_path):
    plan = plan_file(tmp_path)
    fx = fu.make_fixture(plan, tmp_path / "fx", 7, fault_well="A10")
    ids = {k: v.replace("FIXTURE-", "PLATE-") for k, v in fio.read_json(fx["manifest"])["physical_plate_ids"].items()}
    (tmp_path / "reads.csv").write_text(pathlib.Path(fx["csv"]).read_text().replace("FIXTURE-", "PLATE-")
                                        .replace(fio.FIXTURE_NOTE, "plate reader export"))
    intake = reader_packet.packet(plan, [tmp_path / "reads.csv"], assay_plate_id=ids["assay"],
                                  standards_plate_id=ids["standards"], run_id="run-0001")
    (tmp_path / "intake.json").write_text(json.dumps(intake))
    root = tmp_path / "measured"
    assert fu.init(root, plan, tmp_path / "intake.json", "experiment")["main"]["intake"]["evidence"] == "measured"
    assert (root / "step-00/intake.json").exists() and not (root / "step-00/FIXTURE_intake.json").exists()
    assert fu.decision_packet(root)[0]["reader_export_csv"].startswith("# MEASURED reader export (intake ")
    cmd = stub(answer(type="new_concentration", final_uM=0.1))
    assert refusal(fu.decide, root, policy_cmd=cmd) == "policy_simulated_only"
    assert not (root / "step-01").exists()
    measured = fu.decide(root)
    assert (measured["evidence"], measured["label"], measured["chosen"]["well"]) == ("measured", None, "A10")
    rec = fu.decide(campaign(tmp_path), policy_cmd=cmd)
    assert rec["policy"] == {"name": "external", "kind": "external", "version": "stub-1", "cmd": cmd}
    assert rec["prompt_sha256"] == hashlib.sha256((SYSTEM_PROMPT + SCHEMA_TEXT).encode()).hexdigest()
    assert (rec["chosen"]["final_uM"], rec["buildable"], rec["evidence"]) == (0.1, True, "fixture")


def test_prepare_regenerates_until_upload_then_freezes(tmp_path):
    root = campaign(tmp_path, log=True)
    fu.decide(root)
    s1 = root / "step-01"
    first = fu.prepare(root, tips="plan")
    assert first["tips"]["tip_start"] == {"t50": 4, "t200": 1, "t1000": 1} and (s1 / first["protocol_file"]).exists()
    second = fu.prepare(root)       # fresh racks, the default
    assert second["tag"] != first["tag"] and not (s1 / first["protocol_file"]).exists()
    assert fio.read_json(s1 / "resolved.json") == second and fio.read_json(s1 / "plan.json")["followup"]["tag"] == (
        second["tag"])
    assert all(second["tag"] in (s1 / f).read_text() for f in ("deck.txt", second["protocol_file"]))
    sha12 = fio.sha256_file(s1 / second["protocol_file"])[:12]      # the code of the bytes written
    assert f"--operator-ok {sha12} --note " in (s1 / "deck.txt").read_text()
    named = fu.prepare(root, tips="operator", starts=STARTS)
    assert named["tips"]["racks"] == first["tips"]["racks"] and named["tips"]["observed"]
    assert named["tag"] not in (first["tag"], second["tag"])
    assert refusal(fu.prepare, root, tips="fresh", starts=STARTS) == "tips_bad_start"
    run_id = fio.read_json(root / "step-00/FIXTURE_intake.json")["run_ids"]["assay"]
    log = {"file": f"step-00/runs/{run_id}.json", "run_id": run_id}
    assert fio.load_campaign(root)["main"]["run_log"] == {**log, "sha256": fio.sha256_file(root / log["file"])}
    logged = fu.prepare(root, tips="run-log")       # the log took the plan's columns: the same racks and starts
    assert (logged["tips"]["mode"], logged["tips"]["observed"], logged["tips"]["remove_slots"]) == (
        "run_log", True, ["A1", "B1"])
    assert [r["slot"] for r in logged["tips"]["racks"]] == ["A2", "C1", "C3"]
    assert all(logged["tips"][k] == first["tips"][k] for k in ("racks", "tip_start"))
    fx = fu.make_fixture(s1 / "plan.json", tmp_path / "fu-fixture", 11, cells_scale=0.8)
    assert fx["complete"] and fio.read_json(fx["intake"])["expected_wells"] == 48
    assert refusal(fu.make_fixture, s1 / "plan.json", tmp_path / "x", 11, fault_well="E3") == "fixture_bad"
    held, done = threading.Event(), threading.Event()

    def holder() -> None:
        with fio.step_lock(s1):
            held.set()
            done.wait(30)

    t = threading.Thread(target=holder)
    t.start()
    held.wait(30)
    try:
        assert refusal(fu.prepare, root) == "locked" and refusal(fu.check, root) == "locked"
    finally:
        done.set()
        t.join()
    before = files(s1)
    fio.journal_append(s1, "upload_sent", mode="practice")
    assert refusal(fu.prepare, root, tips="plan") == "frozen"
    assert files(s1) == before


def test_prepare_frozen_by_a_journal_row_typed_by_hand(tmp_path):
    """a journal line journal_append did not write (here no schema, seq or at) is unreadable, so
    prepare refuses frozen and leaves the files as they are."""
    root = campaign(tmp_path)
    fu.decide(root)
    fu.prepare(root)
    s1 = root / "step-01"
    before = files(s1)
    (s1 / fio.JOURNAL).write_bytes(b'{"event": "reconciled", "dispatch_id": "d1", "run_id": null}\n')
    assert refusal(fu.prepare, root, tips="plan") == "frozen" and files(s1) == before


def test_deck_code_is_the_code_of_the_protocol_written(tmp_path, monkeypatch):
    """deck.txt's --operator-ok is sha256[:12] of the protocol bytes prepare wrote, even when a
    second render would give other bytes (here the written file gets one more line)."""
    root = campaign(tmp_path)
    fu.decide(root)
    write = fu.write_replace

    def written(path, obj):
        return write(path, obj + "# one more line, written only\n" if str(path).endswith(".py") else obj)

    monkeypatch.setattr(fu, "write_replace", written)
    res, s1 = fu.prepare(root), root / "step-01"
    sha12 = fio.sha256_file(s1 / res["protocol_file"])[:12]
    assert f"--operator-ok {sha12} --note " in (s1 / "deck.txt").read_text()


def test_prepare_checks_the_decision_record(tmp_path, capsys):
    """prepare builds only from decision.json as decide wrote it for this campaign: the same inputs and,
    when buildable, the chosen condition choose() gives again (else bad_campaign). A broken record is REFUSED
    [bad_json] with exit 2, never a traceback. Nothing is built either way."""
    root, plan = campaign(tmp_path), plan_file(tmp_path)
    fu.decide(root)
    fx = fu.make_fixture(plan, tmp_path / "fx-8", 8, fault_well="A10")      # another intake of the same plan bytes
    fu.init(tmp_path / "other", plan, fx["intake"], "demo")
    fu.decide(tmp_path / "other")
    s1 = root / "step-01"
    path = s1 / "decision.json"
    good, other = path.read_bytes(), (tmp_path / "other/step-01/decision.json").read_bytes()
    rec, nan = json.loads(good), good.replace(b'"final_uM": 3.3333333333333335', b'"final_uM": NaN')
    assert rec["buildable"] and rec["chosen"]["kind"] == "repeat" and nan != good and other != good
    edits = [(json.dumps({**rec, "chosen": {**rec["chosen"], "final_uM": 1.0}}), "bad_campaign"),     # by hand
             (other, "bad_campaign"),                       # decided on another intake of the same main plan
             (json.dumps({**rec, "inputs": {**rec["inputs"], "intake": {}}}), "bad_campaign"),
             (json.dumps({**rec, "chosen": None}), "bad_json"),     # chosen null while buildable
             (json.dumps({**rec, "refusal": {"code": "x", "msg": "y"}}), "bad_json"),     # and a refusal too
             (json.dumps({**rec, "buildable": "yes"}), "bad_json"), (json.dumps({**rec, "chosen": []}), "bad_json"),
             (json.dumps({**rec, "policy": "baseline"}), "bad_json"), (json.dumps({**rec, "inputs": None}), "bad_json"),
             (json.dumps({**rec, "decision": {**rec["decision"], "next": "repeat A10"}}), "bad_json"),
             (nan, "bad_json")]
    capsys.readouterr()
    for data, code in edits:
        path.write_bytes(data if isinstance(data, bytes) else data.encode())
        assert fu.main(["prepare", "--dir", str(root)]) == 2
        out = capsys.readouterr().out
        assert out.startswith(f"REFUSED [{code}]: {path} ") and out.count("\n") == 1, out
        assert sorted(p.name for p in s1.iterdir()) == ["decision.json", "packet.json"]
    path.write_bytes(good)
    assert fu.main(["prepare", "--dir", str(root)]) == 0 and (s1 / "resolved.json").exists()


def test_cli_exit_codes(tmp_path, capsys):
    assert fu.main(["decide", "--dir", str(tmp_path / "nowhere")]) == 2
    plan, root = plan_file(tmp_path), tmp_path / "camp"
    assert fu.main(["fixture", "--plan", str(plan), "--out", str(tmp_path / "fx"), "--seed", "7",
                    "--fault-well", "A10"]) == 0
    intake = tmp_path / "fx/FIXTURE_intake.json"
    assert fu.main(["init", "--dir", str(root), "--plan", str(plan), "--intake", str(intake), "--purpose", "demo"]) == 0
    assert fu.main(["prepare", "--dir", str(root)]) == 2
    assert fu.main(["decide", "--dir", str(root), "--policy-cmd", stub("not a decision")]) == 2
    assert fu.main(["decide", "--dir", str(root), "--policy-cmd", "'unclosed"]) == 2
    out = capsys.readouterr().out
    assert out.count("REFUSED [missing]") == 2 and out.count("REFUSED [decision_invalid]") == 2
    assert "policy answer: " in out and "not a decision" in out and not (root / "step-01").exists()
    assert fu.main(["decide", "--dir", str(root), "--policy-cmd",
                    stub(answer(type="new_concentration", final_uM=0.001))]) == 1
    rec = fio.read_json(root / "step-01/decision.json")
    assert (rec["buildable"], rec["chosen"], rec["refusal"]["code"]) == (False, None, "hand_recipe_out_of_range")
    assert rec["decision"]["next"] == {"type": "new_concentration", "final_uM": 0.001}
    assert fu.main(["prepare", "--dir", str(root), "--tips", "run-log"]) == 2     # no main run log in this campaign
    assert fu.main(["prepare", "--dir", str(root)]) == 2 and fu.main(["check", "--dir", str(root)]) == 2
    out = capsys.readouterr().out
    assert "REFUSED [tips_no_log]" in out and out.count("REFUSED [decision_unbuildable]") == 2


@pytest.mark.slow
def test_check_keeps_the_engine_record_until_the_protocol_changes(tmp_path):
    root = campaign(tmp_path)
    fu.decide(root)
    res, s1 = fu.prepare(root, tips="plan"), root / "step-01"
    assert fu.main(["check", "--dir", str(root)]) == 0
    rec = fio.read_json(s1 / "engine_check.json")
    assert rec["ok"] and (rec["tag"], rec["protocol_file"]) == (res["tag"], res["protocol_file"])
    assert rec["protocol_sha256"] == fio.sha256_file(s1 / res["protocol_file"])
    assert rec["plan_sha256"] == fio.sha256_file(s1 / "plan.json") and rec["pipetting_commands"] == 68
    assert rec["analysis_sha256"] == fio.sha256_file(s1 / "engine_analysis.json")
    fu.prepare(root, tips="plan")       # the same inputs give the same bytes: the record stands
    assert fio.read_json(s1 / "engine_check.json") == rec
    fu.prepare(root)                    # fresh racks, a new protocol: the stale record and its analysis go
    assert not (s1 / "engine_check.json").exists() and not (s1 / "engine_analysis.json").exists()


# ------------------------------------------------------------------
ENGINE_OK = {"ok": True, "pipetting_commands": 2, "tips": {"ok": True, "engine": [], "expected": []},
             "engine": {"ok": True, "engine_commands": 1, "engine_strokes": 1, "twin_strokes": 1, "n_groups": 1,
                        "lift_mm": 1.5, "lift_diffs": []}}


def test_decide_and_check_print_the_next_step(tmp_path, capsys, monkeypatch):
    """decide and check print their next step, as init and prepare do (check: set the deck by
    deck.txt, then upload in practice mode)."""
    root, d = campaign(tmp_path), shlex.quote(str(tmp_path / "camp"))
    capsys.readouterr()
    fu.decide(root)
    assert f"[FIXTURE] next      python -m flexbench.followup prepare --dir {d}\n" in capsys.readouterr().out
    fu.prepare(root)
    monkeypatch.setattr(fu.fp, "engine_record", lambda *a, **k: copy.deepcopy(ENGINE_OK))
    capsys.readouterr()
    fu.check(root)
    assert (f"[FIXTURE] next       set the deck by {root / 'step-01' / 'deck.txt'}, then python -m "
            f"flexbench.followup_run upload --dir {d} --host <robot IP> --mode practice\n") in capsys.readouterr().out


def test_check_refuses_a_step_frozen_by_its_first_upload(tmp_path, monkeypatch):
    """once a step has an upload, check keeps the engine record of the bytes that went to the robot: a
    protocol or plan.json changed since is refused (frozen) before the engine runs, and the refusal names init."""
    root = campaign(tmp_path)
    fu.decide(root)
    res, s1 = fu.prepare(root), root / "step-01"
    proto, plan = s1 / res["protocol_file"], s1 / "plan.json"
    fio.journal_append(s1, "upload_sent", mode="practice", protocol_file=proto.name, evidence="fixture", robot={},
                       protocol_sha256=fio.sha256_file(proto), plan_sha256=fio.sha256_file(plan))
    monkeypatch.setattr(fu.fp, "engine_record", lambda *a, **k: pytest.fail("check ran the engine on a frozen step"))
    for path, add in ((plan, b"\n"), (proto, b"# edited after the upload\n")):
        path.write_bytes(path.read_bytes() + add)
        with pytest.raises(fio.Refusal) as e:
            fu.check(root)
        assert e.value.code == "frozen" and f"{path.name} (sha256 " in e.value.msg, e.value.msg
        assert ("changed after this step's first upload: a step is frozen at its first upload, so check keeps the "
                "engine record of those bytes. Put them back, or start a new campaign folder: python -m "
                "flexbench.followup init --dir <new folder> --plan ") in e.value.msg


def test_restart_messages_name_init(tmp_path, capsys):
    """every 'start a new campaign folder' message names the step that works there: init with this
    campaign's main plan and intake (and main run log), then decide, prepare and check."""
    root = campaign(tmp_path, log=True)
    camp = fio.read_json(root / "campaign.json")
    new = (f"start a new campaign folder: python -m flexbench.followup init --dir <new folder> --plan "
           f"{shlex.quote(str(root / 'step-00/plan.json'))} --intake "
           f"{shlex.quote(str(root / 'step-00/FIXTURE_intake.json'))} --purpose demo --main-log "
           f"{shlex.quote(str(root / camp['main']['run_log']['file']))}, then decide, prepare and check with --dir "
           "<new folder>")
    assert fio.new_campaign(root, camp) == new
    fu.decide(root)
    with pytest.raises(fio.Refusal) as e:
        fu.decide(root)
    assert e.value.code == "exists" and f"one decision per campaign folder; for another decision, {new}. " in (
        e.value.msg)
    path = root / "step-01" / "decision.json"
    rec = fio.read_json(path)
    fio.write_replace(path, {**rec, "chosen": {**rec["chosen"], "final_uM": 1.0}})
    capsys.readouterr()
    assert fu.main(["prepare", "--dir", str(root)]) == 2
    assert f"). {new[0].upper()}{new[1:]}. Nothing was sent to the robot.\n" in capsys.readouterr().out


# ------------------------------------------------------------------
def test_unbuildable_decision_names_the_way_on(tmp_path, capsys):
    """a decision that builds no follow-up: prepare, check, followup_run status and the report each say
    so once, with the way on (a new campaign with the same policy decides the same; --policy naive there for another
    decision), never "resolved.json is missing (prepare)"."""
    from flexbench import followup_report as frep
    from flexbench import followup_run as fr
    root = campaign(tmp_path)
    assert fu.main(["decide", "--dir", str(root), "--policy-cmd",
                    stub(answer(type="new_concentration", final_uM=0.001))]) == 1
    capsys.readouterr()
    way = ("a new campaign with the same policy decides the same, so for another decision start a new campaign "
           "folder: python -m flexbench.followup init --dir <new folder>")
    for argv, main in ((["prepare"], fu.main), (["check"], fu.main), (["status"], fr.main)):
        assert main([*argv, "--dir", str(root)]) == 2
        out = capsys.readouterr().out
        assert ("REFUSED [decision_unbuildable]: This campaign's decision builds no follow-up "
                "(hand_recipe_out_of_range: ") in out and way in out, (argv, out)
        assert "with decide --policy naive there. Nothing was sent" in out
        assert out.count("Nothing was sent to the robot.") == 1 and "resolved.json is missing" not in out
    sw = frep.build_report(root)["software_replay"]
    detail = next(c["detail"] for c in sw["checks"] if c["name"] == "resolved")
    assert detail.startswith("none: this campaign's decision builds no follow-up") and way in detail, detail


def test_prepare_loads_the_troughs_for_the_main_runs_lift(tmp_path):
    """with the main run's log (init --main-log), prepare reads its Raise heights: the trough
    loads keep 0.5 mm of liquid over the tips at that lift, resolved.json records it, and the deck sheet prints the main
    run's App values instead of asking for them."""
    plan, log = plan_file(tmp_path), tmp_path / "run.json"
    fx = fu.make_fixture(plan, tmp_path / "fx", 7, fault_well="A10")
    doc = pulled_log(fio.read_json(plan), fio.read_json(fx["intake"])["run_ids"]["assay"])
    doc["data"]["runTimeParameters"] = [{"variableName": "mount", "value": "left"},
                                        {"variableName": "dry_run", "value": False},
                                        {"variableName": "lift_mm", "value": 1.0}]
    log.write_text(json.dumps(doc))
    fu.init(tmp_path / "camp", plan, fx["intake"], "demo", main_log=log)
    fu.decide(tmp_path / "camp")
    res = fu.prepare(tmp_path / "camp")
    s1 = tmp_path / "camp" / "step-01"
    loads = {w: r["load_uL"] for w, r in fio.read_json(s1 / "plan.json")["reservoir"].items()}
    assert res["trough_lift_mm"] == 1.0 and loads["A3"] == 1800 and dict(res["reservoir"])["A3"][1] == 1800
    sheet = (s1 / "deck.txt").read_text()
    assert ("The main run's values: Pipette mount left, Skip pauses off, Raise heights 1 mm (from the main run "
            "log).\n") in sheet and "capped so the trough keeps its 939 uL" in sheet, sheet
