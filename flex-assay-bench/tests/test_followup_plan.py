"""The follow-up plan core (flexbench.followup_io, flexbench.followup_plan).

Offline and robot-free. The slow test runs the opentrons engine on a rendered follow-up protocol.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import pathlib
import re
import shlex

import pytest

from flexbench import followup_io as fio
from flexbench import followup_plan as fp
from flexbench import reader_packet, render_flex
from flexbench.design import DEAD_RES_UL, Compound, Config, build

SHA_PLAN, SHA_DEC = "9b1c2d3e" + "0" * 56, "77e0" + "0" * 60
REPEAT = {"call": "handling_error", "suspect_wells": ["A10"], "exclude_wells": ["A10"],
          "next": {"type": "repeat", "well": "A10"}, "rationale": "series disagree at columns [10]"}
NEED = {"t50": 6, "t200": 3, "t1000": 1}
EXEC = "    used = {t: 0 for t in tip_cols}\n"
PATCHED = "    used = {t: TIP_START.get(t, 0) for t in tip_cols}\n"
HEADER = "# Tips: full racks; the protocol takes tips from column 1 of each rack onward.\n"
PICKS = [["A2", "A5"], ["C3", "A2"], ["C1", "A2"], ["A2", "A6"], ["A2", "A7"], ["C1", "A3"], ["C1", "A4"],
         ["A2", "A8"], ["A2", "A9"], ["A2", "A10"]]


@pytest.fixture
def main_plan() -> dict:
    """The reference-only IP-One 96-well plan (built fresh per test, as conftest's fixtures are)."""
    carbachol = Compound("carbachol", "reference", 10.0, 10.0)
    return build(Config(assay="ip1", fmt="96", pipette="p1000", compounds=[carbachol]))


def record(main: dict, decision: dict = REPEAT, evidence: str = "fixture") -> dict:
    """A decision record (fixture: labeled, with a FIXTURE_ intake file)."""
    intake = "step-00/FIXTURE_intake.json" if evidence == "fixture" else "step-00/intake.json"
    return {"schema": fio.SCHEMAS["decision"], "step": 1, "evidence": evidence,
            "label": fio.FIXTURE_NOTE if evidence == "fixture" else None,
            "inputs": {"plan": {"file": "step-00/plan.json", "sha256": SHA_PLAN}, "intake": {"file": intake}},
            "policy": {"name": "baseline", "kind": "builtin"}, "decision": decision,
            "chosen": fp.choose(main, decision), "buildable": True, "refusal": None}


def resolved(main: dict, tips: str = "plan", decision: dict = REPEAT, evidence: str = "fixture", **kw):
    return fp.resolve(main, record(main, decision, evidence), tips, main_plan_sha256=SHA_PLAN,
                      decision_sha256=SHA_DEC, **kw)


def refusal(call, *args, **kw) -> str:
    with pytest.raises(fio.Refusal) as e:
        call(*args, **kw)
    assert e.value.msg.endswith("Nothing was sent to the robot.")
    return e.value.code


def takes(recipe: list[dict]) -> list[tuple]:
    return [(s["take_uL"], s["dmso_uL"]) for s in recipe]


def test_hand_recipe_examples(monkeypatch):
    assert takes(fp.hand_recipe(10.0, 2.0)) == [(20.0, 80.0)]
    one = fp.hand_recipe(10.0, 0.6666667)
    assert takes(one) == [(7.0, 98.0)] and one[0]["total_uL"] == 105.0
    two = fp.hand_recipe(10.0, 0.01014)
    assert takes(two) == [(5.0, 195.0), (5.5, 130.0)] and two[0]["conc_mM"] == 0.25 and 0 < two[1]["error"] < 0.001
    assert two[1]["from"] == "step 1 tube 0.25 mM" and two[0]["from"] == "master 10 mM"
    exact = fp.hand_recipe(10.0, 0.00625)
    assert len(exact) == 2 and exact[1]["error"] == 0.0 and exact[1]["conc_mM"] == 0.00625
    assert takes(fp.hand_recipe(10.0, 6.0)) == [(60.0, 40.0)] and takes(fp.hand_recipe(10.0, 10.0)) == [(100.0, 0.0)]
    assert [refusal(fp.hand_recipe, 10.0, x) for x in (0.006, 12.0, 0.0)] == ["hand_recipe_out_of_range"] * 3
    monkeypatch.setattr(fp, "MAX_ERR", 1e-12)
    assert refusal(fp.hand_recipe, 10.0, 0.0249) == "hand_recipe_inexact"


def test_choose(main_plan):
    rep = fp.choose(main_plan, REPEAT)
    assert list(rep) == ["kind", "well", "compound", "final_uM", "final_uM_asked", "intermediate_mM", "why"]
    assert rep["final_uM"] == main_plan["assay_map"]["A10"]["final_uM"] == rep["final_uM_asked"]
    assert (rep["well"], rep["compound"], rep["why"]) == ("A10", "carbachol", "series disagree at columns [10]")
    new = fp.choose(main_plan, {**REPEAT, "next": {"type": "new_concentration", "final_uM": 0.05070584739008618}})
    assert (new["final_uM"], new["final_uM_asked"], "well" in new) == (0.0507, 0.05070584739008618, False)
    for nxt, code in (({"type": "repeat", "well": "b5"}, "repeat_not_dose"), ({"type": "none"}, "decision_no_next"),
                      ({"type": "new_concentration", "final_uM": 60.0}, "hand_recipe_out_of_range"),
                      ({"type": "new_concentration", "final_uM": 0.0312}, "hand_recipe_out_of_range")):
        assert refusal(fp.choose, main_plan, {**REPEAT, "next": nxt}) == code
    for asked in (0.03125, 0.031251):       # at the hand-dilution floor, where snap() alone gives 0.0312
        low = fp.choose(main_plan, {**REPEAT, "next": {"type": "new_concentration", "final_uM": asked}})
        assert (low["final_uM"], low["final_uM_asked"], low["intermediate_mM"]) == (
            0.0313, asked, fp.intermediate_mM(main_plan, 0.0313))
    other = copy.deepcopy(main_plan)
    other["assay_map"]["A10"]["compound"] = "test-1"
    assert refusal(fp.reference_only, other) == "not_reference_only"
    assert refusal(fp.reference_only, {**main_plan, "fmt": "384"}) == "not_built"
    assert fp.bridge_anchors(main_plan, REPEAT, 10.0) == ["A11", "E11"]
    assert fp.bridge_anchors(main_plan, {"decision": {**REPEAT, "suspect_wells": ["e11"]}}, 10.0) == ["A11"]


@pytest.mark.parametrize("ask", ["A10", 0.0507, 30.0])
def test_followup_plan_layout(main_plan, ask):
    nxt = {"type": "repeat", "well": ask} if ask == "A10" else {"type": "new_concentration", "final_uM": ask}
    res, plan = resolved(main_plan, decision={**REPEAT, "next": nxt})
    assert all(c["ok"] for c in plan["checks"]), [c for c in plan["checks"] if not c["ok"]]
    assert {w: r["load_uL"] for w, r in plan["reservoir"].items()} == {"A1": 9100, "A2": 1200, "A3": 1450,
                                                                        "A4": 1100, "A5": 1350, "A6": 850}
    assert plan["source_load_uL"] == {f"{r}1": 18.0 for r in "ABCDEFGH"} and plan["standards_load_uL"] == 160.0
    assert plan["tip_columns"] == NEED and len(plan["assay_map"]) == 48
    assert {g: len(w) for g, w in plan["followup"]["groups"].items()} == {"vehicle": 8, "reference_bridge": 4,
                                                                          "condition": 4, "donor_only": 8}
    assert len(reader_packet.expected_wells(plan, {"assay": "X", "standards": "Y"})) == 48
    assert plan["deck"] == main_plan["deck"]
    assert [(op["id"], op["step"]) for op in plan["ops"]] == [
        ("g001", "compound_prep"), ("g002", "compound_prep"), ("g003", "cells"), ("g004", "compound"),
        ("g005", "compound"), ("g006", "standards"), ("g007", "standards"), ("p008", "stimulate"),
        ("g009", "detection"), ("g010", "detection"), ("g011", "detection"), ("p012", "detect")]
    col3 = [plan["assay_map"][f"{r}3"] for r in "ABCDEFGH"]
    assert [m["final_uM"] for m in col3] == [10.0] * 4 + [res["condition"]["final_uM"]] * 4
    assert [m.get("repeat_of") for m in col3] == [None] * 4 + (["A10"] * 4 if ask == "A10" else [None] * 4)
    assert "Seal the NEW assay plate" in plan["ops"][7]["text"]


def test_cells_mix_leaves_the_trough_its_dead_volume(main_plan, monkeypatch):
    """the mix before the first cells column draws at most (A3 load - dead) / 8 per channel, in
    10 uL steps, with the main plan's cycles; A3 stays 1450 uL. A cap under 50 uL is not built."""
    res, plan = resolved(main_plan)
    cells = next(op for op in plan["ops"] if op["step"] == "cells")["transfers"]
    main_mix = next(op for op in main_plan["ops"] if op["step"] == "cells")["transfers"][0]["mix_before"]
    load = plan["reservoir"]["A3"]["load_uL"]
    assert (main_mix, [t["mix_before"] for t in cells], load) == ([2, 150.0], [[2, 100.0], None, None], 1450)
    assert load - 8 * cells[0]["mix_before"][1] >= DEAD_RES_UL
    assert ("A3 cells in stimulation buffer: 1450 uL; the robot mixes 2 x 100 uL before the first column, capped so "
            "the trough keeps its 600 uL\n") in fp.deck_sheet(res, plan, "camp")
    monkeypatch.setattr(fp, "_MIX_MIN_UL", 110.0)       # the cap, (1450 - 600) / 8 = 106.25 down to 100 uL: under 110
    assert refusal(fp.followup_plan, main_plan, fp.choose(main_plan, REPEAT), 10.0) == "not_built"


def test_trough_loads_keep_the_tips_under_at_the_main_runs_lift(main_plan, tmp_path):
    """Raise heights lifts every trough tip, so the trough loads keep 0.5 mm of liquid over the
    tips (asp_z + lift) at their last draws: at lift 0 finalize's own loads (600 uL dead covers the 412 uL needed), at
    the main run's 1.0 mm a dead volume of 939 uL, in the plan, the protocol, resolved.json and the sheet. The
    trough geometry is the installed reservoir definition's."""
    import opentrons_shared_data
    d = pathlib.Path(opentrons_shared_data.__file__).parent / "data/labware/definitions/2/nest_12_reservoir_15ml/3.json"
    secs = sorted(json.loads(d.read_text())["innerLabwareGeometry"]["cuboidalWell"]["sections"],
                  key=lambda s: s["bottomHeight"])
    keys = ("bottomHeight", "topHeight", "bottomXDimension", "bottomYDimension", "topXDimension", "topYDimension")
    assert fp._TROUGH == tuple(tuple(s[k] for k in keys) for s in secs)
    assert [round(fp.trough_uL(1.5 + i / 2)) for i in range(7)] == [412, 658, 938, 1219, 1500, 1782, 2063]
    (res0, plan0), (res1, plan1) = (resolved(main_plan, "fresh", evidence="measured", lift_mm=x) for x in (0.0, 1.0))
    assert {w: r["load_uL"] for w, r in plan0["reservoir"].items()} == plan0["reservoir_load_uL"] == {
        "A1": 9100, "A2": 1200, "A3": 1450, "A4": 1100, "A5": 1350, "A6": 850}             # finalize's, as before
    assert (res0["trough_lift_mm"], res1["trough_lift_mm"], fp.trough_dead_uL(plan1, 1.0)) == (0.0, 1.0, 939)
    drawn = fp.nominal_run(plan1, infinite=True).drawn
    for plan, lift in ((plan0, 0.0), (plan1, 1.0)):
        left = [r["load_uL"] - drawn[("res12", w)] for w, r in plan["reservoir"].items()]
        assert min(left) >= fp.trough_uL(1.0 + lift + 0.5) and min(left) >= DEAD_RES_UL
    short = [w for w, r in plan0["reservoir"].items() if r["load_uL"] - drawn[("res12", w)] < fp.trough_uL(2.5)]
    assert len(short) == 6 and res1["tag"] != res0["tag"]            # lift-0 loads leave every trough short at 1 mm
    assert plan1["reservoir"]["A3"]["load_uL"] == 1800 and all(a["ok"] for a in res1["available"])
    assert [a["dead_uL"] for a in res1["available"] if a["where"].startswith("D2")] == [939] * 6
    assert '"A3",\n  "cells in stimulation buffer",\n  1800.0\n' in fp.render_followup(plan1, res1)    # LIQUIDS
    mix =next(op for op in plan1["ops"] if op["step"] == "cells")["transfers"][0]["mix_before"]
    assert plan1["reservoir"]["A3"]["load_uL"] - 8 * mix[1] >= 939
    main = "Pipette mount left, Skip pauses off, Raise heights 1 mm (from the main run log)"
    sheet = fp.deck_sheet(res1, plan1, tmp_path, main_values=main)
    for want in (f"capped so the trough keeps its 939 uL\n", "A3 cells in stimulation buffer: 1800 uL",
                 "  The trough loads keep 0.5 mm of liquid over the tips at Raise heights 1 mm, the main run's (its "
                 "log).\n", f"     The main run's values: {main}.\n"):
        assert want in sheet, want
    assert "--expect-mount" not in sheet and "troughs_short" in fp.deck_sheet(res0, plan0, tmp_path)


def test_pause_texts_unseal_and_resume(main_plan):
    """the robot pipettes into the assay plate after the stimulate pause, so the seal comes off
    first; the detect pause says to resume, so the run ends succeeded. The main plan's texts already say both."""
    res, plan = resolved(main_plan)
    stim, det = (next(op["text"] for op in plan["ops"] if op["step"] == s) for s in ("stimulate", "detect"))
    assert stim.startswith("Seal the NEW assay plate, take it off B2 and incubate it 60 min at 37 C")
    assert "Then remove the seal, put the plate back in B2 with A1 at the back left, and resume." in stim
    assert det.startswith("Put the lid on the assay plate and the standards plate (B3) and leave them 60 min")
    assert det.endswith(" Resume to end the run.")
    sheet = fp.deck_sheet(res, plan, "camp")
    assert ("5. At the stimulate pause: seal the NEW assay plate, 60 min at 37 C, remove the seal, return it to B2 in "
            "the same orientation, resume.\n") in sheet
    assert f"  6. At the final detect pause: {det}\n" in sheet       # the touchscreen's own text
    other, texts = copy.deepcopy(main_plan), {"stimulate": "Seal the assay plate, 60 min at 37 C.",
                                              "detect": "Read both plates, then resume."}
    for op in (op for op in other["ops"] if op["op"] == "pause"):
        op["text"] = texts.get(op["step"], op["text"])
    plan = fp.followup_plan(other, fp.choose(other, REPEAT), 10.0)
    assert [op["text"] for op in plan["ops"] if op["op"] == "pause"] == [
        "Seal the NEW assay plate, 60 min at 37 C. Remove the seal before you resume.", texts["detect"]]


def test_resolve_tips_modes(main_plan):
    plan = fp.resolve_tips(main_plan, NEED, "plan")
    assert [(r["tips"], r["slot"]) for r in plan["racks"]] == [("t50", "A2"), ("t200", "C1"), ("t1000", "C3")]
    assert (plan["tip_start"], plan["remove_slots"], plan["observed"]) == ({"t50": 4, "t200": 1, "t1000": 1},
                                                                           ["A1", "B1"], False)
    fresh = fp.resolve_tips(main_plan, NEED, "fresh")
    assert [r["slot"] for r in fresh["racks"]] == ["A1", "B1", "C3"] and set(fresh["tip_start"].values()) == {0}
    assert fresh["remove_slots"] == ["A2", "C1"] and not any(r["partly_used"] for r in fresh["racks"])
    named = {"t50": ("A2", 5), "t200": ("C1", 2), "t1000": ("C3", 2)}
    op = fp.resolve_tips(main_plan, NEED, "operator", starts=named)
    assert (op["racks"], op["tip_start"], op["remove_slots"], op["observed"]) == (
        plan["racks"], plan["tip_start"], plan["remove_slots"], True)
    for mode, starts, code in (("operator", {**named, "t50": ("B1", 5)}, "tips_bad_start"),
                               ("operator", {**named, "t50": ("A2", 8)}, "tips_exhausted"),
                               ("operator", {"t50": ("A2", 5)}, "tips_bad_start"),
                               ("run_log", None, "tips_no_log"), ("run-log", None, "tips_mode_bad")):
        assert refusal(fp.resolve_tips, main_plan, NEED, mode, starts=starts) == code
    used_up = {**main_plan, "tip_columns": {"t50": 24, "t200": 13, "t1000": 1}}
    assert refusal(fp.resolve_tips, used_up, NEED, "plan") == "tips_exhausted"


def pull_doc(main: dict) -> dict:
    """A robot.pull_run document of the main run: one succeeded pickUpTip per group, column by column."""
    slots: dict = {}
    for r in main["tip_racks"]:
        slots.setdefault(r["tips"], []).append(r["slot"])
    used, cmds = {}, []
    for op in (op for op in main["ops"] if op["op"] == "group"):
        k = used.get(op["tips"], 0)
        used[op["tips"]] = k + 1
        cmds.append({"id": f"c{len(cmds)}", "commandType": "pickUpTip", "status": "succeeded", "params": {
            "labwareId": f"lw-{slots[op['tips']][k // 12]}", "wellName": f"A{k % 12 + 1}"}})
    labware = [{"id": f"lw-{r['slot']}", "loadName": r["load_name"], "location": {"slotName": r["slot"]}}
               for r in main["tip_racks"]]
    return {"data": {"status": "succeeded", "labware": labware}, "commands": {"data": cmds},
            "pulled": {"complete": True}}


def test_tips_used_from_log(main_plan):
    doc = pull_doc(main_plan)
    assert fp.tips_used_from_log(doc, main_plan) == {"t50": 16, "t200": 13, "t1000": 1}
    log = fp.resolve_tips(main_plan, NEED, "run_log", doc=doc)
    assert log["observed"] and log["racks"] == fp.resolve_tips(main_plan, NEED, "plan")["racks"]
    failed, swapped, partial, running = (copy.deepcopy(doc) for _ in range(4))
    failed["commands"]["data"][3]["status"] = "failed"
    first, second = [c["params"] for c in swapped["commands"]["data"] if c["params"]["labwareId"] == "lw-A1"][:2]
    first["wellName"], second["wellName"] = second["wellName"], first["wellName"]
    partial["pulled"]["complete"] = False
    running["data"]["status"] = "running"
    assert [refusal(fp.tips_used_from_log, d, main_plan) for d in (failed, swapped, partial, running)] == [
        "tips_ambiguous"] * 4


def test_patch_tip_start(main_plan):
    res, plan = resolved(main_plan)
    tag, text = res["tag"], fp.render_followup(plan, res)
    assert text.count(PATCHED) == 1 and EXEC not in text and text.count("\nTIP_START = ") == 1
    assert text.count('\nTIP_START = {"t1000": 1, "t200": 1, "t50": 4}\nOPS = json.loads(') == 1
    assert fp.expected_picks(plan) == PICKS         # the repeat of A10 with plan starts 4/1/1
    tip_lines = "".join(ln for ln in text.splitlines(keepends=True) if ln.startswith("# Tips: "))
    assert tip_lines.startswith("# Tips: t50 rack in A2, first full column 5 (columns 1-4 empty)\n")
    undone = (text.replace(PATCHED, EXEC).replace('TIP_START = {"t1000": 1, "t200": 1, "t50": 4}\n', "")
              .replace(tip_lines, HEADER))
    status = (f"follow-up {tag} of main plan 9b1c2d3e; engine record: engine_check.json beside this file; robot runs: "
              "dispatch.jsonl; FIXTURE decision, practice only")
    assert undone == render_flex.render(plan, title_suffix=f"follow-up {tag} FIXTURE", status=status)
    assert f'"protocolName": {json.dumps(res["protocol_name"])}' in text
    raw = render_flex.render(plan)
    for broken in (raw.replace(EXEC, ""), raw.replace(HEADER, HEADER * 2), raw.replace("OPS = json.loads(", "OPS = (")):
        assert refusal(fp.patch_tip_start, broken, res["tips"]["tip_start"], ["# Tips: x"]) == "render_anchor_missing"
    fres, fplan = resolved(main_plan, "fresh")
    assert 'TIP_START = {"t1000": 0, "t200": 0, "t50": 0}\n' in fp.render_followup(fplan, fres)


def test_resolve_record(main_plan, monkeypatch):
    res, plan = resolved(main_plan)
    body = {k: v for k, v in res.items() if k not in ("tag", "protocol_file", "protocol_name")}
    assert res["tag"] == "fu01-" + fio.sha256_obj(body)[:8] and list(res)[:3] == ["schema", "step", "tag"]
    assert fp.tag_of(res) == res["tag"] and fp.names_ok(res)
    for edit in ({"tips": {**res["tips"], "mode": "fresh"}}, {"tag": "fu01-00000000"}):
        assert fp.tag_of({**res, **edit}) != {**res, **edit}["tag"], edit
    for edit in ({"protocol_file": "other.py"}, {"protocol_name": "flexbench ip1 96-well follow-up"}, {"tag": None},
                 {"protocol_file": res["protocol_file"].replace(res["tag"], "fu01-00000000")}):
        assert not fp.names_ok({**res, **edit}), edit
    with monkeypatch.context() as m:        # resolve makes its tag with tag_of, so the two cannot drift
        m.setattr(fp, "tag_of", lambda r: "fu01-00000000")
        forced = resolved(main_plan)[0]
    assert forced["tag"] == "fu01-00000000" and forced["protocol_file"].endswith("_fu01-00000000.py")
    assert resolved(main_plan) == (res, plan)
    fresh = resolved(main_plan, "fresh")[0]
    assert fresh["tag"] != res["tag"] and fresh["protocol_file"] == f"followup_ip1_96_p1000_{fresh['tag']}.py"
    assert res["protocol_name"] == f"flexbench ip1 96-well follow-up {res['tag']} FIXTURE"
    assert (res["evidence"], res["label"], res["decision"]["sha256"]) == ("fixture", fio.FIXTURE_NOTE, SHA_DEC)
    assert all(a["ok"] for a in res["available"]) and res["master_need_uL"] == 27.0
    assert [(k, t["need_uL"], t["target_mM"]) for k, t in res["tubes"].items()] == [
        ("R", 72.0, 2.0), ("F", 72.0, res["condition"]["intermediate_mM"])]
    assert res["bridge"]["main_anchor_wells"] == ["A11", "E11"] and len(res["deck"]) == 8
    assert plan["tip_racks"] == res["tips"]["racks"] and plan["tip_start"] == res["tips"]["tip_start"]
    assert plan["followup"]["tag"] == res["tag"] and plan["followup"]["evidence"] == "fixture"
    measured = resolved(main_plan, evidence="measured")[0]
    assert measured["evidence"] == "measured" and measured["label"] is None
    assert not measured["protocol_name"].endswith("FIXTURE")
    rec = {**record(main_plan), "buildable": False, "refusal": {"code": "decision_no_next", "msg": "none"}}
    assert refusal(fp.resolve, main_plan, rec, "plan", main_plan_sha256=SHA_PLAN,
                   decision_sha256=SHA_DEC) == "decision_unbuildable"
    assert refusal(resolved, main_plan, master_uL=20.0) == "master_short"


def test_deck_sheet_renews_every_new_or_fresh_slot(main_plan, tmp_path):
    """before the real run the sheet renews every slot its deck table marks NEW or fresh: the
    deep-well plate in C2 too, whose column 11 a water practice leaves holding 965 uL and whose standards column it
    leaves holding 20 uL. And every run starts with followup_run dispatch, never with Run again or Start."""
    for tips in ("fresh", "operator"):
        res, plan = resolved(main_plan, tips, evidence="measured", starts={"t50": ("A2", 5), "t200": ("C1", 2),
                                                                          "t1000": ("C3", 2)} if tips == "operator"
                             else None)
        lines = fp.deck_sheet(res, plan, tmp_path).splitlines()
        table = lines[lines.index("3. Deck (every slot not listed stays empty; NEW assay plate and NEW standards "
                                  "plate)") + 2:lines.index("4. Tip racks (check each grid against the rack on the "
                                                            "deck)")]
        new = {f[0] for f in map(str.split, table) if len(f) > 2 and re.fullmatch(r"[A-D][1-4]", f[0])
               and f[2] in ("NEW", "fresh")}
        racks = {r["slot"] for r in res["tips"]["racks"]}
        at = [i for i, ln in enumerate(lines) if ln.endswith(". Practice run, then the real run")
              or ". Run steps" in ln]
        renew = lines[at[0]:at[1]]
        named = {w.strip(",:") for ln in renew if ln.startswith("    ") for w in ln.split()[:3] if w[:1] in "ABCD"}
        assert {"D1", "C2", "D2", "B2", "B3"} <= new and new - racks <= named and racks <= named, (new, named)
        assert "    C2: a NEW deep-well plate (column 11 empty; Std0..Std7 in column 12)" in renew
        assert (tips == "fresh") == (racks <= new)
        start = ("     Start every run this way, never with Start or Run again on the touchscreen or in the App: a run "
                 "started there is never recorded, and it ends this campaign.")
        assert lines[lines.index(start) - 1].startswith("     (real mode without init --main-log: add --expect-mount ")
        assert any("never with Run again or Start on the touchscreen or in the App." in ln for ln in renew)


def test_practice_only_sheets_say_what_to_load_and_what_follows(main_plan, tmp_path):
    """a practice-only sheet (FIXTURE, tips mode plan or run-log, no clean anchor) says to load water,
    reads no plate at step 6, and its After block goes on as pull's next line does: FIXTURE reads from followup
    fixture; else the report, no intake, and why no real run follows in this campaign. A sheet that allows a real run
    reads the plates at step 6 in the real run only."""
    water = ("loads water in place of the cells, kit reagents, master and standards (at this sheet's volumes); its "
             "plates are not read and give no intake.")
    lone = {**REPEAT, "suspect_wells": ["A10", "A11"], "exclude_wells": ["A10", "E11"]}
    sheets = {"fixture": fp.deck_sheet(*resolved(main_plan, "fresh"), "D"),
              "plan": fp.deck_sheet(*resolved(main_plan, "plan", evidence="measured"), "D"),
              "anchor": fp.deck_sheet(*resolved(main_plan, "fresh", evidence="measured", decision=lone), "D"),
              "real": fp.deck_sheet(*resolved(main_plan, "fresh", evidence="measured"), "D")}
    report = "  python -m flexbench.followup_report --dir D"
    for k, text in sheets.items():
        after = text[text.index("After the "):]
        if k == "real":
            assert water in text and "Practice only" not in text and "reader_packet" in after
            assert ("     Real run only: read both NEW plates on the reader protocol of the main plates (the bridge "
                    "to the main plate needs it), before you resume; a practice run's plates are not read.\n") in text
            continue
        assert f"Every run of this protocol is a practice run: it {water}" in text, k
        assert "     Practice only: the plates are not read; resume." in text and "Real run only" not in text
        assert "reader_packet --plan" not in after and "Export both" not in after, k
        assert after.rstrip("\n").split("\n")[-2 if k != "fixture" else -1].removeprefix("[FIXTURE] ").startswith(
            report), (k, after)
    assert ("  python -m flexbench.followup fixture --plan D/step-01/plan.json --out D/step-01 --seed <n>\n"
            in sheets["fixture"].replace("[FIXTURE] ", ""))
    assert ("For a real run: a real run needs tips mode fresh or operator: start a new campaign folder (followup init "
            "with this folder's step-00 plan and intake, then decide, prepare --tips fresh and check there).") in (
        sheets["plan"])
    assert ("For a real run: no follow-up of this decision can be bridged to the main plate (no clean main anchor at "
            "10 uM), and a new campaign from these main records decides the same.") in sheets["anchor"]


def test_deck_sheet(main_plan, tmp_path):
    res, plan = resolved(main_plan)
    text = fp.deck_sheet(res, plan, tmp_path / "camp")
    sha12 = hashlib.sha256(fp.render_followup(plan, res).encode()).hexdigest()[:12]
    every = ("  Every run of this protocol, practice or real, takes {} of the rack in {}: before each run put a rack "
             "there whose {} {} full.\n")
    for want in ("NEW assay plate", "not verified on hardware", "20 uL master 10 mM + 80 uL DMSO",
                 "7 uL master 10 mM + 98 uL DMSO", "this run does not load): A1, B1", f"--operator-ok {sha12}",
                 "t50 rack in A2 (partly used, first full column 5):\n", "--mode practice ",
                 "          .  .  .  .  U  U  U  U  U  U  o  o      . empty   U this run   o left full\n",
                 every.format("columns 5-10", "A2", "columns 5-10", "are"),       # per rack
                 every.format("columns 2-4", "C1", "columns 2-4", "are"),
                 every.format("column 2", "C3", "column 2", "is"),
                 "  A real run needs tips mode fresh or operator, set by prepare before the first upload; once a step "
                 "has an upload it is frozen, so start a new campaign folder (followup init with this folder's step-00 "
                 "plan and intake, then decide, prepare and check there).\n",
                 # confirm the run before pull; where the LPC run id and the main run's
                 # values come from; the plate labels, the reader protocol and the export columns
                 "  4. At the first pause, confirm the run: python -m flexbench.followup_run reconcile --dir ",
                 " --confirm-run <first 8+ characters of the run id> (pull and the report wait for this).\n",
                 "  Once reconcile has confirmed the run (step 4):\n",
                 "     Its run id: python -m flexbench robot runs --host <robot IP> (the idle current run of this "
                 "protocol, with its offsets).\n",
                 "     The main run's values: its log from init --main-log (step-00/runs), else that run's parameters "
                 "in the App.\n",
                 "  Label the NEW assay plate (B2) and NEW standards plate (B3) with the ids you will give "
                 "reader_packet.\n",
                 "     Practice only: the plates are not read; resume.\n",
                 "/camp/step-01/runs (read-only); pull when it ends.\n", "9. After the run\n"):
        assert want in text, want
    assert "Practice run, then the real run" not in text and "After the REAL run" not in text     # practice only
    assert text.isascii() and all(ln.startswith("[FIXTURE] ") for ln in text.splitlines())
    assert "A real run uses fresh racks" not in text and "WARNING" not in text
    assert "--operator-ok 0123456789ab --note " in fp.deck_sheet(res, plan, tmp_path, operator_ok="0123456789ab")
    mres, mplan = resolved(main_plan, "fresh", evidence="measured")
    measured = fp.deck_sheet(mres, mplan, tmp_path)
    assert "FIXTURE" not in measured and "not verified" not in measured and measured.isascii()
    assert "NEW full rack, first column 1" in measured and "this run does not load): A2, C1" in measured
    assert every.format("columns 1-6", "A1", "columns 1-6", "are") in measured and "--expect-mount <left or right>" in (
        measured) and "--mode <practice or real> " in measured
    practice = ("5. Practice run, then the real run\n  A practice run (--mode practice) loads water in place of the "
                "cells, kit reagents, master and standards (at this sheet's volumes); its plates are not read and give "
                "no intake.\n  Before the real run, renew every slot the deck table marks NEW or fresh, and the tip "
                "columns the practice run took:\n    D1: a NEW PCR plate with tubes R and F\n    C2: a NEW deep-well "
                "plate (column 11 empty; Std0..Std7 in column 12)\n    D2: a fresh reservoir with cells and kit "
                "reagents\n    B2: a NEW assay plate\n    B3: a NEW standards plate\n    A1, B1, C3: racks whose "
                "columns this run takes are full again (the grids above)\n  Then the run steps below again, with "
                "--mode real: start it with followup_run dispatch (step 3), never with Run again or Start on the "
                "touchscreen or in the App.\n  A campaign gets one real dispatch, whatever becomes of it: if it starts "
                "no run, start a new campaign (the same decision, with its own protocol id on the robot).\n\n6. Run "
                "steps (mode: practice or real)\n")
    assert practice in measured and "\n8. After the REAL run\n" in measured
    lone = fp.deck_sheet(*resolved(main_plan, "fresh", evidence="measured", decision={
        **REPEAT, "suspect_wells": ["A10", "A11"], "exclude_wells": ["A10", "E11"]}), tmp_path).splitlines()
    warn = ("  WARNING: no clean main anchor at 10 uM is left, so QC cannot bridge this follow-up to the main plate: "
            "practice only")
    assert lone.index("1. Decision") < lone.index(warn) < lone.index("2. Hand steps before the run (mix after every "
                                                                     "hand step)")
    assert "6. Run steps (mode: practice only: no clean main anchor at 10 uM)" in lone
    modes = [ln.split("--mode ")[1].split()[0] for ln in lone if "--mode " in ln]
    assert modes == ["practice", "practice"] and not any("--expect-mount" in ln for ln in lone)
    for sheet in (text, measured):      # what goes down: white plates (the load name fits clear ones), 1 percent DMSO
        lines = sheet.splitlines()
        for plate in res["destination"].values():
            row = f" {plate['slot']}    {plate['load_name']} "
            under = next(lines[i + 1] for i, ln in enumerate(lines) if row in ln)
            assert "white" in under and "not a clear plate" in under, under
        assert ("(diluent): 1200 uL = 12 uL DMSO + 1188 uL stimulation buffer (1X), so 1 percent DMSO as in the "
                "robot's 1:100 prep\n") in sheet
    wrapped = fp.deck_sheet(*resolved(main_plan, decision={**REPEAT, "rationale": "Series disagree.\nRepeat A10."}),
                            tmp_path)
    assert all(ln.startswith("[FIXTURE] ") for ln in wrapped.splitlines()), wrapped
    assert "[FIXTURE]   why: Series disagree. / Repeat A10.\n" in wrapped


FILL = {"<robot IP>": "127.0.0.1", "<run id>": "run-0001", "<LPC run id>": "lpc-0001", "<practice or real>": "real",
        "<first 8+ characters of the run id>": "run-0001", "<what you checked, in your own words>": "deck matches it",
        "<NEW id>": "PLATE-1", "<reconciled run id>": "run-0001", "<left or right>": "left", "<mm>": "1.5", "<n>": "7"}


def test_deck_sheet_commands_parse(main_plan, tmp_path, monkeypatch):
    """every command the sheet prints, its placeholders filled in, passes the real parser of its
    module (parse only: nothing runs), and step 2 names the runtime parameters as render_flex shows them in the App."""
    from flexbench import __main__ as cli
    from flexbench import followup, followup_report, followup_run

    class Parsed(Exception):
        pass

    parse = argparse.ArgumentParser.parse_args

    def parsed(self, args=None, namespace=None):
        raise Parsed(parse(self, args, namespace))

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parsed)
    mains = {"flexbench": cli.main, "flexbench.followup_run": followup_run.main, "flexbench.followup": followup.main,
             "flexbench.reader_packet": reader_packet.main, "flexbench.followup_report": followup_report.main}

    def check(cmd: str) -> tuple:
        argv = shlex.split(cmd)
        assert argv[:2] == ["python", "-m"] and "<" not in cmd, cmd
        with pytest.raises(Parsed) as e:
            mains[argv[2]](argv[3:])
        a = e.value.args[0]
        return (argv[2], getattr(a, "robot_cmd", None) or getattr(a, "cmd", None)), a

    app = dict(re.findall(r'variable_name="(\w+)", display_name="([^"]+)"', render_flex.EXECUTOR))
    want = (f"Set the run's parameters to the main run's before the check: {app['mount']} the same, {app['dry_run']} "
            f"off, {app['lift_mm']} the same; a real dispatch refuses other values.")
    run, robot = "flexbench.followup_run", "flexbench"
    for res, plan in (resolved(main_plan), resolved(main_plan, "fresh", evidence="measured")):
        text = fp.deck_sheet(res, plan, tmp_path / "camp dir")
        for k, v in FILL.items():
            text = text.replace(k, v)
        cmds = re.findall(r"python -m .+?(?= \(| lists | shows |$)", text, re.M)
        assert len(cmds) == text.count("python -m") == 14 and want in text
        got = dict(map(check, cmds))
        reads = ("flexbench.followup", "fixture") if res["evidence"] == "fixture" else ("flexbench.reader_packet", None)
        assert set(got) == {*((run, c) for c in ("upload", "dispatch", "status", "reconcile", "pull")),
                            *((robot, c) for c in ("stop", "status", "watch", "runs")),
                            reads, ("flexbench.followup_report", None)}
        stop, now = got[robot, "stop"], got[robot, "status"]
        assert (stop.run, stop.go, stop.host, now.host) == ("run-0001", True, "127.0.0.1", "127.0.0.1")
        real = check(next(c for c in cmds if " dispatch " in c) + " --expect-mount left --expect-lift-mm 1.5")[1]
        mode = "practice" if res["evidence"] == "fixture" else "real"           # step 3's real-mode note, filled in
        assert (real.mode, real.go, real.expect_mount, real.expect_lift_mm) == (mode, True, "left", 1.5)
    assert app == {"mount": "Pipette mount", "dry_run": "Skip pauses", "lift_mm": "Raise heights (mm)"}


def test_deck_sheet_interrupt_steps_follow_reconcile(main_plan, tmp_path):
    """the sheet's OPEN line holds for every outcome status reports, and it
    offers --confirm-none only as reconcile does (reconcile refuses it once robot start reported a run)."""
    text = fp.deck_sheet(*resolved(main_plan), tmp_path / "camp")
    assert " (OPEN: a dispatch is not reconciled yet; upload, dispatch and pull refuse until it is).\n" in text
    assert " (or --confirm-none in its place, only when reconcile offers it).\n" in text
    assert "outcome is unknown" not in text and "shows no new run" not in text


def test_io_records_and_journal(tmp_path, capsys):
    p = tmp_path / "rec.json"
    assert fio.write_once(p, {"a": 1}) == fio.sha256_file(p) and p.read_text() == '{\n "a": 1\n}\n'
    (tmp_path / "dup.json").write_text('{"a": 1, "a": 2}')
    (tmp_path / "list.json").write_text("[1]")
    (tmp_path / "campaign.json").write_text(json.dumps({"schema": fio.SCHEMAS["campaign"], "purpose": "play"}))
    for call, args, code in ((fio.write_once, (p, {"a": 2}), "exists"),
                             (fio.read_json, (tmp_path / "dup.json",), "bad_json"),
                             (fio.read_json, (tmp_path / "list.json",), "bad_json"),
                             (fio.read_json, (tmp_path / "none.json",), "missing"),
                             (fio.load_campaign, (tmp_path,), "bad_campaign"),
                             (fio.reads_of, ({"complete": False},), "intake_incomplete")):
        assert refusal(call, *args) == code
    for name, text in (("nan.json", '{"a": NaN}'), ("inf.json", '{"a": [1, Infinity]}'),
                       ("minus.json", '{"a": {"b": -Infinity}}')):      # never written (allow_nan=False)
        (tmp_path / name).write_text(text)
        with pytest.raises(fio.Refusal) as e:
            fio.read_json(tmp_path / name)
        assert e.value.code == "bad_json" and str(tmp_path / name) in e.value.msg, e.value.msg
    assert fio.write_replace(p, "text\n") == fio.sha256_file(p) and not (tmp_path / "rec.json.part").exists()
    assert fio.refused(fio.Refusal("exists", "x.")) == 2 and capsys.readouterr().out == "REFUSED [exists]: x.\n"
    wells = [{"plan_key": "A2", "status": "recorded", "observations": [{"counts": {"620": 1, "665": 2}}]},
             {"plan_key": "B2", "status": "missing", "observations": []}]
    assert fio.reads_of({"complete": True, "wells": wells}) == {"A2": {"620": 1, "665": 2}}

    s = fio.step_dir(tmp_path, 1)
    assert s == tmp_path / "step-01" and fio.journal_read(s) == ([], 0) and fio.step_lock(s).path == s / "run.lock"
    fio.journal_append(s, "upload_sent", mode="practice")
    fio.journal_append(s, "upload_returned", rc=0, verified=True, protocol_id="p1")
    fio.journal_append(s, "start_sent", dispatch_id="d1", mode="real")
    rows, bad = fio.journal_read(s)
    st = fio.journal_state(rows)
    assert [r["seq"] for r in rows] == [1, 2, 3] and bad == 0 and rows[0]["schema"] == fio.SCHEMAS["journal"]
    assert st["frozen"] and st["upload"]["protocol_id"] == "p1" and st["open"]["dispatch_id"] == "d1"
    with (s / fio.JOURNAL).open("ab") as f:
        f.write(b'{"schema": "flexbench.followup_journal/1", "seq": 4, "ev')     # a torn write
    assert fio.journal_read(s)[1] == 1
    fio.journal_append(s, "reconciled", dispatch_id="d1", run_id="r1", mode="real", started_at=None)
    rows, bad = fio.journal_read(s)
    assert bad == 1 and rows[-1]["seq"] == 5 and fio.journal_state(rows)["open"] is None
    with pytest.raises(ValueError):
        fio.journal_append(s, "played")
    with fio.step_lock(s):
        assert (s / "run.lock").exists()

    def state(**closing) -> dict:
        return fio.journal_state([{"event": "start_sent", "dispatch_id": "d"},
                                  {"event": "reconciled", "dispatch_id": "d", **closing}])

    assert not state(run_id="r", mode="practice", started_at="t")["spent"]
    assert state(run_id="r", mode="real", started_at="t")["spent"]
    assert not state(run_id="r", mode="real", started_at=None)["spent"]
    assert state(run_id=None)["runs"] == [] and state(run_id="r")["known_runs"] == {"r"}
    kinds = [{"file": "a/FIXTURE_x.csv"}, {"filename": "FIXTURE_y.json"}, {"run_ids": {"assay": "FIXTURE-R"}},
             {"physical_plate_ids": {"assay": "FIXTURE-A"}}, {"evidence": "fixture"}, {"rows": [{"label": "FIXTURE"}]}]
    assert [len(fio.fixture_markers(k)) for k in kinds] == [1] * 6
    assert fio.fixture_markers({"file": "step-00/intake.json", "label": "x", "run_ids": {"assay": "run-1"}}) == []
    assert fio.evidence_of({}, kinds[4]) == "fixture" and fio.evidence_of({}) == "measured"
    assert (fio.labeled("x", "fixture"), fio.labeled("x", "measured")) == ("[FIXTURE] x", "x")
    assert fio.labeled("why: a.\nb.\r\n", "fixture") == "[FIXTURE] why: a. / b."     # free text: one labeled line
    assert (fio.labeled("e\n\nf", "measured"), fio.labeled("", "fixture")) == ("e / f", "[FIXTURE] ")


def test_every_fsync_is_a_full_fsync_on_macos(tmp_path, monkeypatch):
    """on macOS each fsync of followup_io (write_once, write_replace, journal_append and their
    folders) is followed by F_FULLFSYNC on the same fd, which flushes the drive's cache; an OSError from it is
    ignored. Run on any system: the platform and fcntl are stand-ins here."""
    calls, fail = [], []

    class Fcntl:
        F_FULLFSYNC = 51

        @staticmethod
        def fcntl(fd, op):
            calls.append(("full", fd, op))
            if fail:
                raise OSError("F_FULLFSYNC is not supported here")

    fsync = os.fsync
    monkeypatch.setattr(fio, "_DARWIN", True, raising=False)
    monkeypatch.setattr(fio, "fcntl", Fcntl, raising=False)
    monkeypatch.setattr(os, "fsync", lambda fd: (calls.append(("fsync", fd)), fsync(fd))[1])
    s = tmp_path / "step-01"
    fio.write_once(tmp_path / "a.json", {"a": 1})
    fio.write_replace(tmp_path / "b.txt", "b\n")
    fio.journal_append(s, "upload_sent", mode="practice")      # a new journal: the file, then its folder
    fio.journal_append(s, "upload_returned", rc=0)
    fds = [c[1] for c in calls if c[0] == "fsync"]
    assert len(fds) == 7 and calls == [c for fd in fds for c in (("fsync", fd), ("full", fd, 51))], calls
    fail.append(True)
    assert fio.write_replace(tmp_path / "c.txt", "c\n") == fio.sha256_file(tmp_path / "c.txt")
    assert fio.journal_append(s, "start_sent", dispatch_id="d1")["seq"] == 3 and fio.journal_read(s)[1] == 0


def test_journal_rows_are_only_what_journal_append_writes(tmp_path):
    """a line is a row only with schema, seq (an int, its line number counting every line), a
    non-empty at and a known event. A hand-typed row, a deleted or moved row and a blank line are unreadable (robot
    commands then refuse journal_damaged, prepare frozen); journal_append after a torn line still reads back."""
    s = tmp_path / "step-01"
    for event in ("upload_sent", "upload_returned", "start_sent"):
        fio.journal_append(s, event, dispatch_id="d1")
    path = s / fio.JOURNAL
    good = path.read_bytes()
    one, two, three = good.splitlines(keepends=True)
    row = json.loads(one)

    def read(data: bytes) -> tuple[list, int]:
        path.write_bytes(data)
        rows, bad = fio.journal_read(s)
        return [r.get("seq") for r in rows], bad

    assert read(good) == ([1, 2, 3], 0) and read(b"") == ([], 0)
    hand = b'{"event": "reconciled", "dispatch_id": "d1", "run_id": null}\n'     # typed by hand: no schema, seq, at
    assert read(good + hand) == ([1, 2, 3], 1) and fio.journal_state(fio.journal_read(s)[0])["open"]
    assert read(one + three) == ([1], 1) and read(one + three + two) == ([1], 2)     # deleted, then moved
    assert read(one + b"\n" + two + three) == ([1], 3)                              # a blank line is a line
    nan = one.replace(b'"event"', b'"rc": NaN, "event"')
    twice = one.replace(b'"event"', b'"seq": 1, "event"')
    assert nan != one != twice and read(nan) == ([], 1) and read(twice) == ([], 1)
    for edit in ({"seq": True}, {"seq": 1.0}, {"seq": "1"}, {"seq": 2}, {"at": ""}, {"at": None}, {"schema": "x/1"},
                 {"event": "played"}):
        assert read(json.dumps({**row, **edit}).encode() + b"\n") == ([], 1), edit
    for key in ("schema", "seq", "at", "event"):
        assert read(json.dumps({k: v for k, v in row.items() if k != key}).encode() + b"\n") == ([], 1), key
    read(good + b'{"schema": "flexbench.followup_journal/1", "seq": 4, "ev')        # a torn last line
    new = fio.journal_append(s, "start_returned", dispatch_id="d1", rc=0)
    rows, bad = fio.journal_read(s)
    assert (new["seq"], bad, rows[-1], len(path.read_bytes().splitlines())) == (5, 1, new, 5)
    read(good + hand)
    assert fio.journal_append(s, "reconciled", dispatch_id="d1", run_id=None)["seq"] == 5
    assert [r["seq"] for r in fio.journal_read(s)[0]] == [1, 2, 3, 5]


@pytest.mark.slow
def test_engine_record_and_wrong_tip_start(main_plan, tmp_path):
    res, plan = resolved(main_plan)
    plan_path, proto, out = tmp_path / "plan.json", tmp_path / res["protocol_file"], tmp_path / "engine_analysis.json"
    fio.write_replace(plan_path, plan)
    fio.write_replace(proto, fp.render_followup(plan, res))
    rec = fp.engine_record(proto, plan_path, analysis_out=out)
    assert rec["ok"] and rec["engine"]["ok"] and rec["tips"]["ok"], rec
    assert rec["tips"]["engine"] == rec["tips"]["expected"] == PICKS
    assert rec["runtime_parameters"] == {"mount": "left", "dry_run": False, "lift_mm": 0.0}
    assert (rec["pipetting_commands"], rec["engine"]["engine_commands"]) == (68, 142)
    assert rec["engine"]["engine_strokes"] == rec["engine"]["twin_strokes"] == 90
    assert (rec["analysis_file"], rec["analysis_sha256"]) == (out.name, fio.sha256_file(out))
    assert (rec["tag"], rec["protocol_sha256"]) == (res["tag"], fio.sha256_file(proto))
    text = proto.read_text()
    assert text.count('TIP_START = {"t1000": 1, "t200": 1, "t50": 4}') == 1
    wrong = tmp_path / "wrong.py"
    wrong.write_text(text.replace('TIP_START = {"t1000": 1, "t200": 1, "t50": 4}',
                                  'TIP_START = {"t1000": 0, "t200": 0, "t50": 0}'))
    bad = fp.engine_record(wrong, plan_path)
    assert bad["engine"]["ok"] and not bad["tips"]["ok"] and not bad["ok"]
    assert bad["tips"]["engine"][0] == ["A2", "A1"]
