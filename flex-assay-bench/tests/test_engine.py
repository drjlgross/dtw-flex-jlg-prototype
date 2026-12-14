"""The Opentrons engine's commands against what the twin replays (flexbench.engine).

Fast tests use a small hand-built analysis in the engine's JSON shape. The slow tests run
`opentrons analyze` on the committed dye protocol: once as written (every stroke must match),
once with "Raise heights (mm)" set, and once with one well changed on purpose (the check must
catch it)."""
from __future__ import annotations

import json

import pytest

from flexbench import engine, ingest, protocols
from flexbench.design import Config, build

PLATE_DEPTH = 10.67   # corning_96_wellplate_360ul_flat
RES_DEPTH = 26.85     # nest_12_reservoir_15ml


def _load(lid, load_name, slot, depths):
    return {"commandType": "loadLabware", "params": {"loadName": load_name, "location": {"slotName": slot}},
            "result": {"labwareId": lid, "definition": {"wells": {w: {"depth": d} for w, d in depths.items()}}}}


def _stroke(t, lid, well, vol, flow, origin, z, push=None):
    p = {"labwareId": lid, "wellName": well, "volume": vol, "flowRate": flow,
         "wellLocation": {"origin": origin, "offset": {"x": 0.0, "y": 0.0, "z": z}}}
    if push is not None:
        p["pushOut"] = push
    return {"commandType": t, "params": p}


@pytest.fixture
def small_analysis():
    """Load the dye deck, then one group: a tip, water from the reservoir into plate A1, a 2-cycle mix, a drop, a pause."""
    cmds = [
        {"commandType": "home", "params": {}},
        _load("tips", "opentrons_flex_96_filtertiprack_200ul", "A1", {"A1": 95.6}),
        _load("res", "nest_12_reservoir_15ml", "D2", {"A1": RES_DEPTH}),
        _load("plt", "corning_96_wellplate_360ul_flat", "B2", {"A1": PLATE_DEPTH}),
        {"commandType": "comment", "params": {"message": "g001 diluent: water"}},
        {"commandType": "pickUpTip", "params": {"labwareId": "tips", "wellName": "A1"}},
        _stroke("aspirate", "res", "A1", 100.0, 80.0, "top", 1.0 - RES_DEPTH),      # 1 mm above the floor, given from the top
        _stroke("dispense", "plt", "A1", 100.0, 120.0, "bottom", 1.0, push=5.0),   # the same height given from the bottom
        _stroke("aspirate", "plt", "A1", 120.0, 80.0, "bottom", 1.0),
        _stroke("dispense", "plt", "A1", 120.0, 120.0, "bottom", 1.0, push=0.0),
        _stroke("aspirate", "plt", "A1", 120.0, 80.0, "bottom", 1.0),
        _stroke("dispense", "plt", "A1", 120.0, 120.0, "bottom", 1.0, push=0.0),
        {"commandType": "moveToAddressableAreaForDropTip", "params": {}},
        {"commandType": "dropTipInPlace", "params": {}},
        {"commandType": "waitForResume", "params": {"message": "Take the plate off the deck."}},
    ]
    return {"result": "ok", "errors": [], "commands": cmds, "labware": [], "pipettes": []}


def _events(lift_z=1.0):
    g = {"group": "g001", "step": "diluent"}
    return [
        {"commandType": "pickUpTip", "params": {**g, "tipRack": "t200"}},
        {"commandType": "aspirate", "params": {**g, "labware": "res12", "wellName": "A1", "volume": 100.0,
                                               "flowRate": 80.0, "z": lift_z}},
        {"commandType": "dispense", "params": {**g, "labware": "plate96", "wellName": "A1", "volume": 100.0,
                                               "flowRate": 120.0, "z": lift_z, "pushOut": 5.0}},
        {"commandType": "mix", "params": {"group": "g001", "labware": "plate96", "column": 1, "off": 0,
                                          "volume": 120.0, "repetitions": 2}},
        {"commandType": "dropTipInPlace", "params": {"group": "g001"}},
        {"commandType": "waitForResume", "params": {"message": "Take the plate off the deck.", "step": "read"}},
    ]


def test_engine_strokes_read_labware_roles_heights_and_step_comments(root, small_analysis):
    strokes, groups = engine.engine_strokes(small_analysis, root / "protocols" / "dye_96_p1000.py")
    assert groups == ["g001"]
    assert strokes[0] == ("pickUpTip", "t200")
    assert strokes[1] == ("aspirate", "res12", "A1", 100.0, 80.0, 1.0)            # from the top: depth + offset
    assert strokes[2] == ("dispense", "plate96", "A1", 100.0, 120.0, 1.0, 5.0)    # from the bottom: the offset
    assert strokes[-2:] == [("dropTip",), ("pause", "Take the plate off the deck.")]


def test_the_twin_and_the_small_analysis_agree_and_a_mix_expands_into_cycles(root, small_analysis):
    eng, _ = engine.engine_strokes(small_analysis, root / "protocols" / "dye_96_p1000.py")
    tw, groups = engine.twin_strokes(_events())
    assert groups == ["g001"]
    assert [s[0] for s in tw[3:7]] == ["mix aspirate", "mix dispense"] * 2
    assert engine.compare(eng, tw) == []


def test_compare_catches_a_moved_well_a_changed_height_and_a_missing_stroke(root, small_analysis):
    path = root / "protocols" / "dye_96_p1000.py"
    tw, _ = engine.twin_strokes(_events())
    moved = json.loads(json.dumps(small_analysis))
    moved["commands"][7]["params"]["wellName"] = "A2"
    d = engine.compare(engine.engine_strokes(moved, path)[0], tw)
    assert [x["index"] for x in d] == [2] and d[0]["engine"][2] == "A2" and d[0]["twin"][2] == "A1"
    lower = json.loads(json.dumps(small_analysis))
    lower["commands"][6]["params"]["wellLocation"]["offset"]["z"] -= 0.5
    d = engine.compare(engine.engine_strokes(lower, path)[0], tw)
    assert [x["index"] for x in d] == [1] and d[0]["engine"][5] == 0.5
    short = json.loads(json.dumps(small_analysis))
    del short["commands"][-1]
    d = engine.compare(engine.engine_strokes(short, path)[0], tw)
    assert d == [{"index": len(tw) - 1, "engine": None, "twin": tw[-1]}]


def test_raised_heights_move_aspirates_and_dispenses_but_the_mix_is_not_compared_on_height(root, small_analysis):
    path = root / "protocols" / "dye_96_p1000.py"
    raised = json.loads(json.dumps(small_analysis))
    for c in raised["commands"]:
        if c["commandType"] in ("aspirate", "dispense"):
            c["params"]["wellLocation"]["offset"]["z"] += 1.5
    eng, _ = engine.engine_strokes(raised, path)
    assert engine.compare(eng, engine.twin_strokes(_events(), lift=1.5)[0]) == []
    assert engine.compare(eng, engine.twin_strokes(_events())[0])        # without the lift they differ


def test_the_engines_commands_in_run_log_shape_split_by_step(tmp_path, small_analysis):
    for i, c in enumerate(small_analysis["commands"]):
        c.update(status="succeeded", startedAt=f"2026-01-15T21:00:{i:02d}Z", completedAt=f"2026-01-15T21:00:{i:02d}.5Z")
    log = engine.as_run_log(small_analysis, "r1")
    assert log["data"]["id"] == "r1" and log["commands"]["meta"]["totalLength"] == len(small_analysis["commands"])
    assert all("result" not in c for c in log["commands"]["data"])    # robot-server summaries carry none
    p = tmp_path / "r1.json"
    p.write_text(json.dumps(log))
    parsed = ingest.parse_run_log(p)
    assert set(parsed["per_step"]) == {"diluent"} and parsed["failed"] == []


def test_bad_inputs_are_refused(tmp_path):
    other = tmp_path / "other.py"
    other.write_text("def run(ctx):\n    pass\n")
    with pytest.raises(ValueError, match="not a flexbench protocol"):
        engine.protocol_constants(other)
    with pytest.raises(ValueError, match="origin"):
        engine._height({"A1": 10.0}, "A1", {"origin": "center", "offset": {"z": 0.0}})


def test_file_names_follow_the_specs():
    names = [protocols.file_name(a, f, p, part) for a, f, p, _d, part, _x in protocols.SPECS]
    assert "dye_96_p1000.py" in names and "dye_96_p1000_deepwell.py" in names and "barr_96_p1000_day2.py" in names
    assert len(set(names)) == len(names)


# ----------------------------------------------------------------------------- opentrons analyze

def _need_engine():
    pytest.importorskip("opentrons.cli.analyze")


@pytest.mark.slow
def test_the_committed_dye_protocol_matches_the_twin_stroke_for_stroke(root):
    _need_engine()
    row = engine.check(root / "protocols" / "dye_96_p1000.py", build(Config(assay="dye")))
    assert row["diffs"] == [] and row["lift_diffs"] == [] and row["groups_match"]
    assert row["engine_strokes"] == row["twin_strokes"] > 100
    assert row["ingest_steps"] == ["compound_prep", "diluent", "serial_dilution"] and row["ok"]


@pytest.mark.slow
def test_a_well_changed_in_the_protocol_is_caught(root, tmp_path):
    _need_engine()
    text = (root / "protocols" / "dye_96_p1000.py").read_text()
    old = '"src":{"lw":"plate96","well":"A11"},"dst":{"lw":"plate96","well":"A10"}'
    assert text.count(old) == 1
    bad = tmp_path / "dye_96_p1000.py"
    bad.write_text(text.replace(old, old.replace('"well":"A10"', '"well":"A9"')))
    row = engine.check(bad, build(Config(assay="dye")), lift_mm=0)
    assert not row["ok"] and row["diffs"]
    first = row["diffs"][0]
    assert first["engine"][0] == "dispense" and first["engine"][2] == "A9" and first["twin"][2] == "A10"
