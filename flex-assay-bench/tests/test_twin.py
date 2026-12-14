"""Digital twin export: schema, one timeline for every variant, and the dye
check's flagged wells against each fault's truth wells.
"""
from __future__ import annotations

import json

import pytest

from flexbench import labware as L
from flexbench import dyecheck, twin
from flexbench.design import Config, build
from flexbench.sim import Sim, affected_wells

TWIN_KEYS = {"schema", "id", "title", "subtitle", "assay", "fmt", "protocol_file", "pipette", "main_plate",
             "deck", "liquids", "seconds", "events", "steps", "initial", "variants", "status"}
EVENT_TYPES = {"pick", "aspi", "disp", "mix", "drop", "pause"}   # the names twin/index.html reads


@pytest.fixture
def dye_twin(dye_plan):
    return twin.export(dye_plan, "dye_plate", "protocols/dye_96_p1000.py")


@pytest.fixture
def deep_twin(dye_deep_plan):
    return twin.export(dye_deep_plan, "dye_deepwell", "protocols/dye_96_p1000_deepwell.py")


def _check_schema(tw, plan):
    assert set(tw) == TWIN_KEYS
    assert tw["schema"] == "flexbench.twin/1"
    assert tw["assay"] == plan["assay"] and tw["fmt"] == plan["fmt"] and tw["main_plate"] == plan["plate_lw"]
    assert tw["pipette"] == "flex_8channel_1000"
    assert "Simulated" in tw["status"]
    ev = tw["events"]
    assert ev and {e["type"] for e in ev} <= EVENT_TYPES
    for a, b in zip(ev, ev[1:]):
        assert a["t0"] <= a["t1"] == b["t0"]
    assert tw["seconds"] == ev[-1]["t1"]
    groups = [op for op in plan["ops"] if op["op"] == "group"]
    assert [s["id"] for s in tw["steps"]] == [g["id"] for g in groups]
    assert sum(1 for e in ev if e["type"] == "pick") == len(groups)
    assert "clean" in tw["variants"]
    for v in tw["variants"].values():
        assert {"label", "wells", "tips"} <= set(v)
        assert all(0 <= i < len(ev) for i, _ in v["wells"])
    assert json.loads(json.dumps(tw)) == tw
    assert json.dumps(tw, ensure_ascii=False).isascii()


def test_dye_plate_twin_schema(dye_twin, dye_plan):
    _check_schema(dye_twin, dye_plan)
    assert dye_twin["id"] == "dye_plate" and dye_twin["protocol_file"] == "protocols/dye_96_p1000.py"
    assert {(d["slot"], d["kind"]) for d in dye_twin["deck"]} == {("B2", "plate96"), ("D2", "res12"),
                                                                 ("A1", "tips"), ("A3", "trash")}
    assert dye_twin["liquids"] == [
        {"where": "Reservoir A1", "what": "water", "uL": 10200.0},
        {"where": "Reservoir A3", "what": "dye stock (food dye diluted in water)", "uL": 1400.0},
        {"where": "Reservoir A12", "what": "empty (waste)", "uL": 0}]
    assert sorted(dye_twin["variants"]) == ["clean", "fault1", "fault2", "fault3", "fault4"]
    # the twin clock: robot motion from the timing model plus one short beat for the photo pause
    assert dye_twin["seconds"] == pytest.approx(dye_plan["robot_seconds_nominal"] + twin.PAUSE_SHOW_S, abs=0.1)


def test_dye_plate_twin_flags_exactly_the_truth_wells(dye_twin):
    clean = dye_twin["variants"]["clean"]
    assert clean["flagged"] == clean["truth"] == []
    for key, v in dye_twin["variants"].items():
        if key == "clean":
            continue
        assert v["fault"], key
        assert v["truth"], f"{key} ({v['label']}): the fault changes no visible well"
        assert v["flagged"] == v["truth"], (key, v["label"], v["flagged"], v["truth"])


def test_dye_plate_twin_fault_labels(dye_twin):
    labels = {k: v["label"] for k, v in dye_twin["variants"].items()}
    assert labels == {"clean": "Clean run", "fault1": "Missed carry, row H", "fault2": "Missed water, row C",
                      "fault3": "Missed dye stroke, row E", "fault4": "Missed waste stroke, row B"}
    for key, row in (("fault1", "H"), ("fault2", "C"), ("fault3", "E"), ("fault4", "B")):
        assert all(w[0] == row for w in dye_twin["variants"][key]["truth"])


def test_every_variant_shares_one_timeline(dye_twin):
    """The robot moves the same way with or without a miss: only the wells change."""
    steps = {k: [i for i, _ in v["wells"]] for k, v in dye_twin["variants"].items()}
    tips = {k: [i for i, _ in v["tips"]] for k, v in dye_twin["variants"].items()}
    assert len({tuple(s) for s in steps.values()}) == 1
    assert len({tuple(s) for s in tips.values()}) == 1
    assert dye_twin["variants"]["fault1"]["wells"] != dye_twin["variants"]["clean"]["wells"]


def test_dye_plate_twin_starts_from_the_planned_loads(dye_twin):
    start = {(lw, w): (v, c) for lw, w, v, c in dye_twin["initial"]}
    assert start[("res12", "A1")][0] == 10200.0
    assert start[("res12", "A3")][0] == 1400.0
    assert all(c.startswith("#") and len(c) == 7 for _, c in start.values())


def test_twin_export_is_deterministic(dye_plan):
    a = twin.export(dye_plan, "dye_plate", "protocols/dye_96_p1000.py")
    b = twin.export(dye_plan, "dye_plate", "protocols/dye_96_p1000.py")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


@pytest.mark.parametrize("layout", ["plate", "deep_well"])
def test_twin_truth_agrees_with_the_dye_checks_own_definition(layout):
    """Truth = wells the miss changed visibly on the one plate reading the check saw, as in
    dyecheck.make_dye_case (a second reader() call draws fresh noise and can flip a pale well)."""
    plan = build(Config(assay="dye", dye_layout=layout))
    tw = twin.export(plan, "t", "protocols/t.py")
    for k, (label, fault) in enumerate(twin._dye_faults(plan)):
        faulty = Sim(plan, seed=2026, faults=[fault]).run()
        clean = Sim(plan, seed=2026).run()
        reads, clean_reads = faulty.reader({}), clean.reader({})
        seen = []
        for w in affected_wells(plan, faulty, clean):
            vf, vc = faulty.W[("plate96", w)].vol, clean.W[("plate96", w)].vol
            af, ac = reads[w]["abs"], clean_reads[w]["abs"]
            if abs(vf - vc) > 0.15 * max(vc, 1e-9) or abs(af - ac) > max(0.15 * ac, dyecheck.PALE_FLOOR):
                seen.append(w)
        v = tw["variants"][f"fault{k + 1}"]
        assert v["label"] == label
        assert v["truth"] == sorted(seen, key=L.well_key), label


def test_deep_well_twin_schema(deep_twin, dye_deep_plan):
    """Schema only. flagged == truth is asserted for the in-plate dye layout; in the deep-well
    layout the pale end of a broken series sits near the reader's noise floor, so the check may
    miss a changed well there and flagged == truth is not asserted."""
    _check_schema(deep_twin, dye_deep_plan)
    assert sorted(deep_twin["variants"]) == ["clean", "fault1", "fault2", "fault3", "fault4"]
    assert deep_twin["variants"]["fault4"]["label"] == "Missed stamp, row D"
    for v in deep_twin["variants"].values():
        assert isinstance(v["flagged"], list) and isinstance(v["truth"], list)
    assert {(d["slot"], d["kind"]) for d in deep_twin["deck"]} >= {("C2", "deep96"), ("B2", "plate96")}


def test_assay_twin_has_one_missed_carry_variant():
    plan = build(Config(assay="camp_gs"))
    tw = twin.export(plan, "camp_gs_96", "protocols/camp_gs_96_p1000.py")
    _check_schema(tw, plan)
    assert sorted(tw["variants"]) == ["clean", "fault1"]
    v = tw["variants"]["fault1"]
    assert v["label"] == "Missed carry, row B (test-1)"
    assert "flagged" not in v and v["wells"] != tw["variants"]["clean"]["wells"]


def test_colour_scale():
    assert twin.colour(0.0, {}) == ""
    water = twin.colour(100.0, {"water": 100.0})
    assert water == twin._hex(twin.WATER)
    full = twin.colour(100.0, {"dye": 50.0, "water": 50.0})
    assert full == twin._hex(twin.DYE)
    pale = twin.colour(100.0, {"dye": 0.5, "water": 99.5})
    assert pale not in (water, full)
