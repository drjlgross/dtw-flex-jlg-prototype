"""Plan math: the dyed-water run in both layouts, and every assay plan.

The dye numbers below are what goes on the bench for the dye run: 11 dose levels,
2-fold, 0.5 down to 0.5/1024 of the dye stock, 100 uL in every read well.
"""
from __future__ import annotations

import math

import pytest

from flexbench import labware as L
from flexbench.design import DEAD_RES_UL, WASTE_Z, Config, build

ASSAY_SPECS = [
    ("ip1", "96", "p1000"), ("ip1", "384", "p50"),
    ("camp_gs", "96", "p1000"), ("camp_gs", "384", "p50"),
    ("camp_gi", "96", "p1000"), ("camp_gi", "384", "p50"),
    ("barr", "96", "p1000"),
]

# layout -> (diluent D, carry T, prep volume, stock, buffer) in uL per well
DYE_VOLUMES = {"plate": (100.0, 100.0, 200.0, 100.0, 100.0),
               "deep_well": (120.0, 120.0, 260.0, 130.0, 130.0)}
# layout -> reservoir loads (uL, dead volume included) and troughs left empty
DYE_LOADS = {"plate": ({"A1": 10200.0, "A3": 1400.0}, ["A12"]),
             "deep_well": ({"A1": 12050.0, "A3": 1650.0}, [])}


def _groups(plan):
    return [op for op in plan["ops"] if op["op"] == "group"]


def _layout(plan):
    return plan["config"]["dye_layout"]


# ----------------------------------------------------------------------------- dye: levels

def test_dye_has_11_two_fold_levels_from_half_to_1_1024th(any_dye_plan):
    dose = {w: m for w, m in any_dye_plan["assay_map"].items() if m["kind"] == "dose"}
    levels = sorted({m["final_uM"] for m in dose.values()})
    assert len(dose) == 88
    assert len(levels) == 11
    assert levels[-1] == pytest.approx(0.5, rel=1e-12)
    assert levels[0] == pytest.approx(0.5 / 1024, rel=1e-12)
    for lo, hi in zip(levels, levels[1:]):
        assert hi / lo == pytest.approx(2.0, rel=1e-12)
    assert any_dye_plan["dilution"]["fold"] == 2.0
    assert any_dye_plan["dilution"]["top_col"] == 11


def test_dye_columns_hold_one_level_each_and_column_12_is_a_water_blank(any_dye_plan):
    am = any_dye_plan["assay_map"]
    assert len(am) == 96
    for c in range(1, 12):
        want = 0.5 / 2 ** (11 - c)
        for r in L.ROWS[:8]:
            m = am[f"{r}{c}"]
            assert m["kind"] == "dose"
            assert m["final_uM"] == pytest.approx(want, rel=1e-12), f"{r}{c}"
    for r in L.ROWS[:8]:
        assert am[f"{r}12"] == {"kind": "blank", "compound": "water", "final_uM": 0.0}


def test_dye_hand_standard_is_8_two_fold_wells_from_half(any_dye_plan):
    hs = any_dye_plan["hand_standard"]
    assert [s["well"] for s in hs] == [f"{r}1" for r in "ABCDEFGH"]
    assert [s["fraction_of_stock"] for s in hs] == pytest.approx([0.5 / 2 ** i for i in range(8)])


# ----------------------------------------------------------------------------- dye: volumes

@pytest.mark.parametrize("layout", sorted(DYE_VOLUMES))
def test_dye_dilution_volumes(layout):
    plan = build(Config(assay="dye", dye_layout=layout))
    d = plan["dilution"]
    D, T, V, stock, buf = DYE_VOLUMES[layout]
    assert (d["diluent_uL"], d["carry_uL"], d["prep_volume_uL"], d["stock_uL"], d["buffer_uL"]) == (D, T, V, stock, buf)
    # the 2-fold rule: the carry equals the diluent, and the top well is half stock, half water
    assert T == pytest.approx(D / (d["fold"] - 1.0))
    assert stock == pytest.approx(V * 0.5)
    assert stock + buf == pytest.approx(V)
    assert d["dmso_working_pct"] is None and d["dmso_final_pct"] is None


def test_every_read_well_ends_at_100_uL(any_dye_plan):
    ev = any_dye_plan["expected_volume_uL"]
    assert len(ev) == 96
    assert set(ev.values()) == {100.0}
    assert any_dye_plan["volumes_uL"]["final"] == 100.0


def test_in_plate_strokes_add_up_to_100_uL_per_well(dye_plan):
    """Water D in, carry T in, carry T out: every well of the in-plate series ends where it started."""
    vol = {c: 0.0 for c in range(1, 13)}
    for g in _groups(dye_plan):
        for tr in g["transfers"]:
            if tr["dst"]["lw"] == "plate96":
                vol[tr["dst"]["col"]] += tr["vol"]
            if tr["src"]["lw"] == "plate96":
                vol[tr["src"]["col"]] -= tr["vol"]
    assert vol == {c: 100.0 for c in range(1, 13)}


# ----------------------------------------------------------------------------- dye: reservoir, tips, deck

def test_dye_reservoir_loads(any_dye_plan):
    loads, empty = DYE_LOADS[_layout(any_dye_plan)]
    assert any_dye_plan["reservoir_load_uL"] == loads
    assert {w: r["load_uL"] for w, r in any_dye_plan["reservoir"].items()} == loads
    assert any_dye_plan["reservoir"]["A1"]["contents"] == "water"
    assert any_dye_plan["reservoir"]["A3"]["contents"].startswith("dye stock")
    assert any_dye_plan["reservoir_empty"] == empty


def test_dye_reservoir_loads_follow_from_the_strokes(any_dye_plan):
    """8 nozzles draw from one trough: load = 8 x the per-nozzle draw + dead volume, up to the next 50 uL."""
    drawn = {}
    for g in _groups(any_dye_plan):
        for tr in g["transfers"]:
            if tr["src"]["lw"] == "res12":
                w = L.target_well("res12", tr["src"]["col"])
                drawn[w] = drawn.get(w, 0.0) + 8 * tr["vol"]
    want = {w: math.ceil((v + DEAD_RES_UL) / 50.0) * 50.0 for w, v in drawn.items()}
    assert any_dye_plan["reservoir_load_uL"] == want
    for w, load in want.items():
        assert load <= 15000.0, f"trough {w} over 15 mL"


def test_dye_in_plate_layout_needs_only_a_reservoir_and_one_plate(dye_plan):
    used = {tr[s]["lw"] for g in _groups(dye_plan) for tr in g["transfers"] for s in ("src", "dst")}
    assert used == {"res12", "plate96"}
    assert dye_plan["deck"] == {"trash": "A3", "reservoir": "D2", "read": "B2"}
    assert dye_plan["tip_columns"] == {"t200": 12}
    assert [r["slot"] for r in dye_plan["tip_racks"]] == ["A1"]
    assert dye_plan["pipette"] == "p1000"


def test_dye_deep_well_layout_adds_the_dilution_plate(dye_deep_plan):
    used = {tr[s]["lw"] for g in _groups(dye_deep_plan) for tr in g["transfers"] for s in ("src", "dst")}
    assert used == {"res12", "deep96", "plate96"}
    assert dye_deep_plan["deck"] == {"trash": "A3", "reservoir": "D2", "dilution": "C2", "read": "B2"}
    assert dye_deep_plan["tip_columns"] == {"t200": 14}
    assert [r["slot"] for r in dye_deep_plan["tip_racks"]] == ["A1", "A2"]


def test_dye_in_plate_step_order(dye_plan):
    ops = dye_plan["ops"]
    assert [op["step"] for op in ops] == ["diluent", "compound_prep"] + ["serial_dilution"] * 10 + ["read"]
    assert ops[-1]["op"] == "pause"
    carries = [g for g in _groups(dye_plan) if g["step"] == "serial_dilution"]
    # 11 -> 10, 10 -> 9, ..., 2 -> 1, each with fresh tips (one group = one tip column)
    assert [(g["transfers"][0]["src"]["col"], g["transfers"][0]["dst"]["col"]) for g in carries] == \
        [(c, c - 1) for c in range(11, 1, -1)]
    assert all(len(g["transfers"]) == 1 for g in carries[:-1])
    waste = carries[-1]["transfers"][1]
    assert (waste["src"]["lw"], waste["src"]["col"]) == ("plate96", 1)
    assert (waste["dst"]["lw"], waste["dst"]["col"]) == ("res12", 12)
    assert waste["vol"] == 100.0 and waste["disp_z"] == WASTE_Z


def test_dye_deep_well_step_order(dye_deep_plan):
    steps = [op["step"] for op in dye_deep_plan["ops"]]
    assert steps == ["compound_prep", "compound_prep", "diluent"] + ["serial_dilution"] * 10 + ["stamp", "read"]
    stamp = [g for g in _groups(dye_deep_plan) if g["step"] == "stamp"][0]
    # water blank first, then dye from lowest to highest with one tip set
    assert [(t["src"]["lw"], t["dst"]["col"]) for t in stamp["transfers"]] == \
        [("res12", 12)] + [("deep96", c) for c in range(1, 12)]
    assert {t["vol"] for t in stamp["transfers"]} == {100.0}


def test_dye_strokes_inside_pipette_and_tip_range(any_dye_plan):
    pip = L.PIPETTES[any_dye_plan["pipette"]]
    for g in _groups(any_dye_plan):
        cap = L.TIPS[g["tips"]]["max_ul"]
        for tr in g["transfers"]:
            assert pip["min_ul"] <= tr["vol"] <= cap, (g["id"], tr["vol"])
            for m in ("mix_before", "mix_after"):
                if tr[m]:
                    assert tr[m][1] <= 0.9 * cap, (g["id"], m, tr[m])
            assert 0.5 <= tr["push_out"] <= 5.0


def test_dye_checks_all_pass(any_dye_plan):
    checks = any_dye_plan["checks"]
    names = {c["name"] for c in checks}
    for key in ("tip racks fit the deck", "every stroke inside the pipette and tip range",
                "dead volume respected (no source runs dry)", "no well overfills",
                "final concentrations match the plate map (within 1 percent)", "reservoir troughs under 15 mL"):
        assert key in names
    assert [c for c in checks if not c["ok"]] == []


def test_dye_refuses_other_formats_and_layouts():
    with pytest.raises(ValueError):
        build(Config(assay="dye", fmt="384", pipette="p50"))
    with pytest.raises(ValueError):
        build(Config(assay="dye", dye_layout="tube_rack"))


# ----------------------------------------------------------------------------- assays

@pytest.mark.parametrize("assay,fmt,pip", ASSAY_SPECS)
def test_assay_plan_builds_with_no_blocking_check(assay, fmt, pip):
    plan = build(Config(assay=assay, fmt=fmt, pipette=pip))
    assert plan["checks"]
    blocking = [c for c in plan["checks"] if not c["ok"] and c.get("level", "fail") == "fail"]
    assert blocking == [], blocking
    warns = {c["name"] for c in plan["checks"] if not c["ok"]}
    if assay != "camp_gi":
        assert "forskolin final concentration set" not in warns
    assert plan["robot_seconds_nominal"] > 0
    assert all(r["slot"] for r in plan["tip_racks"])
    # every trough is loaded with something the robot draws and fits a 15 mL well
    assert plan["reservoir"] and all(0 < r["load_uL"] <= 15000 for r in plan["reservoir"].values())


@pytest.mark.parametrize("assay,fmt,pip", ASSAY_SPECS)
def test_assay_dose_levels_and_dmso(assay, fmt, pip):
    plan = build(Config(assay=assay, fmt=fmt, pipette=pip))
    am = plan["assay_map"]
    ref = plan["rows"][0]["compound"]
    levels = sorted({m["final_uM"] for m in am.values() if m.get("kind") == "dose" and m["compound"] == ref})
    n_levels = 11 if assay == "barr" else 10      # barr: 12 tubes, tube 1 = no agonist; HTRF: column 1 = vehicle
    assert len(levels) == n_levels
    assert levels[-1] == pytest.approx(10.0)
    for lo, hi in zip(levels, levels[1:]):
        assert hi / lo == pytest.approx(3.0)
    vehicle = [w for w, m in am.items() if m.get("kind") == "vehicle"]
    assert vehicle and all(am[w]["col"] == 1 or am[w]["role"] == "vehicle" for w in vehicle)
    assert plan["dilution"]["dmso_final_pct"] == pytest.approx(0.5)
    if fmt == "384":
        # two technical wells per dilution well
        assert len([m for m in am.values() if m.get("kind") == "dose" and m["compound"] == ref]) == 2 * 2 * n_levels


def test_unsupported_assay_formats_are_refused():
    with pytest.raises(ValueError):
        build(Config(assay="barr", fmt="384", pipette="p50"))
    with pytest.raises(KeyError):
        build(Config(assay="not_an_assay"))


def test_384_on_the_1000_uL_pipette_is_blocked_by_the_range_check():
    """Negative control: the checks do bite. 3 uL IP-One additions are under the P1000's 5 uL minimum."""
    plan = build(Config(assay="ip1", fmt="384", pipette="p1000"))
    bad = {c["name"]: c for c in plan["checks"] if not c["ok"]}
    assert "every stroke inside the pipette and tip range" in bad
    assert bad["every stroke inside the pipette and tip range"]["level"] == "fail"


def test_build_is_deterministic():
    a = build(Config(assay="camp_gi", fmt="96", pipette="p1000"))
    b = build(Config(assay="camp_gi", fmt="96", pipette="p1000"))
    assert a == b
