"""The seeded simulator: same seed, same run; nominal mode lands on the plan.

`_ledger` re-derives every well from the plan's strokes alone (8 nozzles, no
error, perfect mixing), so the simulator is checked against the plan, not
against itself.
"""
from __future__ import annotations

import copy
from collections import defaultdict

import pytest

from flexbench import labware as L
from flexbench.checks import finalize
from flexbench.design import DEAD_RES_UL, Config, build
from flexbench.sim import Sim, affected_wells, eligible_fault_sites, nominal_run

ASSAY_SPECS = [
    ("ip1", "96", "p1000"), ("ip1", "384", "p50"),
    ("camp_gs", "96", "p1000"), ("camp_gs", "384", "p50"),
    ("camp_gi", "96", "p1000"), ("camp_gi", "384", "p50"),
    ("barr", "96", "p1000"),
]


def _wells(lw, loc):
    return [(lw, L.well_name(lw, ch, loc["col"], loc["off"])) for ch in range(8)]


def _ledger(plan):
    """Volume and dye per well from the strokes, plus the liquid under the tip at every mix."""
    vol, dye = defaultdict(float), defaultdict(float)
    for w, v in plan["reservoir_load_uL"].items():
        vol[("res12", w)] = v
        dye[("res12", w)] = v if plan["assay"] == "dye" and w == "A3" else 0.0
    for w, v in plan.get("source_load_uL", {}).items():
        vol[("pcr96", w)] = v
    if plan.get("standards_load_uL"):
        for r in L.ROWS[:8]:
            vol[("deep96", f"{r}12")] = plan["standards_load_uL"]
    mixes = []
    for op in plan["ops"]:
        if op["op"] != "group":
            continue
        for tr in op["transfers"]:
            src, dst = _wells(tr["src"]["lw"], tr["src"]), _wells(tr["dst"]["lw"], tr["dst"])
            if tr["mix_before"]:
                mixes += [(op["id"], s, tr["mix_before"][1], vol[s]) for s in dict.fromkeys(src)]
            for s, d in zip(src, dst):
                v = tr["vol"]
                frac = dye[s] / vol[s] if vol[s] > 0 else 0.0
                vol[s] -= v
                dye[s] -= v * frac
                vol[d] += v
                dye[d] += v * frac
            if tr["mix_after"]:
                mixes += [(op["id"], d, tr["mix_after"][1], vol[d]) for d in dict.fromkeys(dst)]
    return vol, dye, mixes


def _state(sim):
    return {k: (w.vol, dict(w.s)) for k, w in sim.W.items()}


# ----------------------------------------------------------------------------- determinism

def test_same_seed_same_run(any_dye_plan):
    a = Sim(any_dye_plan, seed=11).run()
    b = Sim(any_dye_plan, seed=11).run()
    assert a.events == b.events
    assert _state(a) == _state(b)
    assert a.reader({}) == b.reader({})
    assert a.camera() == b.camera()


def test_another_seed_another_run(any_dye_plan):
    a = Sim(any_dye_plan, seed=11).run()
    b = Sim(any_dye_plan, seed=12).run()
    assert a.events == b.events                 # the robot moves the same way
    assert a.reader({}) != b.reader({})         # pipetting and reader noise differ
    assert a.camera() != b.camera()


def test_same_seed_same_assay_readout():
    plan = build(Config(assay="ip1"))
    truths = {r["compound"]: {"ec50_uM": 0.05, "emax": 1.0, "hill": 1.0} for r in plan["rows"]}
    a = Sim(plan, seed=3).run()
    b = Sim(plan, seed=3).run()
    assert a.reader(truths) == b.reader(truths)
    assert a.camera() == b.camera()


def test_nominal_mode_ignores_the_seed(dye_plan):
    a = Sim(dye_plan, seed=1, nominal=True).run()
    b = Sim(dye_plan, seed=2, nominal=True).run()
    assert _state(a) == _state(b)
    assert a.reader({}) == b.reader({})
    assert a.camera() == b.camera()
    assert set(a.camera()["plate96"].values()) == {100.0}


# ----------------------------------------------------------------------------- nominal run vs plan

def test_nominal_run_matches_the_stroke_ledger(any_dye_plan):
    vol, dye, _ = _ledger(any_dye_plan)
    sim = nominal_run(any_dye_plan)
    assert sim.underflows == []
    for key, v in vol.items():
        x = sim.W[key]
        assert x.vol == pytest.approx(v, abs=1e-6), key
        assert x.s.get("dye", 0.0) == pytest.approx(dye[key], rel=1e-9, abs=1e-9), key


def test_nominal_run_lands_every_read_well_on_plan(any_dye_plan):
    sim = nominal_run(any_dye_plan)
    for w, m in any_dye_plan["assay_map"].items():
        x = sim.W[("plate96", w)]
        assert x.vol == pytest.approx(100.0, abs=1e-9), w
        assert x.s.get("dye", 0.0) / x.vol == pytest.approx(m["final_uM"], rel=1e-9, abs=1e-12), w
    assert sim.robot_seconds() == pytest.approx(any_dye_plan["robot_seconds_nominal"], abs=0.05)


def test_nominal_run_leaves_the_dead_volume_in_each_trough(any_dye_plan):
    sim = nominal_run(any_dye_plan)
    for w in any_dye_plan["reservoir"]:
        left = sim.W[("res12", w)].vol
        assert DEAD_RES_UL - 1e-6 <= left < DEAD_RES_UL + 50.0, (w, left)
    if any_dye_plan["config"]["dye_layout"] == "plate":
        # column 1's extra 100 uL per nozzle goes to the empty waste trough
        assert sim.W[("res12", "A12")].vol == pytest.approx(800.0)


def test_nominal_log_follows_the_ops(any_dye_plan):
    plan = any_dye_plan
    want = []
    for op in plan["ops"]:
        if op["op"] == "pause":
            want.append(("waitForResume", op["step"]))
            continue
        want.append(("pickUpTip", op["id"], op["tips"]))
        for tr in op["transfers"]:
            s, d = tr["src"], tr["dst"]
            if tr["mix_before"]:
                want.append(("mix", op["id"], s["lw"], s["col"], *tr["mix_before"]))
            want.append(("aspirate", op["id"], s["lw"], L.target_well(s["lw"], s["col"], s["off"]), tr["vol"]))
            want.append(("dispense", op["id"], d["lw"], L.target_well(d["lw"], d["col"], d["off"]), tr["vol"]))
            if tr["mix_after"]:
                want.append(("mix", op["id"], d["lw"], d["col"], *tr["mix_after"]))
        want.append(("dropTipInPlace", op["id"]))
    got = []
    for e in nominal_run(plan).events:
        p, ct = e["params"], e["commandType"]
        if ct == "waitForResume":
            got.append((ct, p["step"]))
        elif ct == "pickUpTip":
            got.append((ct, p["group"], p["tipRack"]))
        elif ct == "mix":
            got.append((ct, p["group"], p["labware"], p["column"], p["repetitions"], p["volume"]))
        elif ct in ("aspirate", "dispense"):
            got.append((ct, p["group"], p["labware"], p["wellName"], p["volume"]))
        else:
            got.append((ct, p["group"]))
    assert got == want
    assert sum(1 for g in got if g[0] == "pickUpTip") == sum(plan["tip_columns"].values())


def test_nominal_log_is_one_contiguous_timeline(any_dye_plan):
    ev = nominal_run(any_dye_plan).events
    assert ev[0]["startedAt"] == 0.0
    for a, b in zip(ev, ev[1:]):
        assert a["completedAt"] >= a["startedAt"]
        assert b["startedAt"] == a["completedAt"]   # the dye run's only pause has no off-deck time
    assert all(e["status"] == "succeeded" for e in ev)


def test_mixes_stay_below_the_liquid_in_the_well(any_dye_plan):
    """A mix larger than the liquid in the well pulls air: bubbles and a wrong volume."""
    _, _, mixes = _ledger(any_dye_plan)
    assert mixes
    for gid, well, mix_vol, liquid in mixes:
        assert mix_vol < liquid, (gid, well, mix_vol, liquid)


@pytest.mark.parametrize("assay,fmt,pip", ASSAY_SPECS)
def test_nominal_assay_wells_see_the_planned_concentration(assay, fmt, pip):
    plan = build(Config(assay=assay, fmt=fmt, pipette=pip))
    sim = nominal_run(plan)
    assert sim.underflows == []
    vol, _, mixes = _ledger(plan)
    for key, v in vol.items():
        assert sim.W[key].vol == pytest.approx(v, abs=1e-6), key
    for gid, well, mix_vol, liquid in mixes:
        assert mix_vol < liquid, (gid, well, mix_vol, liquid)
    snap = sim.snapshots[plan["conc_snapshot"]]
    n = 0
    for w, m in plan["assay_map"].items():
        if m.get("kind") != "dose":
            continue
        svol, spec = snap[f"{plan['plate_lw']}:{w}"]
        got = sum(a for k, a in spec.items() if k.startswith("cmp:")) / svol
        assert got == pytest.approx(m["final_uM"], rel=1e-4), w
        assert spec["dmso"] / svol * 100.0 == pytest.approx(0.5, abs=1e-4), w
        n += 1
    assert n > 0


# ----------------------------------------------------------------------------- faults

def test_a_missed_stroke_changes_wells_not_the_robot_log(dye_plan):
    # g004 = the carry from column 10 to 9; channel 7 = row H
    fault = {"type": "missed_transfer", "group": "g004", "transfer": 0, "channel": 7}
    clean = Sim(dye_plan, seed=5).run()
    faulty = Sim(dye_plan, seed=5, faults=[fault]).run()
    assert faulty.events == clean.events        # the Flex log cannot say which nozzle missed
    assert set(affected_wells(dye_plan, faulty, clean)) == {f"H{c}" for c in range(1, 11)}
    assert faulty.W[("plate96", "H9")].vol == pytest.approx(0.0, abs=5.0)
    assert faulty.W[("plate96", "H10")].vol == pytest.approx(200.0, rel=0.1)


def test_eligible_fault_sites_cover_every_nozzle_of_every_stroke(any_dye_plan):
    steps = tuple(dict.fromkeys(op["step"] for op in any_dye_plan["ops"] if op["op"] == "group"))
    sites = eligible_fault_sites(any_dye_plan, steps=steps)
    n_strokes = sum(len(op["transfers"]) for op in any_dye_plan["ops"] if op["op"] == "group")
    assert len(sites) == 8 * n_strokes
    assert {s["channel"] for s in sites} == set(range(8))


# ----------------------------------------------------------------------------- checks bite

def test_checks_catch_a_wrong_carry_volume(dye_plan):
    plan = copy.deepcopy(dye_plan)
    g = next(op for op in plan["ops"] if op["op"] == "group" and op["step"] == "serial_dilution")
    g["transfers"][0]["vol"] = 80.0
    finalize(plan)
    bad = {c["name"] for c in plan["checks"] if not c["ok"]}
    assert "final concentrations match the plate map (within 1 percent)" in bad


def test_a_short_trough_shows_up_as_an_underflow(dye_plan):
    plan = copy.deepcopy(dye_plan)
    plan["reservoir_load_uL"]["A1"] = 5000.0
    sim = nominal_run(plan)
    assert sim.underflows
    assert {(u["lw"], u["well"]) for u in sim.underflows} == {("res12", "A1")}


def _stroke(plan, step, dst_col):
    g = next(op for op in plan["ops"] if op["op"] == "group" and op["step"] == step
             and any(tr["dst"]["col"] == dst_col for tr in op["transfers"]))
    return next(tr for tr in g["transfers"] if tr["dst"]["col"] == dst_col)


def test_a_well_that_ends_overfilled_fails_its_check(dye_plan):
    plan = copy.deepcopy(dye_plan)
    _stroke(plan, "diluent", 12)["vol"] = 380.0     # the blank column: 380 uL in a 360 uL well
    finalize(plan)
    bad = {c["name"] for c in plan["checks"] if not c["ok"]}
    assert "no well overfills" in bad


def test_a_well_that_overfills_mid_run_fails_its_check(dye_plan):
    """Column 10 holds water + the carry from 11 before its own carry leaves: 180 + 190 = 370 uL
    in a 360 uL well, though it ends at 270 uL. Every stroke stays inside the 200 uL tip."""
    plan = copy.deepcopy(dye_plan)
    _stroke(plan, "diluent", 10)["vol"] = 180.0
    _stroke(plan, "serial_dilution", 10)["vol"] = 190.0
    finalize(plan)
    bad = {c["name"] for c in plan["checks"] if not c["ok"]}
    assert "every stroke inside the pipette and tip range" not in bad
    assert "no well overfills" in bad
