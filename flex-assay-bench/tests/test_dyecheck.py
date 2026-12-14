"""Dye check: inject one missed stroke, then find it from the plate image alone.

The milestone case is called exactly as `python -m flexbench milestone` does
(seed 2026, a missed serial-dilution carry).
"""
from __future__ import annotations

import pytest

from flexbench import dyecheck
from flexbench import labware as L
from flexbench.sim import Sim, nominal_run

MILESTONE_SEED = 2026


def _milestone(plan, seed=MILESTONE_SEED, step="serial_dilution"):
    case = dyecheck.make_dye_case(plan, seed, step=step)
    found = dyecheck.find_fault(plan, case["reads"], case["camera"])
    return case, found, dyecheck.score_dye(case, found)


def test_milestone_fault_is_found_with_f1_1(any_dye_plan):
    case, found, sc = _milestone(any_dye_plan)
    assert case["fault"]["step"] == "serial_dilution"
    assert case["affected"], "the injected miss must change something visible"
    assert found["suspect_wells"] == case["affected"]
    assert sc == {"detected": True, "precision": 1.0, "recall": 1.0, "f1": 1.0,
                  "n_affected": len(case["affected"]), "n_flagged": len(case["affected"])}
    row = L.ROWS[case["fault"]["channel"]]
    assert all(w[0] == row for w in case["affected"]), "one nozzle misses: one row changes"
    assert found["rationale"] != "nothing stands out"


def test_milestone_case_in_the_plate_layout(dye_plan):
    """The case the report shows for the dye run's layout."""
    case, found, sc = _milestone(dye_plan)
    assert case["fault"]["where"] == ("serial dilution: nozzle 8 (row H) missed the carry from plate "
                                      "column 10 to plate column 9")
    assert case["affected"] == ["H5", "H6", "H7", "H8", "H9", "H10"]
    assert sc["f1"] == 1.0


def test_milestone_case_is_deterministic(dye_plan):
    a, fa, _ = _milestone(dye_plan)
    b, fb, _ = _milestone(dye_plan)
    assert a["fault"] == b["fault"]
    assert a["reads"] == b["reads"] and a["camera"] == b["camera"] and a["events"] == b["events"]
    assert fa == fb


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_any_step_miss_is_found(any_dye_plan, seed):
    case, found, sc = _milestone(any_dye_plan, seed=seed, step=None)
    if case["affected"]:
        assert sc["recall"] == 1.0, (case["fault"]["where"], case["affected"], found["suspect_wells"])
        assert sc["f1"] >= 0.8
    else:
        assert found["suspect_wells"] == []


def test_small_sweep_keeps_clean_false_positives_low(any_dye_plan):
    sw = dyecheck.sweep(any_dye_plan, n=40, clean_n=40)
    assert sw["n"] == 40 and sw["clean_n"] == 40
    assert sum(v["n"] for v in sw["by_step"].values()) == 40
    assert sw["clean_fp"] <= 2, sw           # at most 5 percent of clean runs raise an alarm
    for step, v in sw["by_step"].items():
        assert v["mean_f1"] >= 0.9, (step, v)
    assert sum(v["perfect"] for v in sw["by_step"].values()) >= 0.8 * sw["n"], sw


def test_noise_free_run_raises_no_alarm(any_dye_plan):
    sim = nominal_run(any_dye_plan)
    found = dyecheck.find_fault(any_dye_plan, sim.reader({}), sim.camera(lws=("plate96", "deep96")))
    assert found == {"suspect_wells": [], "rationale": "nothing stands out"}


def test_an_empty_well_is_flagged_by_the_camera(dye_plan):
    sim = Sim(dye_plan, seed=8).run()
    cam = sim.camera(lws=("plate96",))
    cam["plate96"]["D6"] = 0.0
    found = dyecheck.find_fault(dye_plan, sim.reader({}), cam)
    assert "D6" in found["suspect_wells"]
    assert "D6 camera 0 uL" in found["rationale"]


def test_score_dye_arithmetic():
    case = {"affected": ["A1", "A2"]}
    assert dyecheck.score_dye(case, {"suspect_wells": ["A2", "B2"]}) == {
        "detected": True, "precision": 0.5, "recall": 0.5, "f1": 0.5, "n_affected": 2, "n_flagged": 2}
    assert dyecheck.score_dye(case, {"suspect_wells": []})["f1"] == 0.0
    clean = dyecheck.score_dye({"affected": []}, {"suspect_wells": []})
    assert clean["detected"] and clean["f1"] == 1.0
    false_alarm = dyecheck.score_dye({"affected": []}, {"suspect_wells": ["C3"]})
    assert not false_alarm["detected"] and false_alarm["precision"] == 0.0


def test_describe_names_nozzle_row_and_columns():
    site = {"channel": 2, "step": "diluent", "src": {"lw": "res12", "col": 1, "off": 0},
            "dst": {"lw": "plate96", "col": 7, "off": 0}}
    assert dyecheck.describe(site) == ("diluent: nozzle 3 (row C) missed the water stroke from the water "
                                       "trough to plate column 7")
    site = {"channel": 1, "step": "serial_dilution", "src": {"lw": "plate96", "col": 1, "off": 0},
            "dst": {"lw": "res12", "col": 12, "off": 0}}
    assert dyecheck.describe(site) == ("serial dilution: nozzle 2 (row B) missed the waste stroke from plate "
                                       "column 1 to the waste trough")


def test_asking_for_a_step_the_layout_does_not_have_is_a_clear_error(dye_plan):
    """The in-plate layout has no stamp: say so instead of failing inside random.choice."""
    with pytest.raises(ValueError, match="stamp"):
        dyecheck.make_dye_case(dye_plan, 1, step="stamp")
