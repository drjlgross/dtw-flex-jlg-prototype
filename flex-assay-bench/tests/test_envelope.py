"""Action envelope: fixed limits, applied by plain code to every liquid class."""
from __future__ import annotations

import json

import numpy as np
import pytest

from flexbench import envelope as V
from flexbench import lhenv as E
from flexbench import lhmodel as M

DYE = M.Task("dilution", "dye", 100.0, "plate96", fold=2.0, points=11)


def test_json_has_a_reason_and_source_for_every_field():
    env = json.loads(V.PATH.read_text())
    assert env["author"] == "Di Hu"
    for plate in ("plate96", "deep96"):
        for f in M.FIELDS:
            e = env["plates"][plate][f]
            assert e["reason"] and e["source"]
    assert env["global"]["liquid_margin_mm"]["value"] == M.LIQUID_MARGIN_MM
    assert env["global"]["push_out_max_ul"]["value"] == pytest.approx(M.push_max_ul(), abs=0.01)


def test_owner_limits():
    env = V.load()
    p = env["plates"]["plate96"]
    assert p["asp_z_mm"]["min"] == 0.8
    assert p["blowout_frac"]["max"] == 0.2
    assert p["delay_s"]["max"] == 2.0
    assert p["mix_cycles"]["max"] == 5


@pytest.mark.parametrize("task", E.DEV_TASKS + E.HIDDEN_TASKS, ids=lambda t: t.label())
def test_expert_is_inside_the_envelope(task):
    assert V.check(M.EXPERT(task), task) == []


def test_guard_clamps_and_explains():
    wild = M.EXPERT(DYE).replace(asp_z_mm=0.1, blowout_frac=0.9, delay_s=9.0, mix_cycles=12,
                                 asp_flow_ul_s=5000.0, air_gap_ul=-3.0)
    lc, viol = V.guard(wild, DYE)
    fields = {v["field"] for v in viol}
    assert {"asp_z_mm", "blowout_frac", "delay_s", "mix_cycles", "asp_flow_ul_s", "air_gap_ul"} <= fields
    assert lc.asp_z_mm == 0.8 and lc.blowout_frac == 0.2 and lc.delay_s == 2.0 and lc.mix_cycles == 5
    assert lc.asp_flow_ul_s == 716.0 and lc.air_gap_ul == 0.0
    assert all(v["reason"] for v in viol)
    assert V.check(lc, DYE) == []                      # a guarded class passes the guard


def test_liquid_margin_caps_the_aspirate_height_in_dilution_wells():
    lc, viol = V.guard(M.EXPERT(DYE).replace(asp_z_mm=4.5), DYE)
    h = float(M.geometry("plate96").height(DYE.volume_ul))
    assert lc.asp_z_mm == pytest.approx(round(h - 0.5, 3))
    assert any(v["field"] == "asp_z_mm" for v in viol)


def test_dilutions_always_mix_and_uniform_fills_may_not():
    lc, _ = V.guard(M.EXPERT(DYE).replace(mix_cycles=0), DYE)
    assert lc.mix_cycles >= 2
    small = M.Task("uniform", "dmso", 20.0, "plate96")
    lc, viol = V.guard(M.EXPERT(small).replace(mix_cycles=3, mix_frac=0.5), small)
    assert lc.mix_cycles == 0 and any(v["field"] == "mix_cycles" for v in viol)


def test_guard_handles_non_numbers_and_is_deterministic():
    bad = M.EXPERT(DYE).replace(disp_z_mm=float("nan"))
    lc, viol = V.guard(bad, DYE)
    assert lc.disp_z_mm == M.EXPERT(DYE).disp_z_mm and viol[0]["source"] == "guard"
    rng = np.random.default_rng(0)
    for _ in range(50):
        a = rng.uniform(-3, 3, E.ACTION_DIM)
        raw = E.apply_residual(DYE, a)
        once = V.guard(raw, DYE)
        assert once == V.guard(raw, DYE)
        assert V.check(once[0], DYE) == []


def test_push_out_never_exceeds_the_plunger_travel():
    big = M.Task("uniform", "water", 600.0, "deep96")
    lc, _ = V.guard(M.EXPERT(big).replace(blowout_frac=0.2), big)
    assert lc.blowout_frac * 600.0 <= M.push_max_ul() + 1e-6


def test_describe_lists_every_numeric_field():
    rows = V.describe(DYE, M.EXPERT(DYE))
    assert {r["field"] for r in rows} == set(V.NUMERIC)
    assert all(r["min"] <= r["max"] for r in rows)
