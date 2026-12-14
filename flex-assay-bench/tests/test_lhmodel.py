"""Liquid-handling twin: maker data, geometry, controllers, physics directions, scoring. SIMULATED."""
from __future__ import annotations

import math

import numpy as np
import pytest

from flexbench import labware as L
from flexbench import lhmodel as M

DYE = M.Task("dilution", "dye", 100.0, "plate96", fold=2.0, points=11)
UNI = M.Task("uniform", "dye", 100.0, "plate96")


def mean_reward(task, lc, theta=None, n=6):
    return float(np.mean([M.score(task, M.run_plate(task, lc, theta, seed=s))["reward"] for s in range(n)]))


def test_geometry_matches_the_makers_frustum_math():
    from opentrons.protocol_engine.state.inner_well_math_utils import find_height_inner_well_geometry
    from opentrons_shared_data.labware.labware_definition import InnerWellGeometry
    for role in ("plate96", "deep96", "res12"):
        g = M.geometry(role)
        inner = InnerWellGeometry.model_validate({"sections": g.sections})
        for v in (30.0, 100.0, 0.4 * g.max_ul):
            want = find_height_inner_well_geometry(v, inner)
            assert abs(float(g.height(v)) - want) < 0.01, (role, v)
        assert abs(float(g.volume(g.height(150.0))) - 150.0) < 0.5


def test_maker_classes_and_pipette_limits():
    assert M.qmax("t50") == 478.0 and M.qmax("t200") == 716.0 and M.qmax("t1000") == 716.0
    assert M.push_max_ul() == pytest.approx(79.52, abs=0.01)
    water = M.maker_class("water", "t200")
    assert M.by_volume(water["aspirate"]["flowRateByVolume"], 100.0) == 716.0
    gly = M.maker_class("glycerol_50", "t1000")
    assert M.by_volume(gly["aspirate"]["flowRateByVolume"], 100.0) == pytest.approx(100.0)


def test_expert_follows_the_owners_doctrine():
    e = M.EXPERT(UNI)
    assert e.asp_z_mm == 1.0 and e.blowout_frac == pytest.approx(0.1) and e.delay_s == 0.0
    # above the post-dispense surface by 0.8 mm (maker geometry)
    assert e.disp_z_mm == pytest.approx(float(M.geometry("plate96").height(100.0)) + 0.8, abs=0.01)
    d = M.EXPERT(DYE)
    assert d.mix_cycles == 5 and d.mix_frac == pytest.approx(0.6)
    assert d.disp_z_mm < float(M.geometry("plate96").height(100.0))       # in the liquid for carries
    v = M.EXPERT(M.Task("uniform", "viscous", 50.0, "plate96"))
    assert v.delay_s > 0 and v.asp_flow_ul_s < 200                          # the maker's glycerol class
    c = M.EXPERT(M.Task("uniform", "cells", 100.0, "plate96"))
    assert (c.asp_flow_ul_s, c.disp_flow_ul_s) == (L.FLOW["cells"]["aspirate"], L.FLOW["cells"]["dispense"])


def test_maker_default_uses_maker_positions_and_pushout():
    n = M.maker_default(UNI)
    assert n.asp_z_mm == 2.0 and n.disp_z_mm == 2.0
    assert n.blowout_frac == pytest.approx(20.0 / 100.0)          # pushOutByVolume 20 uL for 200 uL tips
    assert n.air_gap_ul == pytest.approx(5.0)


def test_task_validation():
    with pytest.raises(ValueError):
        M.Task("dilution", "dye", 30.0, "plate96").validate()     # too shallow for the liquid margin
    with pytest.raises(ValueError):
        M.Task("uniform", "dye", 300.0, "plate96").validate()     # no room to dispense above the liquid
    with pytest.raises(ValueError):
        M.Task("uniform", "honey", 100.0, "plate96").validate()
    assert M.Task.from_dict(DYE.to_dict()) == DYE


def test_plan_matches_the_dye_layout():
    plan = M.plan_strokes(DYE, M.EXPERT(DYE))
    steps = [s["step"] for s in plan["strokes"]]
    assert steps.count("diluent") == 12 and steps.count("top") == 1 and steps.count("carry") == 10
    assert steps[-1] == "waste" and plan["strokes"][-1]["dst"] == {"lw": "res12", "col": 12}
    assert plan["tips"] == "t200"
    assert sum(s["new_tips"] for s in plan["strokes"]) == 12          # 1 diluent set, top, 10 carries
    assert plan["trough_load_ul"] == {"A1": 10200.0, "A3": 1400.0}   # 8 x 12 x 100 + 600, 8 x 100 + 600


def test_trough_dead_volume_grows_with_aspirate_height():
    low = M.plan_strokes(UNI, M.EXPERT(UNI))["trough_load_ul"]["A1"]
    high = M.plan_strokes(UNI, M.EXPERT(UNI).replace(asp_z_mm=4.0))["trough_load_ul"]["A1"]
    assert high > low


def test_run_plate_is_seeded_and_labelled():
    a = M.run_plate(UNI, M.EXPERT(UNI), seed=3)
    b = M.run_plate(UNI, M.EXPERT(UNI), seed=3)
    assert np.array_equal(a.signal, b.signal)
    assert a.label == "SIMULATED" and a.model == "ASSUMED"
    assert a.tips_used == 8 and a.seconds > 0
    assert np.all(np.isfinite(a.delivered_ul))


def test_expected_plate_recovers_the_dilution():
    p = M.run_plate(DYE, M.EXPERT(DYE), noise=False)
    s = M.score(DYE, p)
    assert s["range_covered"] == 1.0 and abs(s["slope"] - 1.0) < 0.05
    assert max(abs(x) for x in s["log2_error"]) < 0.2
    assert 0.0 <= s["reward"] <= 1.0 and s["label"] == "SIMULATED"


def test_physics_directions():
    th = M.Theta.prior()
    e = M.EXPERT(UNI)
    base = M.run_plate(UNI, e, th, noise=False).delivered_ul.mean()
    # a free dispense high above the liquid leaves a hanging drop: less delivered
    high = M.run_plate(UNI, e.replace(disp_z_mm=8.5, blowout_frac=0.0), th, noise=False).delivered_ul.mean()
    assert high < base
    # aspirating above the remaining liquid draws air
    task = M.Task("dilution", "dye", 100.0, "plate96")
    ok = M.run_plate(task, M.EXPERT(task), th, noise=False)
    bad = M.run_plate(task, M.EXPERT(task).replace(asp_z_mm=4.0), th, noise=False)
    assert M.score(task, bad)["mean_abs_log2_error"] > M.score(task, ok)["mean_abs_log2_error"]
    # no mixing ruins a serial dilution
    unmixed = M.run_plate(task, M.EXPERT(task).replace(mix_cycles=0), th, noise=False)
    assert M.score(task, unmixed)["reward"] < M.score(task, ok)["reward"]
    # viscous liquid at the maximum flow with no delay loses volume (lag)
    vt = M.Task("uniform", "viscous", 100.0, "plate96")
    slow = M.run_plate(vt, M.EXPERT(vt), th, noise=False).delivered_ul.mean()
    fast = M.run_plate(vt, M.EXPERT(vt).replace(asp_flow_ul_s=716.0, delay_s=0.0), th, noise=False).delivered_ul.mean()
    assert fast < slow
    # per-channel bias shows up per row
    tb = th.copy()
    tb.channel_bias[:] = 0.0
    tb.channel_bias[2] = 0.05
    rows = M.run_plate(UNI, e, tb, noise=False).delivered_ul.mean(axis=1)
    assert np.argmax(rows) == 2


def test_expert_beats_maker_defaults_on_the_owners_dye_plate():
    assert mean_reward(DYE, M.EXPERT(DYE)) > mean_reward(DYE, M.maker_default(DYE))


def test_score_is_bounded_and_costs_are_small():
    for task in (UNI, DYE, M.Task("uniform", "water", 500.0, "deep96")):
        for lc in (M.EXPERT(task), M.maker_default(task)):
            s = M.score(task, M.run_plate(task, lc, seed=1))
            assert 0.0 <= s["reward"] <= 1.0
            assert s["cost_time"] + s["cost_tips"] < 0.1


def test_theta_sampling_and_round_trip():
    rng = np.random.default_rng(0)
    draws = [M.Theta.sample(rng) for _ in range(200)]
    assert abs(np.median([t.k_flow for t in draws]) - 1.0) < 0.2
    assert all(0 < t.blowout_eff < 1 for t in draws)
    t = draws[0]
    back = M.Theta.from_dict(t.to_dict())
    assert np.allclose(back.to_vector(), t.to_vector(), atol=1e-6)
    for n in M.NAMES:
        assert math.isclose(M.from_u(n, M.to_u(n, t.get(n))), t.get(n), rel_tol=1e-9, abs_tol=1e-12)
