"""Calibration: reading real plates, identifiability, and parameter recovery on SIMULATED plates."""
from __future__ import annotations

import numpy as np
import pytest

from flexbench import calibrate as C
from flexbench import lhmodel as M

UNI = M.Task("uniform", "dye", 100.0, "plate96")
TRUE_BIAS = np.array([0.02, -0.02, 0.01, -0.01, 0.015, -0.015, 0.0, 0.0])


def truth() -> M.Theta:
    t = M.Theta.prior()
    t.channel_bias = TRUE_BIAS.copy()
    t.k_disp = 2.0
    return t


def designed_plates(theta, seed=0, gain=1.7):
    """Two uniform plates on one reader: dispensed just above the liquid, and high above it (hanging drops)."""
    e = M.EXPERT(UNI)
    return [C.simulate_observation(UNI, e, theta, seed + 1, gain=gain),
            C.simulate_observation(UNI, e.replace(disp_z_mm=8.5, blowout_frac=0.0), theta, seed + 2, gain=gain)]


def test_dye_run_matches_the_committed_dye_protocol():
    task, lc, steps = C.dye_run()
    assert (task.kind, task.liquid, task.volume_ul, task.fold, task.points, task.top_fraction) == \
        ("dilution", "dye", 100.0, 2.0, 11, 0.5)
    assert steps["diluent"].disp_z_mm == 1.0 and steps["carry"].mix_cycles == 5
    assert steps["carry"].asp_flow_ul_s == 80.0 and steps["carry"].disp_flow_ul_s == 120.0
    assert steps["carry"].blowout_frac == pytest.approx(0.05)
    assert steps["waste"].disp_z_mm == 10.0
    plan = M.plan_strokes(task, lc, steps)
    assert plan["tips"] == "t200" and len(plan["strokes"]) == 24


def test_read_plate_csv_in_both_shapes(tmp_path):
    task, lc, steps = C.dye_run()
    p = M.run_plate(task, lc, steps=steps, seed=4)
    vals = p.well_values("signal")
    a = tmp_path / "wells.csv"
    a.write_text("Well,value\n" + "\n".join(f"{w},{v:.5f}" for w, v in vals.items()) + "\n")
    b = tmp_path / "grid.csv"
    rows = ["," + ",".join(str(c) for c in range(1, 13))]
    for r in "ABCDEFGH":
        rows.append(r + "," + ",".join(f"{vals[f'{r}{c}']:.5f}" for c in range(1, 13)))
    b.write_text("\n".join(rows) + "\n")
    for path in (a, b):
        obs = C.read_plate(path)
        g = obs.grid()
        assert np.isfinite(g).all() and obs.task.points == 11
        assert obs.blank() == pytest.approx(float(np.median(p.signal[:, 11])), abs=1e-4)


def test_identifiability_flags_what_one_dilution_plate_cannot_see():
    task, lc, steps = C.dye_run()
    obs = C.simulate_observation(task, lc, M.Theta.prior(), 3, steps)
    r = C.identifiability([obs])
    # the committed dye plate never dispenses high, never runs fast and mixes well: no information there
    for n in ("k_disp", "k_flow", "evap_ul_min", "blowout_eff"):
        assert r[n] > 0.95, n
    assert r["mix_eff"] < 0.9                       # the serial carries say something about mixing
    # adding the designed uniform plates (high dispense) brings in the dispense-height sensitivity
    r2 = C.identifiability([obs, *designed_plates(M.Theta.prior())])
    assert r2["k_disp"] < r["k_disp"] and r2["channel_bias[0]"] < r["channel_bias[0]"]


def test_parameter_recovery_fast():
    plates = designed_plates(truth())
    names = [f"channel_bias[{i}]" for i in range(8)] + ["k_disp"]
    th, iv = C.fit(plates, names=names, n_boot=0)
    assert iv["label"] == "SIMULATED"
    est = th.channel_bias
    assert np.corrcoef(est, TRUE_BIAS)[0, 1] > 0.9
    assert np.max(np.abs((est - est.mean()) - (TRUE_BIAS - TRUE_BIAS.mean()))) < 0.008
    kd = iv["parameters"]["k_disp"]
    assert kd["fitted"] and kd["lo"] <= 2.0 <= kd["hi"]
    assert abs(iv["reader_gain"]["estimate"] - 1.7) < 0.1
    assert 0.7 < iv["noise_scale"] < 1.4            # in the twin's units: the reader's gain is not counted twice
    assert iv["parameters"]["mix_eff"]["fitted"] is False


@pytest.mark.slow
def test_parameter_recovery_with_bootstrap_intervals():
    """4 plates and the parameters they identify, with a bootstrap. These plates only just identify k_disp (ratio
    0.70, the cutoff), so its estimate moves from the prior (1.0) toward the truth (2.0) and stops short of it."""
    plates = designed_plates(truth(), seed=10) + designed_plates(truth(), seed=20)
    th, iv = C.fit(plates, n_boot=8, seed=1)
    fitted = [n for n, e in iv["parameters"].items() if e["fitted"]]
    assert "k_disp" in fitted and "channel_bias[0]" in fitted
    assert iv["method"].startswith("parametric bootstrap")
    kd = iv["parameters"]["k_disp"]
    assert kd["lo"] <= kd["estimate"] <= kd["hi"]
    assert 1.0 < kd["estimate"] < 2.0 and kd["identified_ratio"] > 0.6
    assert 0.7 < iv["noise_scale"] < 1.4
    assert abs(iv["reader_gain"]["estimate"] - 1.7) < 0.05


def test_noise_scale_does_not_carry_the_reader_gain():
    """Read at a gain of 3, the plates give back the noise the twin was drawn with and a k_disp interval that
    holds the truth."""
    plates = [C.simulate_observation(o.task, o.lc, truth(), 700 + i, o.steps, gain=3.0)
              for i, o in enumerate(designed_plates(truth()))]
    names = [f"channel_bias[{i}]" for i in range(8)] + ["k_disp"]
    th, iv = C.fit(plates, names=names, n_boot=0)
    assert abs(iv["reader_gain"]["estimate"] - 3.0) < 0.2
    assert 0.7 < iv["noise_scale"] < 1.4
    kd = iv["parameters"]["k_disp"]
    assert kd["lo"] <= 2.0 <= kd["hi"]


def test_fit_refuses_a_plate_it_cannot_read(tmp_path):
    """A reader file in a layout the reader does not know reads as an empty or partial plate; the fit refuses it
    instead of returning a twin with no noise."""
    with pytest.raises(ValueError, match="not enough data"):
        C.fit([])
    part = tmp_path / "part.csv"
    part.write_text("Well,Value\n" + "".join(f"A{c},0.5\n" for c in range(1, 11)))
    with pytest.raises(ValueError, match="has 10 of its 96 wells with a number"):
        C.fit([C.read_plate(part)], n_boot=0)


def test_fit_does_not_depend_on_the_readers_units():
    """The same plates read at a gain of 1.7 and of 5 give the same parameters and the same noise scale: the reader's
    units never change how much the plates count against the prior."""
    names = [f"channel_bias[{i}]" for i in range(8)] + ["k_disp"]
    a = C.fit(designed_plates(truth()), names=names, n_boot=0)[1]
    b = C.fit(designed_plates(truth(), gain=5.0), names=names, n_boot=0)[1]
    ka, kb = a["parameters"]["k_disp"]["estimate"], b["parameters"]["k_disp"]["estimate"]
    assert abs(ka - kb) < 0.01 * ka
    assert abs(a["noise_scale"] - b["noise_scale"]) < 0.01
    assert abs(b["reader_gain"]["estimate"] - 5.0) < 0.2
