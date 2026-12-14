"""Checks added while getting ready for the first real run: the raise-heights setting,
plate-order well lists, scoring of invalid answers, hung model commands and plate-reader grids."""
from __future__ import annotations

import sys

import pytest

from flexbench import bench, ingest, policies, score
from flexbench import labware as L
from flexbench.design import Config, build
from flexbench.render_flex import render


@pytest.fixture(scope="module")
def camp_gs_cases():
    return bench.make_cases(["camp_gs"], [101])


def test_protocol_offers_raise_heights_and_applies_it_everywhere():
    text = render(build(Config(assay="dye")))
    assert 'add_float(variable_name="lift_mm"' in text
    assert "maximum=3.0" in text and "default=0.0" in text
    assert text.count('.bottom(tr["asp_z"] + lift)') == 3
    assert text.count('.bottom(tr["disp_z"] + lift)') == 1
    # no bottom-referenced height is left without the lift
    assert '.bottom(tr["asp_z"])' not in text and '.bottom(tr["disp_z"])' not in text


def test_well_key_sorts_in_plate_order():
    assert sorted(["H10", "H5", "H9", "A12", "A2"], key=L.well_key) == ["A2", "A12", "H5", "H9", "H10"]
    assert sorted(["standards:B1", "standards:A10", "standards:A2"], key=L.well_key) == \
        ["standards:A2", "standards:A10", "standards:B1"]


def test_invalid_call_scores_zero_on_every_metric(camp_gs_cases):
    for c in camp_gs_cases:
        h = c["hidden"]
        good = policies.oracle(c["packet"], h)
        bad = {**good, "call": "maybe"}          # same wells and next step, but no valid call
        s = score.score(c, bad)
        assert s["fault_call"] == 0 and s["localization"] == 0 and s["next_choice"] == 0
        assert s["recovery"] == 0 and s["overall"] == 0


def test_new_concentration_needs_a_positive_number(camp_gs_cases):
    genuine = [c for c in camp_gs_cases if not c["hidden"]["is_fault"]]
    assert genuine
    c = genuine[0]
    base = {"call": "genuine", "suspect_wells": [], "exclude_wells": [], "rationale": ""}
    assert score.score(c, {**base, "next": {"type": "new_concentration", "final_uM": 10.0}})["next_choice"] == 1
    for bad in (None, 0, -1, "10", True, float("inf"), float("nan"), 10 ** 400):
        nxt = {"type": "new_concentration"} if bad is None else {"type": "new_concentration", "final_uM": bad}
        assert score.score(c, {**base, "next": nxt})["next_choice"] == 0, bad


def test_builtin_policies_still_score_as_before(camp_gs_cases):
    rows = bench.run(camp_gs_cases)
    s = bench.summarize(rows)["policies"]
    assert s["oracle"]["overall"] == 1.0
    assert 0 < s["naive"]["overall"] < s["baseline"]["overall"] <= 1.0


def test_hung_model_command_is_an_invalid_answer_not_a_crash(camp_gs_cases):
    p = camp_gs_cases[0]["packet"]
    d = policies.external(f'{sys.executable} -c "import time; time.sleep(5)"', p, timeout=0.5)
    assert d["call"] == "invalid" and "no answer within" in d["rationale"]
    d = policies.external("/nonexistent/flexbench-model", p, timeout=5)
    assert d["call"] == "invalid" and "could not start" in d["rationale"]


def test_read_plate_csv_reads_reader_grids(tmp_path):
    vals = {f"{r}{c}": round(0.01 * (i * 12 + c), 3) for i, r in enumerate("ABCDEFGH") for c in range(1, 13)}
    grid = ["Plate reader export,v1", "Read 1,Absorbance 630 nm", ",".join([""] + [str(c) for c in range(1, 13)])]
    grid += [",".join([r] + [str(vals[f"{r}{c}"]) for c in range(1, 13)]) for r in "ABCDEFGH"]
    f = tmp_path / "grid.csv"
    f.write_text("\n".join(grid) + "\n")
    assert ingest.read_plate_csv(f) == vals
    # no header row: columns are 1..12 in order
    f2 = tmp_path / "bare.csv"
    f2.write_text("\n".join(grid[3:]) + "\n")
    assert ingest.read_plate_csv(f2) == vals
    # the Well,value form still works, and a short metadata row is not taken as a header
    f3 = tmp_path / "rows.csv"
    f3.write_text("Plate,1\nWell,value\nA1,0.5\nH12,0.01\n")
    assert ingest.read_plate_csv(f3) == {"A1": 0.5, "H12": 0.01}


def test_bench_sheet_has_the_well_depth_check(root):
    html = (root / "bench" / "thursday_dye_run.html").read_text()
    assert "Well-depth check" in html and "Raise heights (mm)" in html
    assert "10.67 mm" in html and "38 mm" in html
    assert "both cameras" not in html
