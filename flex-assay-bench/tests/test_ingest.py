"""Sim to real for the dyed-water run: run log timing by step, and plate values
against the plan.

Everything here is synthetic. The run log is built from a noise-free simulation
of the dye plan in the shape the Flex robot server returns (ISO timestamps,
commandType, params, status), with the "gNNN step: note" comment the rendered
protocol prints before every group of strokes. The plate tables are made from
the plan's own dye fractions, with a known error where a test needs one.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re

import pytest

from flexbench import cases, ingest
from flexbench import labware as L
from flexbench.render_flex import render
from flexbench.sim import nominal_run

T0 = dt.datetime(2026, 12, 10, 21, 0, 0, tzinfo=dt.timezone.utc)
BLANK = 0.04      # plate value of a water-only well
K = 2.4           # plate value per unit of dye fraction
SETUP_S = 45.0    # homing and loading before the first group: not motion of any step
PAUSE_S = 300.0   # the photo pause at the end: wall time, not motion


def _iso(sec: float) -> str:
    return (T0 + dt.timedelta(seconds=sec)).isoformat().replace("+00:00", "Z")


def _protocol_comments(plan) -> dict[str, str]:
    """The comment the rendered protocol prints before each group, read from the protocol text."""
    text = render(plan)
    assert 'ctx.comment("%s %s: %s" % (op["id"], op["step"], op.get("note", "")))' in text
    ops = json.loads(re.search(r'^OPS = json\.loads\(r"""(.*)"""\)$', text, re.M).group(1))
    return {op["id"]: "%s %s: %s" % (op["id"], op["step"], op.get("note", "")) for op in ops if op["op"] == "group"}


def _run_log(plan, scale: float = 1.0, fail_at: int | None = None, wrapper: str = "app"):
    """A robot-server style run log of the plan, `scale` times slower than the timing model."""
    notes = _protocol_comments(plan)
    cmds: list[dict] = []
    t = 0.0

    def add(ctype, params, dur, status="succeeded", error=None):
        nonlocal t
        c = {"id": f"cmd-{len(cmds):05d}", "key": f"key-{len(cmds):05d}", "commandType": ctype,
             "createdAt": _iso(t), "startedAt": _iso(t), "completedAt": _iso(t + dur), "status": status,
             "params": params, "intent": "protocol", "notes": []}
        if error:
            c["error"] = error
        cmds.append(c)
        t += dur

    add("home", {}, SETUP_S - 5.0)
    add("loadPipette", {"pipetteName": "flex_8channel_1000", "mount": "left"}, 1.0)
    add("loadLabware", {"loadName": "nest_12_reservoir_15ml", "location": {"slotName": "D2"}}, 1.0)
    add("loadLabware", {"loadName": "corning_96_wellplate_360ul_flat", "location": {"slotName": "B2"}}, 1.0)
    add("loadLabware", {"loadName": "opentrons_flex_96_filtertiprack_200ul", "location": {"slotName": "A1"}}, 1.0)
    add("loadLiquid", {"liquidId": "water", "labwareId": "res12", "volumeByWell": {"A1": 10200.0}}, 1.0)
    for i, e in enumerate(nominal_run(plan).events):
        p = dict(e["params"])
        ct = e["commandType"]
        if ct == "waitForResume":
            add(ct, {"message": p["message"]}, PAUSE_S)
            continue
        if ct == "pickUpTip":
            add("comment", {"message": notes[p["group"]]}, 0.0)
        dur = (e["completedAt"] - e["startedAt"]) * scale
        if fail_at == i:
            add(ct, p, dur, status="failed", error={"errorType": "PipetteLiquidNotFoundError",
                                                    "detail": "No liquid detected"})
        else:
            add(ct, p, dur)
    meta = {"cursor": 0, "totalLength": len(cmds)}
    if wrapper == "app":         # App: run -> Download run log
        return {"data": {"id": "run-0001", "createdAt": _iso(0), "status": "succeeded",
                         "commands": {"data": cmds, "meta": meta}}}
    if wrapper == "page":        # GET /runs/{id}/commands
        return {"data": cmds, "meta": meta}
    return cmds


def _save(tmp_path, obj, name="run.json"):
    path = tmp_path / name
    path.write_text(json.dumps(obj, indent=1))
    return path


def _write_csv(path, values: dict[str, float], header=("Well", "value")):
    lines = ["# synthetic plate table, flexbench tests", ",".join(header)] + [f"{w},{v!r}" for w, v in values.items()]
    path.write_text("\n".join(lines) + "\n")
    return path


def _plate(plan, step_error: float = 1.0, power: float = 1.0) -> dict[str, float]:
    """Plate values from the plan's fractions. Each 2-fold step really dilutes 2 x step_error."""
    out = {}
    for w, m in plan["assay_map"].items():
        if m["kind"] == "blank":
            out[w] = BLANK
            continue
        steps = plan["dilution"]["top_col"] - m["col"]
        out[w] = BLANK + K * (m["final_uM"] / step_error ** steps) ** power
    return out


def _standard(plan, power: float = 1.0) -> dict[str, float]:
    return {s["well"]: BLANK + K * s["fraction_of_stock"] ** power for s in plan["hand_standard"]}


def _row(rows, what):
    return next(r for r in rows if r["what"].strip() == what)


# ----------------------------------------------------------------------------- predicted

def test_predicted_values_for_the_dye_plan(dye_plan):
    p = ingest.predicted(dye_plan)
    assert (p["n_dose"], p["n_blank"], p["n_levels"]) == (88, 8, 11)
    assert p["fold"] == pytest.approx(2.0)
    assert p["top_fraction"] == pytest.approx(0.5) and p["bottom_fraction"] == pytest.approx(0.5 / 1024)
    assert p["read_volume_uL"] == 100.0
    assert p["tip_columns"] == 12 and p["tips"] == 96
    assert set(p["per_step"]) == {"diluent", "compound_prep", "serial_dilution"}
    assert sum(p["per_step"].values()) == pytest.approx(p["seconds"], abs=0.2)
    assert p["seconds"] == dye_plan["robot_seconds_nominal"]
    assert p["blank_wells"] == [f"{r}12" for r in "ABCDEFGH"]


# ----------------------------------------------------------------------------- run log

def test_run_log_comments_match_what_the_protocol_prints(dye_plan):
    notes = _protocol_comments(dye_plan)
    assert notes["g001"] == "g001 diluent: water into columns 1-11 and the column 12 blank, one tip set"
    assert all(ingest.GROUP_RE.match(n).group(1) == gid for gid, n in notes.items())


def test_run_log_splits_timing_by_step(dye_plan, tmp_path):
    raw = _run_log(dye_plan)
    log = ingest.parse_run_log(_save(tmp_path, raw))
    p = ingest.predicted(dye_plan)
    assert log["failed"] == []
    assert log["n_commands"] == len(raw["data"]["commands"]["data"])
    assert set(log["per_step"]) == set(p["per_step"])
    for step, sec in p["per_step"].items():
        assert log["per_step"][step] == pytest.approx(sec, abs=0.11), step
    assert log["seconds"] == pytest.approx(p["seconds"], abs=0.11)
    # wall time also holds the setup and the photo pause; motion time holds neither
    assert log["wall_seconds"] == pytest.approx(SETUP_S + p["seconds"] + PAUSE_S, abs=0.2)


@pytest.mark.parametrize("wrapper", ["app", "page", "list"])
def test_run_log_found_whatever_wraps_the_commands(dye_plan, tmp_path, wrapper):
    log = ingest.parse_run_log(_save(tmp_path, _run_log(dye_plan, wrapper=wrapper)))
    ref = ingest.parse_run_log(_save(tmp_path, _run_log(dye_plan), name="ref.json"))
    assert log == ref


def test_a_slower_robot_shows_in_every_step_and_in_the_report_rows(dye_plan, tmp_path):
    log = ingest.parse_run_log(_save(tmp_path, _run_log(dye_plan, scale=1.25)))
    p = ingest.predicted(dye_plan)
    for step, sec in p["per_step"].items():
        assert log["per_step"][step] == pytest.approx(1.25 * sec, abs=0.15), step
    rows = ingest.rows(dye_plan, run_log=log)
    motion = _row(rows, "Robot motion time")
    assert motion["observed"] == f"{log['seconds'] / 60:.1f} min"
    assert motion["diff"] == f"{(log['seconds'] - p['seconds']) / 60:+.1f} min"
    assert motion["diff"].startswith("+")
    serial = _row(rows, ingest.STEP_LABEL["serial_dilution"])
    assert serial["observed"] == f"{log['per_step']['serial_dilution']:.0f} s"


def test_a_failed_command_is_listed(dye_plan, tmp_path):
    events = nominal_run(dye_plan).events
    i = next(k for k, e in enumerate(events) if e["commandType"] == "aspirate" and e["params"]["labware"] == "plate96")
    log = ingest.parse_run_log(_save(tmp_path, _run_log(dye_plan, fail_at=i)))
    assert log["failed"] == [f"aspirate {events[i]['params']['wellName']} No liquid detected"]


def test_a_failed_command_that_never_started_is_still_listed(dye_plan, tmp_path):
    raw = _run_log(dye_plan, wrapper="list")
    raw.append({"id": "cmd-last", "commandType": "aspirate", "createdAt": _iso(5000.0), "status": "failed",
                "params": {"wellName": "A1"}, "error": {"detail": "Run stopped"}})
    raw.append({"id": "cmd-null", "commandType": "dropTipInPlace", "status": "failed", "params": None, "error": None})
    log = ingest.parse_run_log(_save(tmp_path, raw))
    assert log["failed"] == ["aspirate A1 Run stopped", "dropTipInPlace"]
    assert log["seconds"] == ingest.parse_run_log(_save(tmp_path, _run_log(dye_plan), "ref.json"))["seconds"]


def test_numeric_times_from_the_simulators_own_log_parse_the_same(dye_plan, tmp_path):
    """Seconds instead of ISO strings; the first command starts at 0 s and must still count."""
    notes = _protocol_comments(dye_plan)
    cmds = []
    for e in nominal_run(dye_plan).events:
        if e["commandType"] == "pickUpTip":
            cmds.append({"commandType": "comment", "params": {"message": notes[e["params"]["group"]]}})
        cmds.append(e)
    assert cmds[1]["startedAt"] == 0.0
    log = ingest.parse_run_log(_save(tmp_path, {"commands": cmds}))
    p = ingest.predicted(dye_plan)
    assert log["per_step"] == pytest.approx(p["per_step"], abs=0.051)
    assert log["seconds"] == pytest.approx(p["seconds"], abs=0.051)
    assert log["wall_seconds"] == pytest.approx(p["seconds"], abs=0.051)   # the photo pause takes no time here


def test_an_empty_or_foreign_log_gives_no_steps(tmp_path):
    log = ingest.parse_run_log(_save(tmp_path, {"data": {"id": "run-x", "commands": {"data": []}}}))
    assert log == {"n_commands": 0, "seconds": 0.0, "per_step": {}, "wall_seconds": None, "failed": []}


# ----------------------------------------------------------------------------- plate values

def test_read_plate_csv_skips_metadata_and_preserves_named_reader_errors(tmp_path):
    path = tmp_path / "plate.csv"
    path.write_text("# exported 10 Dec\nWell,Abs\nA1,0.512\nB12, 0.04\nZ9,1.0\nC3,overflow\nnot a row\n")
    values = ingest.read_plate_csv(path)
    assert math.isnan(values.pop("C3"))
    assert values == {"A1": 0.512, "B12": 0.04}


def test_dilution_on_plan_reads_as_2_fold(dye_plan, tmp_path):
    plate = ingest.read_plate_csv(_write_csv(tmp_path / "plate.csv", _plate(dye_plan)))
    std = ingest.read_plate_csv(_write_csv(tmp_path / "standard.csv", _standard(dye_plan)))
    dil = ingest.dilution_vs_plan(dye_plan, plate, std)
    assert dil["blank"] == BLANK
    assert dil["calibration"] == {"slope": 1.0, "points": 8}
    assert dil["fold_median"] == 2.0
    assert dil["median_log2_error"] == 0.0
    assert dil["off_by_more_than_1_4_fold"] == []


@pytest.mark.parametrize("power", [1.0, 0.8])
def test_a_1_1_fold_error_per_step_is_reported(dye_plan, tmp_path, power):
    """Every 2-fold step really dilutes 2.2-fold: the error compounds down the series."""
    plate = ingest.read_plate_csv(_write_csv(tmp_path / "plate.csv", _plate(dye_plan, 1.1, power)))
    std = ingest.read_plate_csv(_write_csv(tmp_path / "standard.csv", _standard(dye_plan, power)))
    dil = ingest.dilution_vs_plan(dye_plan, plate, std)
    assert dil["calibration"] == {"slope": power, "points": 8}
    assert dil["fold_median"] == pytest.approx(2.2, abs=1e-3)
    # median well is 5 steps down: 1.1^-5, log2 = -0.688
    assert dil["median_log2_error"] == pytest.approx(round(-5 * math.log2(1.1), 3), abs=1e-3)
    # off by more than 1.4-fold (2^0.5) once 4 or more steps down: columns 1-7
    want = sorted(f"{r}{c}" for r in "ABCDEFGH" for c in range(1, 8))
    assert sorted(dil["off_by_more_than_1_4_fold"]) == want
    rows = ingest.rows(dye_plan, dil=dil)
    fold = _row(rows, "Dilution factor per step")
    assert (fold["observed"], fold["diff"]) == ("2.20-fold (median)", "+0.20")
    ident = _row(rows, "Well identity")
    assert ident["observed"].startswith("32 of 88 dye wells on plan; off: A1, A2")
    assert ident["diff"] == "56 wells"


def test_the_simulators_reader_export_reads_back_on_plan(dye_plan, tmp_path):
    """Nominal reader export (cases.reader_csv format) -> read_plate_csv -> 2-fold, every well on plan."""
    reads = nominal_run(dye_plan).reader({})
    path = tmp_path / "reader.csv"
    path.write_text(cases.reader_csv(dye_plan, reads))
    plate = ingest.read_plate_csv(path)
    assert len(plate) == 96
    path_mm = L.liquid_height_mm("plate96", 100.0)
    std = {s["well"]: 1.2 * s["fraction_of_stock"] * path_mm for s in dye_plan["hand_standard"]}
    dil = ingest.dilution_vs_plan(dye_plan, plate, std)
    assert dil["blank"] == 0.0
    assert dil["fold_median"] == pytest.approx(2.0, abs=0.01)
    assert dil["off_by_more_than_1_4_fold"] == []


def test_report_rows_before_the_run_have_no_observed_values(dye_plan):
    rows = ingest.rows(dye_plan)
    assert [r["what"] for r in rows][:2] == ["Well identity", "Robot motion time"]
    assert all("observed" not in r for r in rows)
    assert _row(rows, "Volume per well")["predicted"] == "100 uL in every well"
    assert _row(rows, "Tips used")["predicted"] == "12 columns of 200 uL filter tips (96 tips)"


def test_partial_plate_reports_measured_wells_separately_from_omissions(dye_plan, tmp_path):
    plate = _plate(dye_plan)
    del plate["A1"]
    del plate["H12"]
    plate.update(A2=float("nan"), B2=float("inf"), B12=float("-inf"), C2=BLANK)
    # Include the overrange token from a reader export alongside nonfinite numeric values.
    csv = tmp_path / "partial.csv"
    csv.write_text("Well,value\n" + "".join(f"{w},{v}\n" for w, v in plate.items() if w != "D2") + "D2,OVER\n")
    result = ingest.dilution_vs_plan(dye_plan, ingest.read_plate_csv(csv), _standard(dye_plan))
    coverage = result["coverage"]
    assert not coverage["complete"]
    dye = coverage["dye"]
    assert (dye["planned"], dye["measured"], dye["scored"], dye["on_plan"], dye["off_plan"]) == (88, 84, 84, 83, 1)
    assert dye["missing"] == ["A1"]
    assert set(dye["unusable"]) == {"A2", "B2", "D2"}
    assert coverage["blank"] == {"planned": 8, "measured": 6, "missing": ["H12"], "unusable": ["B12"]}
    assert result["off_by_more_than_1_4_fold"] == ["C2"]
    identity = _row(ingest.rows(dye_plan, dil=result), "Well identity")
    assert "Measured 84/88 dye wells and 6/8 blanks" in identity["observed"]
    assert "83 were on plan" in identity["observed"]
    json.dumps(result, allow_nan=False)


def test_absent_column_contributes_no_dilution_steps_across_gap(dye_plan):
    plate = _plate(dye_plan)
    for row in "ABCDEFGH":
        del plate[f"{row}5"]
    result = ingest.dilution_vs_plan(dye_plan, plate, _standard(dye_plan))
    assert result["coverage"]["dye"]["on_plan"] == 80
    assert result["coverage"]["fold_steps"] == {"measured": 8, "planned": 10}
    assert result["fold_median"] == 2.0
    fold = _row(ingest.rows(dye_plan, dil=result), "Dilution factor per step")
    assert "8/10 adjacent steps measured" in fold["observed"]

    # Two nonadjacent columns alone cannot establish a one-column dilution factor.
    plate = {w: v for w, v in plate.items() if w[1:] in ("4", "6", "12")}
    result = ingest.dilution_vs_plan(dye_plan, plate, _standard(dye_plan))
    assert result["coverage"]["fold_steps"]["measured"] == 0
    assert result["fold_median"] is None


@pytest.mark.parametrize("failure", ["missing blanks", "unusable blanks", "unusable standards"])
def test_uncalibrated_partial_report_retains_raw_coverage(dye_plan, failure):
    plate, standard = _plate(dye_plan), _standard(dye_plan)
    if failure == "unusable standards":
        standard = {w: float("inf") for w in standard}
    else:
        for row in "ABCDEFGH":
            well = f"{row}12"
            if failure == "unusable blanks":
                plate[well] = float("nan")
            else:
                del plate[well]
    result = ingest.dilution_vs_plan(dye_plan, plate, standard)
    assert result["calibration_error"]
    assert result["calibration"] is result["median_log2_error"] is result["fold_median"] is None
    assert not result["coverage"]["complete"]
    dye = result["coverage"]["dye"]
    assert (dye["measured"], dye["scored"], dye["on_plan"], dye["off_plan"]) == (88, 0, 0, 0)
    assert "Dye wells unscored" in _row(ingest.rows(dye_plan, dil=result), "Well identity")["observed"]
    json.dumps(result, allow_nan=False)
