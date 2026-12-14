"""Reader intake plumbing using synthetic count tables, without hardware."""

import csv
import hashlib
import json

import pytest

from flexbench.design import Config, build
from flexbench.reader_packet import main, packet


def export(path, *rows, barr=False):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("plate_id", "well", "rlu") if barr else ("plate_id", "well", "620", "665"))
        writer.writerows(rows)
    return path


def all_wells(fmt=96):
    rows, cols = ("ABCDEFGH", 12) if fmt == 96 else ("ABCDEFGHIJKLMNOP", 24)
    return [f"{r}{c}" for r in rows for c in range(1, cols + 1)]


def indexed(result):
    return {(item["plate_id"], item["well"]): item for item in result["wells"]}


def test_separate_96well_physical_plates_custom_config_and_full_exports(tmp_path):
    a = export(tmp_path / "assay.csv", *(("TEST", w, 25, 1) for w in all_wells()))
    b = export(tmp_path / "std.csv", *(("STD", w, 100, 3) for w in all_wells()))
    cfg = tmp_path / "cfg.json"
    cfg.write_text(
        json.dumps({"assay": "camp_gs", "compounds": [{"name": "calibrant", "role": "reference"}]})
    )
    out = tmp_path / "report.json"
    assert (
        main(
            [
                "--config",
                str(cfg),
                "--assay-plate-id",
                "TEST",
                "--standards-plate-id",
                "STD",
                "--run-id",
                "physical-run-1",
                "--input",
                str(a),
                "--input",
                str(b),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    result = json.loads(out.read_bytes())
    assert result["plan_provenance"] == {"mode": "regenerated_design"}
    wells = indexed(result)
    assert result["complete"] and result["expected_wells"] == 128
    assert result["unplanned_wells_reported"] == 64
    assert wells["TEST", "A2"]["planned"]["compound"] == "calibrant"
    assert wells["STD", "A2"]["planned"]["kind"] == "standard"
    assert wells["STD", "A2"]["observations"][0]["ratio_665_over_620_x10000"] == 300
    assert wells["TEST", "A2"]["observations"][0]["counts"] == {"620": 25, "665": 1}
    assert wells["STD", "H12"]["planned"] is None
    assert result["sources"][1]["sha256"] == hashlib.sha256(b.read_bytes()).hexdigest()


def test_archived_assignments_used_without_rebuilding(tmp_path, monkeypatch):
    archived = build(Config(assay="ip1"))
    archived["assay_map"]["A2"]["compound"] = "actual-vial-27"
    archived["assay_map"]["A2"]["recorded_annotation"] = "confirmed before run"
    file = tmp_path / "executed.json"
    file.write_text(json.dumps(archived, indent=1))

    def no_build(_config):
        pytest.fail("Archived run replay must not regenerate the plan")

    monkeypatch.setattr("flexbench.reader_packet.build", no_build)
    raw = export(tmp_path / "counts.csv", ("P", "A2", 100, 8))
    out = tmp_path / "intake.json"
    assert (
        main(
            [
                "--plan",
                str(file),
                "--assay-plate-id",
                "P",
                "--standards-plate-id",
                "S",
                "--run-id",
                "R",
                "--input",
                str(raw),
                "--out",
                str(out),
            ]
        )
        == 1
    )
    result = json.loads(out.read_bytes())
    assert indexed(result)["P", "A2"]["planned"] == archived["assay_map"]["A2"]
    assert result["plan_provenance"] == {
        "mode": "archived_plan",
        "filename": file.name,
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
    }


@pytest.mark.parametrize(
    "mapping,error",
    [
        ({}, "nonempty"),
        ({"A1": {"kind": "dose"}}, "missing standard"),
        ({"A1": {"kind": "dose"}, "standards:H14": {"kind": "standard"}}, "address"),
        ({"A1": {"kind": "dose"}, "a01": {"kind": "vehicle"}}, "Duplicate mapped"),
        ({"A1": {"kind": "dose"}, "standards:A2": {"kind": "vehicle"}}, "Incorrect physical"),
    ],
)
def test_invalid_archived_map_cannot_create_intake(tmp_path, mapping, error):
    source = tmp_path / "bad.json"
    source.write_text(
        json.dumps(
            {
                "schema": "flexbench.plan/1",
                "assay": "ip1",
                "fmt": "96",
                "config": {"assay": "ip1", "fmt": "96"},
                "assay_map": mapping,
            }
        )
    )
    with pytest.raises(ValueError, match=error):
        packet(source, [], assay_plate_id="P", standards_plate_id="S", run_id="R")


@pytest.mark.parametrize("assay", ["ip1", "camp_gi"])
def test_embedded_standards_and_unused_wells_384(tmp_path, assay):
    p = export(tmp_path / "full.csv", *(("PHYS-384", w, 20, 12) for w in all_wells(384)))
    result = packet(
        Config(assay=assay, fmt="384", pipette="p50"), [p], assay_plate_id="PHYS-384", run_id="R"
    )
    wells = indexed(result)
    assert result["complete"] and result["expected_wells"] == 232
    assert wells["PHYS-384", "A13"]["planned"]["kind"] == "standard"
    assert wells["PHYS-384", "O15"]["planned"]["kind"] == "std_neg_control"
    assert wells["PHYS-384", "P24"]["planned"] is None


def test_bad_or_absent_readings_do_not_become_measurements(tmp_path):
    data = export(
        tmp_path / "counts.csv",
        ("P", "a01", 100, 3),
        ("P", "A1", 100, 4),
        ("P", "A2", 0, 3),
        ("P", "A3", "", "OVR"),
        ("S", "H12", "", ""),
    )
    out = tmp_path / "diagnostic.json"
    assert (
        main(
            [
                "--assay",
                "camp_gi",
                "--assay-plate-id",
                "P",
                "--standards-plate-id",
                "S",
                "--run-id",
                "R1",
                "--input",
                str(data),
                "--out",
                str(out),
            ]
        )
        == 1
    )
    result = json.loads(out.read_bytes())
    wells = indexed(result)
    assert result["planned_well_counts"] == {"recorded": 0, "duplicate": 1, "invalid": 2, "missing": 125}
    assert len(wells["P", "A1"]["observations"]) == 2
    assert wells["P", "A2"]["observations"][0]["errors"] == ["zero_donor"]
    assert "ratio_665_over_620_x10000" not in wells["P", "A2"]["observations"][0]
    assert wells["P", "A3"]["observations"][0]["errors"] == ["missing_620", "invalid_665"]
    assert wells["P", "A3"]["observations"][0]["raw"]["665"] == "OVR"
    assert wells["S", "A1"]["status"] == "missing"


def test_pathhunter_day_linkage_and_raw_luminescence(tmp_path):
    raw = export(
        tmp_path / "lum.csv", *(("P3", w, "0" if w == "A1" else 155) for w in all_wells()), barr=True
    )
    args = {"assay_plate_id": "P3", "day1_run_id": "day-1", "day2_run_id": "day-2"}
    result = packet(Config(assay="barr"), [raw], **args)
    assert result["complete"] and result["run_ids"] == {"day1": "day-1", "day2": "day-2"}
    assert indexed(result)["P3", "A1"]["observations"][0]["counts"] == {"rlu": 0}
    with pytest.raises(ValueError, match="distinct day"):
        packet(Config(assay="barr"), [raw], **{**args, "day2_run_id": "day-1"})
    with pytest.raises(ValueError, match="unknown physical plate"):
        packet(Config(assay="barr"), [raw], **{**args, "assay_plate_id": "TYPO"})
    with pytest.raises(ValueError, match="distinct standards plate"):
        packet(Config(assay="ip1"), [raw], assay_plate_id="P3", standards_plate_id="P3", run_id="R")
