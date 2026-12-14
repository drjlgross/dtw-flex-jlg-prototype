"""Join normalized physical reader exports to the planned wells, offline.

HTRF CSV headers: plate_id,well,620,665. PathHunter CSV headers: plate_id,well,rlu.
Repeat --input for separate normalized exports. Plate IDs must be physical identifiers
present in those files. A complete packet records intake coverage only. Missing or
unusable readings produce a diagnostic packet and exit status 1.
Use --plan for the archived run design. --assay and --config regenerate a rehearsal design.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from .design import Compound, Config, build

ASSAYS = ("ip1", "camp_gs", "camp_gi", "barr")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def clean_id(text):
    return text.strip() if isinstance(text, str) else ""


def address(raw, fmt):
    match = re.fullmatch(r"([A-P])0?([1-9]|1[0-9]|2[0-4])", raw.strip().upper())
    if match:
        row, col = match.group(1), int(match.group(2))
        if fmt == "384" or (row <= "H" and col <= 12):
            return f"{row}{col}"
    raise ValueError(f"Unknown {fmt}-well address {raw!r}")


def observation(record, channels):
    raw = {ch: record[ch].strip() for ch in channels}
    result = {"raw": raw, "counts": {}, "errors": []}
    for channel, field in raw.items():
        if not field:
            result["errors"].append(f"missing_{channel}")
            continue
        try:
            value = float(field)
        except ValueError:
            value = math.nan
        if not math.isfinite(value) or value < 0:
            result["errors"].append(f"invalid_{channel}")
        else:
            result["counts"][channel] = value
    if "620" in channels:
        if result["counts"].get("620") == 0:
            result["errors"].append("zero_donor")
        if not result["errors"]:
            ratio = (result["counts"]["665"] / result["counts"]["620"]) * 10000
            if math.isfinite(ratio):
                result["ratio_665_over_620_x10000"] = ratio
            else:
                result["errors"].append("invalid_ratio")
    return result


def unique_keys(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON key in archived plan")
    return obj


def plan_source(config):
    if isinstance(config, Config):
        require(config.assay in ASSAYS and config.fmt in ("96", "384"), "Unknown assay or plate format")
        return build(config), {"mode": "regenerated_design"}
    path = Path(config)
    data = path.read_bytes()
    plan = json.loads(data, object_pairs_hook=unique_keys)
    require(
        isinstance(plan, dict) and plan.get("schema") == "flexbench.plan/1",
        "Expected a flexbench.plan/1 archive",
    )
    require(isinstance(plan.get("config"), dict), "Archived plan requires its configuration")
    require(
        plan.get("assay") in ASSAYS and plan.get("fmt") in ("96", "384"), "Unknown assay or plate format"
    )
    require(plan["assay"] != "barr" or plan["fmt"] == "96", "PathHunter requires a 96-well plan")
    require(
        all(plan["config"].get(k) == plan[k] for k in ("assay", "fmt")),
        "Archived plan and configuration disagree",
    )
    return plan, {
        "mode": "archived_plan",
        "filename": path.name,
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def expected_wells(plan, plates):
    mapping = plan.get("assay_map")
    require(isinstance(mapping, dict) and mapping, "Plan must contain a nonempty assay_map")
    expected = {}
    kinds = set()
    for key, assignment in mapping.items():
        if key.startswith("standards:"):
            role, raw_well = "standards", key.removeprefix("standards:")
        else:
            role, raw_well = "assay", key
        require(role in plates, f"Unexpected plate role for {key!r}")
        physical = (plates[role], address(raw_well, plan["fmt"]))
        require(physical not in expected, f"Duplicate mapped physical well {physical!r}")
        require(
            isinstance(assignment, dict) and clean_id(assignment.get("kind")),
            f"Missing assignment kind for {key}",
        )
        kind = assignment["kind"]
        standard = kind in ("standard", "std_neg_control")
        if "standards" in plates:
            require(
                standard == (role == "standards"), f"Incorrect physical plate role for {key} ({kind})"
            )
        if plan["assay"] == "barr":
            require(not standard, "PathHunter plan cannot have HTRF standards")
        kinds.add(kind)
        expected[physical] = (key, assignment)
    require(kinds & {"dose", "vehicle"}, "Missing assay sample wells")
    require(plan["assay"] == "barr" or "standard" in kinds, "HTRF plan is missing standard wells")
    return expected


def packet(
    config,
    inputs,
    *,
    assay_plate_id,
    standards_plate_id=None,
    run_id=None,
    day1_run_id=None,
    day2_run_id=None,
):
    plan, provenance = plan_source(config)
    assay, fmt = plan["assay"], plan["fmt"]
    assay_id, standards_id = clean_id(assay_plate_id), clean_id(standards_plate_id)
    require(assay_id, "A physical assay plate ID is required")
    plates = {"assay": assay_id}
    if assay != "barr" and fmt == "96":
        require(
            standards_id and standards_id != assay_id,
            "96-well HTRF requires a distinct standards plate ID",
        )
        plates["standards"] = standards_id
    else:
        require(not standards_id, "This design uses a single physical plate")
    run, day1, day2 = map(clean_id, (run_id, day1_run_id, day2_run_id))
    if assay == "barr":
        require(
            day1 and day2 and day1 != day2 and not run,
            "Supply distinct day 1 and day 2 run IDs for PathHunter",
        )
        runs = {"day1": day1, "day2": day2}
    else:
        require(run and not day1 and not day2, "Supply one --run-id for HTRF")
        runs = {"assay": run}
    expected = expected_wells(plan, plates)
    channels = ("rlu",) if assay == "barr" else ("620", "665")
    readings = defaultdict(list)
    sources = []
    require(inputs, "At least one normalized reader CSV is required")
    for idx, path in enumerate(inputs, start=1):
        path = Path(path)
        data = path.read_bytes()
        sources.append({"id": idx, "filename": path.name, "sha256": hashlib.sha256(data).hexdigest()})
        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
        headers = reader.fieldnames or []
        require(
            len(set(headers)) == len(headers) and {"plate_id", "well", *channels} <= set(headers),
            f"{path.name}: headers must include plate_id,well,{','.join(channels)}",
        )
        for record in reader:
            where = f"{path.name} line {reader.line_num}"
            require(None not in record and None not in record.values(), f"{where}: malformed CSV row")
            plate = record["plate_id"].strip()
            require(plate in plates.values(), f"{where}: unknown physical plate ID {plate!r}")
            well = address(record["well"], fmt)
            obs = observation(record, channels)
            readings[plate, well].append({"source_id": idx, "line": reader.line_num, **obs})

    entries = []
    coverage = Counter()
    for plate, well in sorted(
        expected.keys() | readings.keys(), key=lambda k: (k[0], k[1][0], int(k[1][1:]))
    ):
        obs = readings[plate, well]
        key, assignment = expected.get((plate, well), (None, None))
        if not obs:
            status = "missing"
        elif len(obs) > 1:
            status = "duplicate"
        elif obs[0]["errors"]:
            status = "invalid"
        else:
            status = "recorded"
        if assignment is not None:
            coverage[status] += 1
        entries.append(
            {
                "plate_id": plate,
                "well": well,
                "plan_key": key,
                "planned": assignment,
                "status": status,
                "observations": obs,
            }
        )
    return {
        "schema": "flexbench.reader_packet/1",
        "purpose": "raw reader intake only",
        "plan_provenance": provenance,
        "complete": coverage["recorded"] == len(expected),
        "expected_wells": len(expected),
        "planned_well_counts": {s: coverage[s] for s in ("recorded", "missing", "duplicate", "invalid")},
        "unplanned_wells_reported": len(entries) - len(expected),
        "config": plan["config"],
        "physical_plate_ids": plates,
        "run_ids": runs,
        "sources": sources,
        "wells": entries,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--assay", choices=ASSAYS, help="Use the default planned compound identities and doses"
    )
    modes.add_argument("--config", type=Path, help="Exact design.Config JSON for a customized plan")
    modes.add_argument("--plan", type=Path, help="Use the archived flexbench.plan/1 assay_map verbatim")
    parser.add_argument("--format", choices=("96", "384"), help="Defaults to 96 for --assay")
    parser.add_argument("--assay-plate-id", required=True)
    parser.add_argument("--standards-plate-id")
    parser.add_argument("--run-id")
    parser.add_argument("--day1-run-id")
    parser.add_argument("--day2-run-id")
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True, help="New JSON packet file")
    args = parser.parse_args(argv)
    try:
        if args.plan:
            require(not args.format, "Use the plate format in the archived plan")
            config = args.plan
        elif args.config:
            require(not args.format, "Specify fmt in --config when using a customized plan")
            options = json.loads(args.config.read_text(encoding="utf-8"))
            require(isinstance(options, dict) and "assay" in options, "Config requires an assay")
            options["compounds"] = [Compound(**item) for item in options.get("compounds", [])]
            config = Config(**options)
        else:
            fmt = args.format or "96"
            config = Config(assay=args.assay, fmt=fmt, pipette="p50" if fmt == "384" else "p1000")
        result = packet(
            config,
            args.input,
            assay_plate_id=args.assay_plate_id,
            standards_plate_id=args.standards_plate_id,
            run_id=args.run_id,
            day1_run_id=args.day1_run_id,
            day2_run_id=args.day2_run_id,
        )
        content = json.dumps(result, indent=2, allow_nan=False) + "\n"
        with args.out.open("x", encoding="utf-8") as output:
            output.write(content)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(
        f"Reader intake {result['planned_well_counts']['recorded']}/{result['expected_wells']} planned wells: {args.out}"
    )
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
