"""Rebuild replay.js using Python with opentrons==10.1.0 installed.

Run this file directly. The default input is the published ../protocols
directory; --protocol-dir selects another checkout of the same sources.
Only software analysis commands and nominal volumes enter the replay.
"""
import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import defaultdict
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from opentrons_shared_data.labware import load_definition


HERE = Path(__file__).resolve().parent
ENGINE = "10.1.0"
IP1 = "ip1_shallow_50_200_water.py"
GPCR = "gpcr_shallow_50_200_water.py"
STABILITY = "stability_timed_15pct_water.py"
PROFILES = (
    ("ip1", "IP-One", IP1, {"shallow_plate": "nest200"}),
    ("camp_gs", "cAMP Gs", GPCR, {"shallow_plate": "nest200", "profile": "camp_gs"}),
    ("camp_gi", "cAMP Gi", GPCR, {"shallow_plate": "nest200", "profile": "camp_gi"}),
    ("barr_day1", "\u03b2-arrestin \u00b7 day 1", GPCR, {"shallow_plate": "nest200", "profile": "barr_day1"}),
    ("barr_day2", "\u03b2-arrestin \u00b7 day 2", GPCR, {"shallow_plate": "nest200", "profile": "barr_day2"}),
    ("plasma", "Plasma stability", STABILITY, {"matrix": "Plasma", "published_timing": False, "interval_minutes": 1}),
    ("gastric", "Gastric stability", STABILITY, {"matrix": "Gastric", "published_timing": False, "interval_minutes": 1}),
    ("intestinal", "Intestinal stability", STABILITY, {"matrix": "Intestinal", "published_timing": False, "interval_minutes": 1}),
)
STAGE_LABELS = {
    "Prime dilution": "Prime the dilution plate",
    "Use fresh 50": "Transfer dilution levels to B2",
    "B2 ends": "Assay-plate handoff",
    "Seed the water": "Fill the day 1 plate",
    "Water rehearsal complete": "Retain B2 for day 2",
    "Prepare eleven": "Prepare the threefold series",
    "Add the cell": "Add cell surrogate",
    "Stimulation boundary.": "Stimulation boundary",
    "Forskolin boundary.": "Forskolin boundary",
    "Detection boundary.": "Detection boundary",
}
OPS = {"home", "loadLabware", "loadPipette", "loadLiquid", "pickUpTip", "dropTip",
       "aspirate", "dispense", "comment", "createTimer", "waitForTasks"}


def stage_label(message):
    """Render known stage instructions without copying arbitrary free text."""
    for prefix, label in STAGE_LABELS.items():
        if message.startswith(prefix):
            return label
    dose = re.fullmatch(r"Dose (\d{1,2}) \| reciprocal dilution (\d+)\.", message)
    if dose:
        return f"Dose {dose[1]} \u00b7 1/{dose[2]} stock"
    sample = re.fullmatch(r"(Plasma|Gastric|Intestinal) \| target (\d+) min \| column (\d{1,2})", message)
    if sample:
        return f"{sample[1]} \u00b7 {sample[2]} min target \u00b7 column {sample[3]}"
    reagent = re.fullmatch(r"Assay surrogate addition \| D2 (A[234]) \| (\d+) \u00b5L per well\.", message)
    if reagent:
        return f"Assay surrogate \u00b7 D2 {reagent[1]} \u00b7 {reagent[2]} \u00b5L per well"
    return "Protocol stage marker"


@lru_cache(maxsize=None)
def well_depth(uri, well):
    namespace, name, revision = uri.split("/")
    if namespace != "opentrons":
        raise ValueError("Expected a published Opentrons labware definition")
    return load_definition(name, int(revision))["wells"][well]["depth"]


def compile_profile(spec, trace, source_bytes):
    ident, label, filename, params = spec
    resolved = {v["variableName"]: v["value"] for v in trace["runTimeParameters"]}
    if trace["result"] != "ok" or trace["errors"] or any(resolved.get(k) != v for k, v in params.items()):
        raise ValueError(f"{label}: expected successful analysis with requested parameters")
    if [f["name"] for f in trace["files"] if f.get("role") == "main"] != [filename]:
        raise ValueError("Analysis source filename differs")
    labs = {v["id"]: v for v in trace["labware"]}
    initial_wells = defaultdict(float)
    changes = [0.] * 12
    current_tip = None
    timers = {}
    events = []
    for cmd in trace["commands"]:
        op, q = cmd["commandType"], cmd["params"]
        if cmd["status"] != "succeeded" or op not in OPS:
            raise ValueError(f"Unexpected simulator operation {op}")
        event = {"op": op}
        lab = labs.get(q.get("labwareId"))
        if lab:
            event["slot"] = lab["location"]["slotName"]
        if "wellName" in q:
            event["well"] = q["wellName"]
        if op == "loadLabware":
            event["slot"] = q["location"]["slotName"]
        if op == "loadLiquid":
            wells = q["volumeByWell"]
            if len(wells) == 1:
                event["well"], event["volume"] = next(iter(wells.items()))
            if event["slot"] == "B2":
                for w, vol in wells.items():
                    initial_wells[w] += vol
        elif op == "pickUpTip":
            if current_tip is not None:
                raise ValueError("Tip pickup before return")
            current_tip = int(cmd["result"]["tipVolume"])
        elif op in ("aspirate", "dispense"):
            loc = q["wellLocation"]
            if current_tip is None or loc["origin"] not in ("top", "bottom"):
                raise ValueError("Unknown pipette geometry or tip")
            origin = well_depth(lab["definitionUri"], event["well"]) if loc["origin"] == "top" else 0
            event["height"] = round(origin + loc["offset"]["z"], 4)
            event["volume"] = q["volume"]
            if op == "dispense":
                event["push"] = q["pushOut"]
                if not math.isclose(event["push"], 0.15 * event["volume"], abs_tol=0.001):
                    raise ValueError("Expected 15% air push on this dispense")
            if event["slot"] == "B2":
                well = event["well"]
                if well[0] != "A":
                    raise ValueError("Expected full eight-channel column")
                changes[int(well[1:]) - 1] += (1 if op == "dispense" else -1) * event["volume"]
        elif op == "createTimer":
            event["seconds"] = q["time"]
            timers[cmd["result"]["task_id"]] = q["time"]
        elif op == "waitForTasks":
            if len(q["task_ids"]) != 1:
                raise ValueError("Expected one scheduled sample timer")
            event["seconds"] = timers[q["task_ids"][0]]
        elif op == "comment":
            event["stage"] = stage_label(q["message"])
        if current_tip is not None:
            event["tip"] = current_tip
        if op == "dropTip":
            current_tip = None
        events.append(event)
    initial = [initial_wells[f"A{i}"] for i in range(1, 13)]
    if any(initial_wells[f"{row}{i}"] != initial[i-1] for row in "BCDEFGH" for i in range(1, 13)):
        raise ValueError("Expected identical volume preloads across B2 rows")
    final = [round(a+b, 4) for a,b in zip(initial, changes)]
    return {"id": ident, "label": label, "source": "../protocols/" + filename,
            "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "initial": initial, "final": final, "events": events}


def serialize(profiles):
    return "window.FLEX_REPLAYS = " + json.dumps(
        {"version": 1, "engine": "Opentrons " + ENGINE, "profiles": profiles},
        separators=(",", ":"), ensure_ascii=True,
    ) + ";\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-dir", type=Path, default=HERE.parent / "protocols")
    args = parser.parse_args()
    if version("opentrons") != ENGINE:
        parser.error(f"Use Opentrons {ENGINE} to reproduce these traces")
    profiles = []
    with TemporaryDirectory() as temp:
        raw = Path(temp) / "analysis.json"
        for spec in PROFILES:
            file = args.protocol_dir / spec[2]
            subprocess.run([sys.executable, "-m", "opentrons.cli", "analyze", "--check",
                            "--rtp-values", json.dumps(spec[3]), "--json-output", str(raw), str(file)], check=True)
            profiles.append(compile_profile(spec, json.loads(raw.read_bytes()), file.read_bytes()))
    dest = HERE / "replay.js"
    part = dest.with_suffix(".tmp")
    part.write_text(serialize(profiles), encoding="utf-8")
    part.replace(dest)


if __name__ == "__main__":
    main()
