#!/usr/bin/env python3
"""Compile anonymized candidate IDs into an Opentrons Flex protocol plus a plate-layout and physical-cost manifest.

    python dtw_bridge/dtw_to_flex.py --proteins IMM_PROT_01 IMM_PROT_02 IMM_PROT_03 IMM_PROT_04 \
        --direction inhibit --output dtw_bridge/protocols/run_001.py

Blindness rule: this module reads only the priors YAML. It never opens the private truth file, and
neither the protocol nor the manifest it writes contains anything beyond anonymized IDs.

Physical grounding (nothing here is a hardcoded runtime):
  * the protocol reuses flex-assay-bench's own executor template, labware, flow rates and deck slots;
  * opentrons_simulate must pass, and its tip pick-ups and strokes must equal the bench simulator's;
  * robot minutes, tip use and per-well volume / concentration CV come from flexbench.sim.Sim.

Plate (96-well assay plate, one 8-channel column per transfer, so rows are the 8 channels):
  columns 1-8    up to 4 candidates, duplicate rows (A/B, C/D, E/F, G/H), 8-point 3-fold series
  columns 9-10   SPIKE_LOW / SPIKE_MED / SPIKE_HIGH, row pairs A/B, C/D, E/F; rows G/H are matrix blanks
  column 11      vehicle
  column 12      isotype
The series is made in a deep-well dilution plate at 2x, then 50 uL is stamped onto 50 uL of cells, so the
in-well concentrations equal the YAML nominal values.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import pathlib
import re
import statistics
import subprocess
import sys

import yaml

from flexbench import labware as L
from flexbench import sim as sim_mod
from flexbench.protocols import _simulator, ot_version
from flexbench.render_flex import API_LEVEL, EXECUTOR, LIQUID_COLORS, _ops_for_robot

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_PRIORS = HERE / "priors" / "macrophage_ihd_v0.yaml"
SCHEMA_VERSION = "0.1"
PIPETTE = "p1000"                  # flex_8channel_1000 takes the t50 and t200 racks used here

# Liquid-handling design (execution constants; the biology lives in the YAML)
CELL_UL = 50.0                     # operator seeds macrophages at 50 uL/well before the stamp
STAMP_UL = 50.0                    # dilution plate -> assay plate
STAMP_FACTOR = (CELL_UL + STAMP_UL) / STAMP_UL     # dilution plate runs at this multiple of the in-well value
SERIAL_TRANSFER_UL = 50.0          # 50 uL into 100 uL diluent = 1:3
STOCK_UL = 30.0                    # stock added to the first well of each dilution-plate column
MIX = [5, 100.0]                   # [repetitions, uL]
STOCK_DEAD_UL = 10.0               # PCR-plate dead volume, placeholder
RES_DEAD_UL = 1500.0               # trough dead volume, placeholder
ASP_Z, DIL_Z, ASSAY_Z, PUSH_OUT = 1.0, 2.0, 2.5, 5.0
INCUBATION_MIN = 120               # operator-side pause text only, not robot time
ROWS = "ABCDEFGH"
SPIKE_ROWS = {"SPIKE_LOW": "AB", "SPIKE_MED": "CD", "SPIKE_HIGH": "EF"}
MATRIX_BLANK_ROWS = "GH"


class CompileError(SystemExit):
    def __init__(self, msg: str, code: int = 2):
        print(f"dtw_to_flex: error: {msg}", file=sys.stderr)
        super().__init__(code)


# --------------------------------------------------------------------------------------------- priors
def load_priors(path: pathlib.Path) -> dict:
    return yaml.safe_load(path.read_text())


def validate_request(priors: dict, proteins: list[str]) -> None:
    panel, cap = priors["panel"]["candidates"], priors["panel"]["max_candidates_per_plate"]
    if not proteins:
        raise CompileError("--proteins needs at least one candidate")
    if len(set(proteins)) != len(proteins):
        raise CompileError("duplicate candidate in --proteins")
    unknown = [p for p in proteins if p not in panel]
    if unknown:
        raise CompileError(f"not in the panel: {', '.join(unknown)}")
    if len(proteins) > cap:
        raise CompileError(f"{len(proteins)} candidates requested but max_candidates_per_plate is {cap}; "
                           "split them across plates")
    dr = priors["assay"]["dose_response"]
    if dr["n_points"] != 8 or dr["replicates"] != 2:
        raise CompileError("plate geometry is fixed at 8 points in duplicate; the YAML dose_response disagrees")


# --------------------------------------------------------------------------------------------- layout
def build_layout(priors: dict, proteins: list[str]) -> dict:
    """Well map for the assay plate, source-plate map, and the concentrations each depends on."""
    a = priors["assay"]
    dr, spikes = a["dose_response"], a["spike_controls"]
    top, fold = dr["top_conc_nM"], dr["dilution_fold"]
    well_map: dict[str, dict] = {}
    for i in range(4):
        pid = proteins[i] if i < len(proteins) else None
        for rep, row in enumerate(ROWS[2 * i: 2 * i + 2], start=1):
            for col in range(1, 9):
                well_map[f"{row}{col}"] = {
                    "kind": "candidate" if pid else "unused_buffer", "id": pid or f"UNUSED_{i + 1}",
                    "replicate": rep, "point": col,
                    "nominal_conc": top / fold ** (col - 1) if pid else 0.0, "unit": "nM"}
    for name, rows in SPIKE_ROWS.items():
        for col in (9, 10):
            for k, row in enumerate(rows):
                well_map[f"{row}{col}"] = {"kind": "spike", "id": name, "replicate": 2 * (col - 9) + k + 1,
                                           "point": None, "nominal_conc": spikes[name]["nominal"],
                                           "unit": spikes["unit"]}
    for col in (9, 10):
        for k, row in enumerate(MATRIX_BLANK_ROWS):
            well_map[f"{row}{col}"] = {"kind": "matrix_blank", "id": "MATRIX_BLANK", "replicate": 2 * (col - 9) + k + 1,
                                       "point": None, "nominal_conc": 0.0, "unit": spikes["unit"]}
    for col, kind in ((11, "vehicle"), (12, "isotype")):
        for k, row in enumerate(ROWS):
            well_map[f"{row}{col}"] = {"kind": kind, "id": kind.upper(), "replicate": k + 1, "point": None,
                                       "nominal_conc": 0.0, "unit": "nM"}
    return {"well_map": well_map}


def stock_concs(priors: dict) -> dict:
    """Source-plate stock strengths, so that the in-well result equals the YAML nominals."""
    dr = priors["assay"]["dose_response"]
    total = SERIAL_TRANSFER_UL * dr["dilution_fold"]          # volume of each filled dilution-plate well
    to_stock = total / STOCK_UL
    return {"cand_nM": dr["top_conc_nM"] * STAMP_FACTOR * to_stock,
            "spike": {k: v["nominal"] * STAMP_FACTOR * to_stock
                      for k, v in priors["assay"]["spike_controls"].items() if k.startswith("SPIKE_")},
            "isotype_nM": dr["top_conc_nM"] * STAMP_FACTOR * to_stock,
            "dilution_total_uL": total}


def source_plate(priors: dict, proteins: list[str]) -> dict:
    """PCR-plate stock wells: well -> {label, uL, species: {name: strength per uL}}. Strength is in the unit of the
    species (nM for candidates and isotype, ng/mL for spikes)."""
    sc = stock_concs(priors)
    src: dict[str, dict] = {}
    for i in range(4):
        for row in ROWS[2 * i: 2 * i + 2]:
            pid = proteins[i] if i < len(proteins) else None
            src[f"{row}1"] = {"label": f"{pid} stock" if pid else "stock buffer (unused candidate row)",
                              "uL": STOCK_UL + STOCK_DEAD_UL, "species": {f"analyte:{pid}": sc["cand_nM"]} if pid else {}}
    for name, rows in SPIKE_ROWS.items():
        for row in rows:
            src[f"{row}2"] = {"label": f"{name} stock", "uL": 2 * STOCK_UL + STOCK_DEAD_UL,
                              "species": {f"spike:{name}": sc["spike"][name]}}
    for row in MATRIX_BLANK_ROWS:
        src[f"{row}2"] = {"label": "stock buffer (matrix blank)", "uL": 2 * STOCK_UL + STOCK_DEAD_UL, "species": {}}
    for row in ROWS:
        src[f"{row}3"] = {"label": "isotype control stock", "uL": STOCK_UL + STOCK_DEAD_UL,
                          "species": {"isotype": sc["isotype_nM"]}}
        src[f"{row}4"] = {"label": "stock buffer (vehicle)", "uL": STOCK_UL + STOCK_DEAD_UL, "species": {}}
    return src


# --------------------------------------------------------------------------------------------- ops
def _loc(lw: str, col: int) -> dict:
    return {"lw": lw, "col": col, "off": 0}


def _tr(vol, src, dst, *, dst_z, mix_before=None, mix_after=None, flow=None) -> dict:
    return {"vol": vol, "asp_z": ASP_Z, "disp_z": dst_z, "flow": flow, "mix_before": mix_before,
            "mix_after": mix_after, "push_out": PUSH_OUT, "src": src, "dst": dst}


def build_ops(priors: dict) -> list[dict]:
    fold = priors["assay"]["dose_response"]["dilution_fold"]
    diluent_serial = SERIAL_TRANSFER_UL * (fold - 1)
    diluent_first = SERIAL_TRANSFER_UL * fold - STOCK_UL
    ops: list[dict] = []
    n = [0]

    def gid(prefix="g"):
        n[0] += 1
        return f"{prefix}{n[0]:03d}"

    def group(step, tips, note, transfers):
        ops.append({"op": "group", "id": gid(), "step": step, "tips": tips, "note": note, "transfers": transfers})

    def pause(step, text, minutes=None):
        ops.append({"op": "pause", "id": gid("p"), "step": step, "text": text, "minutes": minutes})

    res = lambda: _loc("res12", 1)        # noqa: E731
    group("diluent", "t200", "assay medium into dilution-plate columns 1-12, one tip set",
          [_tr(diluent_serial if 2 <= c <= 8 else diluent_first, res(), _loc("deep96", c), dst_z=DIL_Z)
           for c in range(1, 13)])
    group("stock", "t50", "candidate stocks (source column 1) into dilution column 1",
          [_tr(STOCK_UL, _loc("pcr96", 1), _loc("deep96", 1), dst_z=DIL_Z)])
    group("stock", "t50", "spike stocks (source column 2) into dilution column 9",
          [_tr(STOCK_UL, _loc("pcr96", 2), _loc("deep96", 9), dst_z=DIL_Z)])
    group("stock", "t50", "spike stocks (source column 2) into dilution column 10",
          [_tr(STOCK_UL, _loc("pcr96", 2), _loc("deep96", 10), dst_z=DIL_Z)])
    group("stock", "t50", "vehicle buffer (source column 4) into dilution column 11",
          [_tr(STOCK_UL, _loc("pcr96", 4), _loc("deep96", 11), dst_z=DIL_Z)])
    group("stock", "t50", "isotype stock (source column 3) into dilution column 12",
          [_tr(STOCK_UL, _loc("pcr96", 3), _loc("deep96", 12), dst_z=DIL_Z)])
    for c in range(1, 8):
        group("serial_dilution", "t200", f"column {c} -> {c + 1}, 1:{fold:g}",
              [_tr(SERIAL_TRANSFER_UL, _loc("deep96", c), _loc("deep96", c + 1), dst_z=DIL_Z,
                   mix_before=MIX if c == 1 else None, mix_after=MIX)])
    pause("load_cells", f"Place the assay plate on B2 with macrophages seeded at {CELL_UL:g} uL per well, ready to "
                        "treat. Cells per well: operator input (OPEN). Then resume.")
    group("stamp", "t200", "dilution columns 8 -> 1 (lowest to highest) onto the cells, one tip set",
          [_tr(STAMP_UL, _loc("deep96", c), _loc("plate96", c), dst_z=ASSAY_Z, flow="cells") for c in range(8, 0, -1)])
    for c in (11, 12, 9, 10):
        group("stamp", "t200", f"dilution column {c} onto the cells",
              [_tr(STAMP_UL, _loc("deep96", c), _loc("plate96", c), dst_z=ASSAY_Z, flow="cells", mix_before=[3, 100.0])])
    pause("incubate", f"Incubate the assay plate at 37 C for {INCUBATION_MIN} min, then run the efferocytosis "
                      "readout. Off-deck step.", INCUBATION_MIN)
    return ops


# --------------------------------------------------------------------------------------------- simulation
class DtwSim(sim_mod.Sim):
    """flexbench's Sim with this plate's liquids in place of the bench assays' initial contents."""

    def __init__(self, plan: dict, seed: int = 0, nominal: bool = False, bias: float = 0.0):
        super().__init__(plan, seed=seed, nominal=nominal)
        self.W = {}
        W = self.W
        W[("res12", "A1")] = sim_mod.Well(plan["res_a1_load_uL"], {})
        for well, s in plan["source"].items():
            W[("pcr96", well)] = sim_mod.Well(s["uL"], {k: v * s["uL"] for k, v in s["species"].items()})
        for r in ROWS:
            for c in range(1, 13):
                W[("plate96", f"{r}{c}")] = sim_mod.Well(CELL_UL, {})
        if not nominal:
            self.bias += bias


@contextlib.contextmanager
def pipetting_cv(priors: dict):
    """Run the bench simulator with the YAML's pipetting_cv (restored afterwards)."""
    cv = priors["pipetting_cv"]
    old, old_low = dict(sim_mod.PIP_CV), sim_mod.PIP_CV_LOW
    sim_mod.PIP_CV.update(cv["by_tip"])
    sim_mod.PIP_CV_LOW = cv["low_volume_cv"]
    try:
        yield
    finally:
        sim_mod.PIP_CV.clear()
        sim_mod.PIP_CV.update(old)
        sim_mod.PIP_CV_LOW = old_low


def make_plan(priors: dict, proteins: list[str], ops: list[dict]) -> dict:
    fold = priors["assay"]["dose_response"]["dilution_fold"]
    drawn = sum(tr["vol"] * 8 for op in ops if op["op"] == "group" for tr in op["transfers"]
                if tr["src"]["lw"] == "res12")
    return {"assay": "dtw", "pipette": PIPETTE, "ops": ops, "dilution": {"dmso_working_pct": 0.0}, "rows": [],
            "res_a1_load_uL": round(drawn + RES_DEAD_UL, 1), "source": source_plate(priors, proteins),
            "fold": fold}


def species_conc(sim: sim_mod.Sim, well: str) -> dict:
    x = sim.W[("plate96", well)]
    return {k: (v / x.vol if x.vol > 0 else 0.0) for k, v in x.s.items()}


def per_well_cv(priors: dict, plan: dict, layout: dict, n_seeds: int, base_seed: int) -> dict:
    """Monte-Carlo the bench simulator n_seeds times: CV of each assay-plate well's final volume and analyte
    concentration, against the nominal (error-free) run."""
    bias = priors["pipetting_cv"]["bias"]
    nominal = DtwSim(plan, nominal=True).run()
    assert not nominal.underflows, nominal.underflows[:3]
    runs = []
    with pipetting_cv(priors):
        for s in range(n_seeds):
            sm = DtwSim(plan, seed=base_seed + s, bias=bias).run()
            runs.append(sm)
    wells = {}
    for well, meta in layout["well_map"].items():
        nom_vol = nominal.W[("plate96", well)].vol
        vols = [r.W[("plate96", well)].vol for r in runs]
        nom_c = species_conc(nominal, well)
        entry = {"kind": meta["kind"], "id": meta["id"], "nominal_vol_uL": round(nom_vol, 3),
                 "sim_vol_mean_uL": round(statistics.fmean(vols), 3),
                 "vol_cv_pct": round(100 * statistics.pstdev(vols) / statistics.fmean(vols), 3)}
        if nom_c:
            (sp, nc), = nom_c.items()
            cs = [species_conc(r, well).get(sp, 0.0) for r in runs]
            entry.update({"species": sp, "nominal_conc_in_well": round(nc, 4),
                          "conc_mean": round(statistics.fmean(cs), 4),
                          "conc_bias_pct": round(100 * (statistics.fmean(cs) / nc - 1), 3),
                          "conc_cv_pct": round(100 * statistics.pstdev(cs) / statistics.fmean(cs), 3)})
        wells[well] = entry
    # the compiler's own correctness check: error-free in-well concentration equals the design nominal
    worst = 0.0
    for well, meta in layout["well_map"].items():
        if meta["kind"] in ("candidate", "spike"):
            nc = next(iter(species_conc(nominal, well).values()))
            worst = max(worst, abs(nc / meta["nominal_conc"] - 1))
    return {"n_seeds": n_seeds, "seed0": base_seed, "per_well": wells,
            "nominal_vs_design_max_rel_err": worst, "nominal": nominal}


def cv_summary(per_well: dict) -> dict:
    def stats(xs):
        xs = sorted(xs)
        return {"median": round(statistics.median(xs), 3), "p95": round(xs[int(0.95 * (len(xs) - 1))], 3),
                "max": round(xs[-1], 3), "n": len(xs)}
    out = {"assay_plate_volume_cv_pct": stats([w["vol_cv_pct"] for w in per_well.values()])}
    by_kind: dict[str, list] = {}
    for w in per_well.values():
        if "conc_cv_pct" in w:
            by_kind.setdefault(w["kind"], []).append(w["conc_cv_pct"])
    out["analyte_conc_cv_pct_by_kind"] = {k: stats(v) for k, v in by_kind.items()}
    return out


# --------------------------------------------------------------------------------------------- protocol text
def render(priors: dict, proteins: list[str], direction: str, plan: dict, ops: list[dict], status: str,
           robot_min: float) -> str:
    ops_robot = _ops_for_robot(plan, None)
    deck = L.DECK
    labware = {"pcr96": [L.LABWARE["pcr96"]["load_name"], deck["source"], "stock plate: cols 1 candidates, 2 spikes, 3 isotype, 4 vehicle buffer"],
               "res12": [L.LABWARE["res12"]["load_name"], deck["reservoir"], "assay medium"],
               "deep96": [L.LABWARE["deep96"]["load_name"], deck["dilution"], "dilution plate (2x)"],
               "plate96": [L.LABWARE["plate96"]["load_name"], deck["assay"], "assay plate (cells)"]}
    t200_n = sum(1 for o in ops if o["op"] == "group" and o["tips"] == "t200")
    racks_t200 = -(-t200_n // 12)
    slots = L.TIP_SLOTS
    tipracks = [["t200", L.TIPS["t200"]["load_name"], slots[i]] for i in range(racks_t200)]
    tipracks.append(["t50", L.TIPS["t50"]["load_name"], slots[racks_t200]])
    liquids = [["res12", "A1", "assay medium", plan["res_a1_load_uL"]]]
    liquids += [["pcr96", w, s["label"], s["uL"]] for w, s in sorted(plan["source"].items(), key=lambda kv: L.well_key(kv[0]))]
    deck_lines = [f"#   {v[1]:>3}  {v[2]} ({v[0]})" for v in labware.values()]
    deck_lines += [f"#   {r[2]:>3}  tips {r[0]} ({r[1]})" for r in tipracks]
    deck_lines.append(f"#   {L.TRASH_SLOT:>3}  trash bin")
    pro = ", ".join(proteins)
    header = [
        '"""Flex protocol generated by dtw_bridge/dtw_to_flex.py. Edit the compiler or the priors, not this file.',
        "",
        f"Experiment: cell_perturbation, direction {direction}, candidates {pro}",
        f"Assay: macrophage efferocytosis, {priors['assay']['dose_response']['n_points']}-point "
        f"{priors['assay']['dose_response']['dilution_fold']:g}-fold series in duplicate rows, spike-in and vehicle/isotype controls",
        f"Status: {status}",
        '"""',
        "# Deck",
        *deck_lines,
        "# Load before starting (volumes include dead volume; dead volumes are placeholders)",
        *[f"#   {lw} {w}: {name} -- {vol:g} uL" for lw, w, name, vol in liquids],
        "# Tips: full racks; the protocol takes tips from column 1 of each rack onward.",
        f"# Robot time estimate (flexbench timing model, untested on a robot): {robot_min:.1f} min of motion",
        "# Operator inputs (OPEN): cells per well; macrophage seeding density and plate must be set by the operator.",
        f"# Pauses: load cells; incubate {INCUBATION_MIN} min (37 C).",
        "# Stand-in labware: run Labware Position Check on the plates you use (see flex-assay-bench labware notes).",
    ]
    body = [
        "import json", "", "from opentrons import protocol_api", "",
        f'metadata = {{"protocolName": "dtw_bridge cell_perturbation", "author": "dtw_bridge",',
        f'            "description": {json.dumps("candidates " + pro + ", direction " + direction)}}}',
        f'requirements = {{"robotType": "Flex", "apiLevel": "{API_LEVEL}"}}', "",
        f"PIPETTE = {json.dumps(L.PIPETTES[PIPETTE]['load_name'])}",
        "LOW_VOLUME_PIPETTE = False",
        f"TRASH = {json.dumps(L.TRASH_SLOT)}",
        f"LABWARE = {json.dumps(labware, indent=1)}",
        f"TIPRACKS = {json.dumps(tipracks)}",
        f"FLOW = {json.dumps(L.FLOW)}",
        f"COLORS = {json.dumps(LIQUID_COLORS)}",
        f"LIQUIDS = {json.dumps(liquids, indent=1)}",
        'OPS = json.loads(r"""' + json.dumps(ops_robot, separators=(",", ":")) + '""")',
    ]
    return "\n".join(header) + "\n" + "\n".join(body) + EXECUTOR, tipracks, labware, liquids


def opentrons_simulate(path: pathlib.Path) -> dict:
    exe = _simulator()
    if not exe:
        return {"ok": False, "summary": "opentrons_simulate is not installed", "lines": []}
    r = subprocess.run([exe, str(path)], capture_output=True, text=True, timeout=300)
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    err = (r.stderr or "").strip()
    ok = r.returncode == 0 and not re.search(r"\bError\b|Traceback", err + "\n".join(lines))
    return {"ok": ok, "returncode": r.returncode, "lines": lines,
            "summary": "passed" if ok else "FAILED: " + " | ".join((err or "\n".join(lines)).splitlines()[-3:])[-300:]}


def tip_usage(sim: sim_mod.Sim) -> dict:
    cols: dict[str, int] = {}
    for e in sim.events:
        if e["commandType"] == "pickUpTip":
            cols[e["params"]["tipRack"]] = cols.get(e["params"]["tipRack"], 0) + 1
    return {k: {"columns": v, "tips": 8 * v} for k, v in sorted(cols.items())} | {
        "total_tips": 8 * sum(cols.values())}


# --------------------------------------------------------------------------------------------- main
def compile_run(proteins: list[str], direction: str, output: pathlib.Path, priors_path: pathlib.Path,
                seed: int, cv_seeds: int, kind: str = "cell_perturbation") -> dict:
    priors = load_priors(priors_path)
    validate_request(priors, proteins)
    layout = build_layout(priors, proteins)
    ops = build_ops(priors)
    plan = make_plan(priors, proteins, ops)

    nominal = DtwSim(plan, nominal=True).run()
    if nominal.underflows:
        raise CompileError(f"plan under-loads a source well: {nominal.underflows[:2]}")
    robot_min = nominal.robot_seconds() / 60.0
    stub = "NOT yet checked with opentrons_simulate; NOT yet run on a robot."
    output.parent.mkdir(parents=True, exist_ok=True)
    text, tipracks, labware, liquids = render(priors, proteins, direction, plan, ops, stub, robot_min)
    output.write_text(text)

    sim = opentrons_simulate(output)
    if not sim["ok"]:
        output.write_text(render(priors, proteins, direction, plan, ops,
                                 "opentrons_simulate FAILED; do not run.", robot_min)[0])
        raise CompileError(f"opentrons_simulate failed on {output}: {sim['summary']}", code=3)
    status = f"opentrons_simulate passed (opentrons {ot_version()}); NOT yet run on a robot."
    text, tipracks, labware, liquids = render(priors, proteins, direction, plan, ops, status, robot_min)
    output.write_text(text)

    out_lines = sim["lines"]
    ot = {"picks": sum("Picking up tip" in ln for ln in out_lines),
          "aspirates": sum(bool(re.search(r"Aspirating", ln)) for ln in out_lines),
          "dispenses": sum(bool(re.search(r"Dispensing", ln)) for ln in out_lines)}
    ev = [e["commandType"] for e in nominal.events]
    # opentrons_simulate logs every mix repetition as an aspirate and a dispense; the bench logs one mix event
    mix_reps = sum(e["params"]["repetitions"] for e in nominal.events if e["commandType"] == "mix")
    bench = {"picks": ev.count("pickUpTip"), "aspirates": ev.count("aspirate") + mix_reps,
             "dispenses": ev.count("dispense") + mix_reps}
    if ot != bench:
        raise CompileError(f"opentrons_simulate strokes {ot} differ from the bench simulator {bench}", code=3)

    cv = per_well_cv(priors, plan, layout, cv_seeds, seed)
    nominal_err = cv.pop("nominal_vs_design_max_rel_err")
    cv.pop("nominal")
    if nominal_err > 1e-6:
        raise CompileError(f"error-free in-well concentrations miss the design nominals by {nominal_err:.2e}", code=3)

    off_deck = sum(o.get("minutes") or 0 for o in ops if o["op"] == "pause")
    b = priors["budget"]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "kind": kind, "direction": direction, "proteins": proteins,
        "plate": {"format": 96, "geometry": {
            "columns_1_8": "candidates, duplicate rows (A/B, C/D, E/F, G/H), 8-point serial dilution",
            "columns_9_10": "SPIKE_LOW rows A/B, SPIKE_MED rows C/D, SPIKE_HIGH rows E/F, matrix blank rows G/H; "
                            "4 wells per spike level (2 rows x 2 columns)",
            "column_11": "vehicle", "column_12": "isotype"},
            "series": {"top_conc_nM": priors["assay"]["dose_response"]["top_conc_nM"],
                       "fold": priors["assay"]["dose_response"]["dilution_fold"], "n_points": 8},
            "well_map": layout["well_map"]},
        "protocol": {"file": output.name, "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                     "robotType": "Flex", "apiLevel": API_LEVEL, "pipette": L.PIPETTES[PIPETTE]["load_name"],
                     "labware": labware, "tip_racks": tipracks, "trash": L.TRASH_SLOT,
                     "liquids": [{"labware": a, "well": w, "contents": n, "uL": v} for a, w, n, v in liquids],
                     "stamp": {"cell_uL": CELL_UL, "stamp_uL": STAMP_UL, "dilution_plate_factor": STAMP_FACTOR}},
        "simulation": {
            "opentrons_simulate": {"ok": True, "opentrons": ot_version(), "log_lines": len(out_lines), **ot,
                                   "matches_bench_simulator": True},
            "timing_model": {"source": "flexbench.sim.Sim timing model (not measured on a robot)",
                             "robot_minutes": round(robot_min, 2), "off_deck_minutes": off_deck,
                             "robot_seconds": round(nominal.robot_seconds(), 1)},
            "tips": tip_usage(nominal),
            "volumes_uL": {"assay_medium_drawn": round(plan["res_a1_load_uL"] - RES_DEAD_UL, 1),
                           "assay_medium_load": plan["res_a1_load_uL"]},
            "pipetting_cv_used": priors["pipetting_cv"],
            "cv": {"n_seeds": cv["n_seeds"], "seed0": cv["seed0"], "summary": cv_summary(cv["per_well"]),
                   "per_well": cv["per_well"]},
            "nominal_vs_design_check": "in-well concentrations of the error-free run equal the YAML nominals"},
        "cost": {"currency": b["currency"], "this_plate": b["cost_per_plate"], "max_plates": b["max_plates"],
                 "cap": b["cost_per_plate"] * b["max_plates"],
                 "note": "per-plate price only; a running spend ledger is not implemented yet"},
        "priors": {"file": str(priors_path.name), "sha256": hashlib.sha256(priors_path.read_bytes()).hexdigest()},
    }
    mpath = output.with_name(output.stem + ".manifest.json")
    mpath.write_text(json.dumps(manifest, indent=1) + "\n")
    return {"protocol": output, "manifest": mpath, "manifest_data": manifest}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=["cell_perturbation"], default="cell_perturbation",
                    help="experiment kind, as in request-experiment (only cell_perturbation is modelled)")
    ap.add_argument("--proteins", nargs="+", required=True, metavar="IMM_PROT_xx", help="candidate IDs (max per YAML)")
    ap.add_argument("--direction", choices=["inhibit", "activate"], required=True)
    ap.add_argument("--output", type=pathlib.Path, default=pathlib.Path("dtw_bridge/protocols/run_001.py"))
    ap.add_argument("--priors", type=pathlib.Path, default=DEFAULT_PRIORS)
    ap.add_argument("--seed", type=int, default=0, help="first seed of the CV Monte Carlo")
    ap.add_argument("--cv-seeds", type=int, default=50, help="simulator repeats for per-well CV")
    a = ap.parse_args(argv)
    res = compile_run(a.proteins, a.direction, a.output, a.priors, a.seed, a.cv_seeds, a.kind)
    m = res["manifest_data"]["simulation"]
    print(f"wrote {res['protocol']} and {res['manifest']}")
    print(f"opentrons_simulate: passed (opentrons {m['opentrons_simulate']['opentrons']}), "
          f"{m['opentrons_simulate']['picks']} tip pick-ups, {m['opentrons_simulate']['aspirates']} aspirates")
    print(f"robot time {m['timing_model']['robot_minutes']} min (timing model), tips {m['tips']['total_tips']}, "
          f"assay-plate volume CV median {m['cv']['summary']['assay_plate_volume_cv_pct']['median']}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
