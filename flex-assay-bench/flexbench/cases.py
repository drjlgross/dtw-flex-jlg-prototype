"""Benchmark cases: matched pairs where a missed transfer and a genuine weak
response give similar pooled curves. The cause is hidden from the policy.

Pairs (focal compound = test-1, dilution rows B and F):
- genuine_partial      vs fault_prep      (one series never got its stock -> pooled Emax near 50%)
- genuine_low_potency  vs fault_serial    (one series lost a serial-dilution step -> right-shifted look)
- clean                vs fault_well      (one assay well missed its compound)
"""
from __future__ import annotations

import csv
import io
import json
import math
import random

from . import analyze
from . import labware as L
from . import pharm
from .design import Compound, Config, build
from .sim import Sim, affected_wells, nominal_run

PAIRS = [("genuine_partial", "fault_prep"), ("genuine_low_potency", "fault_serial"), ("clean", "fault_well"),
         ("genuine_glare", "fault_partial_well")]
# the last pair is the hard one: a half-volume miss the camera barely sees, and a
# genuine run where glare makes the camera read one well short
KINDS = [k for p in PAIRS for k in p]
FOCAL = "test-1"
FOCAL_ROWS = {1: 1, 2: 5}   # series -> channel (row B, row F)


def truths_for(kind: str, top_uM: float, rng: random.Random) -> dict:
    lo, hi = math.log10(top_uM) - 3.6, math.log10(top_uM) - 1.6       # mid-range EC50
    mid = 10 ** rng.uniform(lo, hi)
    t = {
        "reference": {"ec50_uM": 10 ** rng.uniform(lo, hi), "emax": 1.0, "hill": 1.0},
        "test-2": {"ec50_uM": 10 ** rng.uniform(lo, hi), "emax": rng.uniform(0.7, 0.9), "hill": 1.0},
        "test-3": {"ec50_uM": 1.0, "emax": 0.0, "hill": 1.0},
    }
    h = rng.uniform(0.8, 1.2)
    if kind == "genuine_partial":
        t[FOCAL] = {"ec50_uM": mid, "emax": rng.uniform(0.4, 0.6), "hill": h}
    elif kind == "genuine_low_potency":
        t[FOCAL] = {"ec50_uM": top_uM * 10 ** rng.uniform(-0.8, -0.2), "emax": 1.0, "hill": h}
    else:
        t[FOCAL] = {"ec50_uM": mid, "emax": rng.uniform(0.9, 1.0), "hill": h}
    return t


def _group(plan, step, src_col=None, dst_col=None):
    for g in plan["ops"]:
        if g["op"] != "group" or g["step"] != step:
            continue
        tr = g["transfers"][0]
        if src_col is not None and tr["src"]["col"] != src_col:
            continue
        if dst_col is not None and tr["dst"]["col"] != dst_col:
            continue
        return g
    raise KeyError(step)


def fault_for(kind: str, plan: dict, rng: random.Random, truth: dict) -> list:
    series = rng.choice([1, 2])
    ch = FOCAL_ROWS[series]
    top = plan["dilution"]["top_col"]
    if kind == "fault_prep":
        g = _group(plan, "compound_prep", dst_col=top)      # the stock stroke (first prep group)
        return [{"type": "missed_transfer", "group": g["id"], "transfer": 0, "channel": ch,
                 "where": f"compound prep, stock into dilution {L.ROWS[ch]}{top}"}]
    if kind == "fault_serial":
        # break the series near the focal EC50 so the miss changes the curve
        fold = plan["dilution"]["fold"]
        ec = truth[FOCAL]["ec50_uM"]
        top_final = plan["dilution_map"][f"A{top}"]["final_uM"] or 1.0
        k = top - int(round(math.log(top_final / ec, fold))) + rng.choice([0, 1])
        k = max(3, min(top - 1, k))
        g = _group(plan, "serial_dilution", dst_col=k)
        return [{"type": "missed_transfer", "group": g["id"], "transfer": 0, "channel": ch,
                 "where": f"serial dilution step into {L.ROWS[ch]}{k}"}]
    if kind == "fault_partial_well":
        # half a stroke near the EC50, where the response is most sensitive
        fold = plan["dilution"]["fold"]
        ec = truth[FOCAL]["ec50_uM"]
        top_final = plan["dilution_map"][f"A{top}"]["final_uM"] or 1.0
        col = max(3, min(top, top - int(round(math.log(top_final / ec, fold)))))
        g = _group(plan, "compound", src_col=col)
        ti = rng.choice(range(len(g["transfers"])))
        return [{"type": "partial_transfer", "fraction": round(rng.uniform(0.35, 0.6), 2), "group": g["id"],
                 "transfer": ti, "channel": ch, "where": f"compound addition, column {col}, nozzle {ch + 1}, part volume"}]
    if kind == "fault_well":
        col = rng.choice([top - 2, top - 1, top])
        g = _group(plan, "compound", src_col=col)
        ti = rng.choice(range(len(g["transfers"])))
        return [{"type": "missed_transfer", "group": g["id"], "transfer": ti, "channel": ch,
                 "where": f"compound addition, column {col}, nozzle {ch + 1}"}]
    return []


def reader_csv(plan: dict, reads: dict) -> str:
    buf = io.StringIO()
    buf.write("# SIMULATED reader export. flexbench.\n")
    w = csv.writer(buf)
    if plan["assay"] == "barr":
        w.writerow(["Well", "RLU"])
        for k, r in reads.items():
            w.writerow([k, r["rlu"]])
    elif plan["assay"] == "dye":
        w.writerow(["Well", "Abs"])
        for k, r in reads.items():
            w.writerow([k, r["abs"]])
    else:
        w.writerow(["Well", "620nm", "665nm"])
        for k, r in reads.items():
            w.writerow([k, r["620"], r["665"]])
    return buf.getvalue()


def log_summary(sim: Sim) -> list[str]:
    lines, cur = [], None
    for e in sim.events:
        p = e["params"]
        if e["commandType"] == "pickUpTip":
            cur = f"{p['group']} {p['step']} tips {p['tipRack']}"
        elif e["commandType"] == "aspirate":
            src = f"{p['labware']} {p['wellName']}"
        elif e["commandType"] == "dispense":
            lines.append(f"{cur}: {src} -> {p['labware']} {p['wellName']} {p['volume']} uL, "
                         f"{e['completedAt'] - e['startedAt']:.1f} s, {e['status']}")
        elif e["commandType"] == "waitForResume":
            lines.append(f"pause ({p['step']})")
    return lines


def material_wells(plan, faulty: Sim, clean: Sim, truths: dict, thresh: float = 0.1) -> list[str]:
    """Affected wells whose expected response moves by more than `thresh` of the reference span."""
    out = []
    snap = plan.get("conc_snapshot", "stimulate")
    for w in affected_wells(plan, faulty, clean):
        m = plan["assay_map"][w]
        t = truths.get(m.get("compound"))
        if not t:
            continue
        def conc(sim):
            vol, spec = sim.snapshots.get(snap, {}).get(f"{plan['plate_lw']}:{w}", (0.0, {}))
            return spec.get(f"cmp:{m['compound']}", 0.0) / vol if vol > 0 else 0.0
        if abs(pharm.response(t, conc(faulty)) - pharm.response(t, conc(clean))) > thresh:
            out.append(w)
    return out


_NOMINAL: dict[int, tuple] = {}


def _nominal_camera(plan: dict) -> dict:
    """Noise-free camera view of the plan, computed once per plan object."""
    hit = _NOMINAL.get(id(plan))
    if hit is None or hit[0] is not plan:
        hit = (plan, nominal_run(plan).camera())
        _NOMINAL[id(plan)] = hit
    return hit[1]


_LEGACY: dict[str, dict] = {}


def legacy_plan(plan: dict) -> dict:
    """The benchmark's cases come from the assay plans as they were before the bench rules (Config(legacy=True)),
    so its scores stay comparable: an assay plan built with the bench rules is rebuilt that way, once per config."""
    if not plan.get("ready"):
        return plan
    key = json.dumps(plan["config"], sort_keys=True)
    if key not in _LEGACY:
        cfg = dict(plan["config"])
        compounds = [Compound(**c) for c in cfg.pop("compounds")]
        _LEGACY[key] = build(Config(**{**cfg, "compounds": compounds, "legacy": True}))
    return _LEGACY[key]


def make_case(plan: dict, kind: str, seed: int) -> dict:
    plan = legacy_plan(plan)
    rng = random.Random(seed * 7919 + KINDS.index(kind))
    top_uM = max(m["final_uM"] for m in plan["dilution_map"].values() if "final_uM" in m)
    truths = truths_for(kind, top_uM, rng)
    ref = next(r["compound"] for r in plan["rows"] if r["role"] == "reference")
    truths[ref] = truths.pop("reference")
    clean = Sim(plan, seed=seed).run()
    # a fault case must change something that matters: redraw the fault until at
    # least one well's expected response moves by more than 0.1 of the span
    for _ in range(40):
        faults = fault_for(kind, plan, rng, truths)
        faulty = Sim(plan, seed=seed, faults=faults).run()
        affected = material_wells(plan, faulty, clean, truths) if faults else []
        if not faults or affected:
            break
    else:
        raise RuntimeError(f"{kind} seed {seed}: no material fault found")
    reads = faulty.reader(truths)
    cam = faulty.camera()
    glare = None
    if kind == "genuine_glare":
        dose = [w for w, m in plan["assay_map"].items() if m.get("compound") == FOCAL and m.get("kind") == "dose"
                and m.get("col", 0) >= 5]
        glare = rng.choice(sorted(dose))
        cam[plan["plate_lw"]][glare] = round(cam[plan["plate_lw"]][glare] * rng.uniform(0.5, 0.65), 1)
    resp, info = analyze.responses(plan, reads)
    summ = analyze.summarize(plan, resp)
    nom_cam = _nominal_camera(plan)
    packet = {
        "case_id": f"{plan['assay']}-{seed:04d}-{KINDS.index(kind)}",
        "assay": plan["assay"], "format": plan["fmt"], "kit": plan["kit"], "target": plan["target"],
        "focal_compound": FOCAL,
        "reference_compound": ref,
        "question": ("Is the focal compound's dose response genuine, or did a handling error cause it? "
                     "Name the affected wells if any. Then choose ONE extra experiment: repeat one "
                     "well (fresh preparation of that well's concentration), or test the focal compound "
                     "at one new final concentration."),
        "layout": ("Dilution plate rows A-D = compounds 1-4 (series 1), rows E-H = the same compounds "
                   "(series 2, an independent dilution). Assay column c comes from dilution column c. "
                   "Column 1 = vehicle."),
        "plate_map": plan["assay_map"],
        "expected_volume_uL": {"assay": nom_cam.get(plan["plate_lw"], {}), "dilution": nom_cam.get("deep96", {})},
        "camera_volume_uL": {"assay": cam.get(plan["plate_lw"], {}), "dilution": cam.get("deep96", {})},
        "robot_log": log_summary(faulty),
        "reader_export_csv": reader_csv(plan, reads),
        "derived": {"response_units": {"ip1": "IP1 nM", "camp_gs": "cAMP nM", "camp_gi": "cAMP nM",
                                       "barr": "RLU", "dye": "absorbance"}[plan["assay"]],
                    "response": {w: round(v, 4) for w, v in resp.items()},
                    "fits": summ["fits"], "standard_curve": info.get("standard_curve")},
        "answer_format": {"call": "genuine | handling_error", "suspect_wells": ["B11"],
                          "exclude_wells": ["B11"],
                          "next": {"type": "repeat", "well": "B11"} ,
                          "next_alt": {"type": "new_concentration", "final_uM": 30.0},
                          "rationale": "one or two sentences"},
    }
    hidden = {"kind": kind, "is_fault": bool(faults), "faults": faults, "affected": affected,
              "camera_artifact": glare,
              "truths": truths, "seed": seed, "ref": ref,
              "std_curve": info.get("standard_curve"), "robot_seconds": faulty.robot_seconds()}
    return {"packet": packet, "hidden": hidden, "plan": plan, "resp": resp, "reads": reads,
            "events": faulty.events, "camera": cam}
